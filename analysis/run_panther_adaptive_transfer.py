from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist, squareform

from analysis.distillation import (
    StudentPCAControl,
    build_augmented_features,
    latent_geometry_features,
)
from analysis.embedding_feature_study import (
    distance_geometry_features,
    load_ordered_embeddings,
)
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import (
    gsc94_weights,
    json_default,
    paired_bootstrap,
    prepare_tree,
)
from analysis.phylogenetic_weight_metrics import (
    REBALANCING_METRIC_NAMES,
    evaluate_phylogenetic_family,
)
from analysis.run_panther_external_study import (
    HENIKOFF,
    PANDIT_FROZEN_CLUSTERING,
    PANTHER_SELECTED_CLUSTERING,
    STANDARD_CLUSTERING,
    UNIFORM,
    _aggregate,
)
from analysis.sa_residue_models import load_residue_static_features
from analysis.tree_wasserstein_models import (
    AdaptiveKernelConfig,
    AdaptiveKernelWeighting,
    FamilyKernelStore,
)


METHOD = "sa_adaptive_kernel_tree__pandit_cv25_external"


def _fixed_native_geometry(embedding: np.ndarray) -> np.ndarray:
    cosine = squareform(pdist(embedding, metric="cosine")).astype(np.float32)
    cosine = np.nan_to_num(cosine, nan=0.0, posinf=2.0, neginf=0.0)
    euclidean = squareform(pdist(embedding, metric="euclidean")).astype(np.float32)
    return np.hstack(
        [
            distance_geometry_features(cosine),
            distance_geometry_features(euclidean),
        ]
    ).astype(np.float32)


def _saliency_geometry(
    embedding: np.ndarray,
    top_indices: np.ndarray,
    raw_coefficient: np.ndarray,
) -> np.ndarray:
    weights = np.abs(raw_coefficient[top_indices]).astype(np.float32)
    positive = weights[weights > 1e-12]
    weights /= float(positive.mean()) if len(positive) else 1.0
    weighted = embedding[:, top_indices] * weights
    distance = squareform(pdist(weighted, metric="cityblock")).astype(np.float32)
    return distance_geometry_features(distance)


def build_external_fold_features(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    residue_static: np.ndarray,
    stage_dir: str | Path,
    fixed_native: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one frozen PANDIT fold preprocessor to external families."""
    stage_dir = Path(stage_dir)
    centered = embeddings - embeddings.mean(axis=0, keepdims=True, dtype=np.float64)
    centered = centered.astype(np.float32)
    probe = np.load(stage_dir / "distance_probe" / "embedding_distance_probe.npz")
    top_indices = probe["top_indices"].astype(np.int64)
    raw_coefficient = probe["raw_coefficient"].astype(np.float32)
    if fixed_native is None:
        fixed_native = _fixed_native_geometry(embeddings)
    native = np.hstack(
        [
            fixed_native,
            _saliency_geometry(embeddings, top_indices, raw_coefficient),
        ]
    ).astype(np.float32)
    projector = StudentPCAControl.load(stage_dir / "centered_pca256.npz")
    latent = projector.transform(centered)[:, :128]
    latent_geometry, _ = latent_geometry_features(rows, latent)
    augmented = build_augmented_features(
        embeddings,
        native,
        latent,
        latent_geometry,
    )
    combined = np.hstack([augmented, residue_static]).astype(np.float32)
    standardizers = np.load(stage_dir / "feature_standardizers.npz")
    mean = standardizers["residue_mean"].astype(np.float32)
    scale = standardizers["residue_scale"].astype(np.float32)
    if combined.shape[1] != len(mean):
        raise AssertionError("External features do not match checkpoint input")
    features = (combined - mean) / np.maximum(scale, 1e-6)
    if not np.isfinite(features).all() or not np.isfinite(latent).all():
        raise ValueError("External fold features contain non-finite values")
    return features.astype(np.float32), latent.astype(np.float32)


def _load_models(
    checkpoint_root: Path,
    device: torch.device,
) -> dict[int, list[tuple[int, AdaptiveKernelWeighting]]]:
    result: dict[int, list[tuple[int, AdaptiveKernelWeighting]]] = {}
    config_fields = {field.name for field in fields(AdaptiveKernelConfig)}
    for fold in range(5):
        models = []
        for seed in (42, 43, 44, 45, 46):
            path = checkpoint_root / f"fold_{fold}" / f"seed_{seed}" / "checkpoint.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            config_values = {
                key: value
                for key, value in checkpoint["model_config"].items()
                if key in config_fields
            }
            model = AdaptiveKernelWeighting(AdaptiveKernelConfig(**config_values))
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            model = model.to(device).eval()
            models.append((seed, model))
        result[fold] = models
    return result


def _load_family_embedding(
    embedding_dir: Path,
    family_id: str,
    names: list[str],
) -> np.ndarray:
    saved_names = (
        pd.read_csv(embedding_dir / f"{family_id}_names.csv")["sequence"]
        .astype(str)
        .tolist()
    )
    if saved_names != names:
        raise AssertionError(f"Embedding names do not align for {family_id}")
    embedding = np.load(embedding_dir / f"{family_id}_embeddings.npy").astype(np.float32)
    if embedding.shape != (len(names), 640) or not np.isfinite(embedding).all():
        raise ValueError(f"Invalid SaAMPLIFY embedding for {family_id}")
    return embedding


@torch.inference_mode()
def run_panther_adaptive_transfer(
    dataset_dir: str | Path,
    embedding_root: str | Path,
    stage_cache_root: str | Path,
    checkpoint_root: str | Path,
    classical_output_dir: str | Path,
    output_dir: str | Path,
    device_name: str = "mps",
    seed: int = 20260802,
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    embedding_root = Path(embedding_root)
    embedding_dir = embedding_root / "embeddings"
    residue_root = embedding_root / "residue_summaries"
    stage_cache_root = Path(stage_cache_root)
    checkpoint_root = Path(checkpoint_root)
    classical_output_dir = Path(classical_output_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv").sort_values("sampling_rank")
    split = pd.read_csv(dataset_dir / "family_split.csv").set_index("FAM")["split"]
    size_stratum = pd.cut(
        manifest["ANO"],
        bins=[0, 24, 49, 99, 249, 499, np.inf],
        labels=["2-24", "25-49", "50-99", "100-249", "250-499", "500+"],
    )
    stratum_by_family = dict(zip(manifest["FAM"], size_stratum.astype(str), strict=True))
    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    models = _load_models(checkpoint_root, device)

    prediction_rows = []
    metric_rows = []
    diagnostic_rows = []
    runtime_rows = []
    for position, family_id in enumerate(manifest["FAM"], start=1):
        started = time.perf_counter()
        family = load_panther_family(dataset_dir / "families", family_id)
        names = list(family["RAW"])
        n = len(names)
        target_map = gsc94_weights(family["APH"], "as_is", n)
        target = np.asarray([target_map[name] for name in names], dtype=np.float32)
        rows = pd.DataFrame(
            {
                "FAM": family_id,
                "ANO": n,
                "sequence": names,
                "phylo_weight": target,
                "split": "external",
            }
        )
        embeddings = _load_family_embedding(embedding_dir, family_id, names)
        residue_static = load_residue_static_features(rows, residue_root)
        fixed_native = _fixed_native_geometry(embeddings)
        prediction_sum = np.zeros(n, dtype=np.float64)
        checkpoint_count = 0
        feature_seconds = 0.0
        forward_seconds = 0.0
        for fold in range(5):
            feature_started = time.perf_counter()
            features, latent = build_external_fold_features(
                rows,
                embeddings,
                residue_static,
                stage_cache_root / f"fold_{fold}" / "outer_stage",
                fixed_native=fixed_native,
            )
            kernel_store = FamilyKernelStore(rows, latent)
            feature_tensor = torch.from_numpy(features).to(device)
            distance, statistics = kernel_store.tensors(family_id, device)
            feature_seconds += time.perf_counter() - feature_started
            for model_seed, model in models[fold]:
                forward_started = time.perf_counter()
                output = model(feature_tensor, distance, statistics)
                if device.type == "mps":
                    torch.mps.synchronize()
                forward_seconds += time.perf_counter() - forward_started
                prediction_sum += output["weight"].float().cpu().numpy()
                checkpoint_count += 1
                diagnostic_rows.append(
                    {
                        "FAM": family_id,
                        "ANO": n,
                        "outer_fold": fold,
                        "seed": model_seed,
                        "threshold": float(output["threshold"].cpu()),
                        "softness": float(output["softness"].cpu()),
                        "alpha": float(output["alpha"].cpu()),
                        "bandwidth": float(output["bandwidth"].cpu()),
                        "neighbor_mixture": float(output["mixture"].cpu()),
                        "residual_scale": float(output["residual_scale"].cpu()),
                    }
                )
            del features, latent, kernel_store, feature_tensor, distance, statistics
        prediction = (prediction_sum / checkpoint_count).astype(np.float64)
        prediction *= n / prediction.sum()
        for index, name in enumerate(names):
            prediction_rows.append(
                {
                    "method_name": METHOD,
                    "FAM": family_id,
                    "ANO": n,
                    "sequence": name,
                    "phylo_weight": float(target[index]),
                    "prediction_weight": prediction[index],
                }
            )
        metrics = evaluate_phylogenetic_family(
            prepare_tree(family["APH"], "as_is"),
            names,
            target,
            prediction,
        )
        metric_rows.append(
            {
                "method_name": METHOD,
                "FAM": family_id,
                "ANO": n,
                "split": split[family_id],
                "size_stratum": stratum_by_family[family_id],
                "exact_sequence_overlap_count": int(
                    manifest.loc[manifest["FAM"].eq(family_id), "exact_sequence_overlap_count"].iloc[0]
                ),
                **metrics,
            }
        )
        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": n,
                "feature_seconds": feature_seconds,
                "checkpoint_forward_seconds": forward_seconds,
                "checkpoint_count": checkpoint_count,
                "total_seconds": time.perf_counter() - started,
            }
        )
        if position % 25 == 0 or position == len(manifest):
            print(f"PANTHER adaptive transfer: {position}/{len(manifest)} families", flush=True)
        del embeddings, residue_static, fixed_native
        if position % 50 == 0:
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

    predictions = pd.DataFrame(prediction_rows)
    model_metrics = pd.DataFrame(metric_rows)
    predictions.to_csv(
        output_dir / "adaptive_transfer_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    model_metrics.to_csv(output_dir / "adaptive_transfer_metrics_per_family.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(
        output_dir / "adaptive_transfer_checkpoint_diagnostics.csv.gz",
        index=False,
        compression="gzip",
    )
    pd.DataFrame(runtime_rows).to_csv(
        output_dir / "adaptive_transfer_runtime_per_family.csv", index=False
    )

    classical_metrics = pd.read_csv(classical_output_dir / "metrics_per_family.csv")
    combined = pd.concat([classical_metrics, model_metrics], ignore_index=True)
    combined.to_csv(output_dir / "all_metrics_per_family.csv", index=False)
    summary = _aggregate(combined, seed=seed)
    summary.to_csv(output_dir / "all_metrics_summary.csv", index=False)
    heldout = combined[combined["split"].eq("test")].copy()
    _aggregate(heldout, seed=seed).to_csv(
        output_dir / "heldout_test_metrics_summary.csv",
        index=False,
    )
    comparison_baselines = (
        UNIFORM,
        HENIKOFF,
        STANDARD_CLUSTERING,
        PANDIT_FROZEN_CLUSTERING,
        PANTHER_SELECTED_CLUSTERING,
    )
    comparisons = pd.DataFrame(
        [
            paired_bootstrap(
                combined,
                METHOD,
                baseline,
                metric,
                n_boot=4000,
                seed=seed,
            )
            for baseline in comparison_baselines
            for metric in REBALANCING_METRIC_NAMES
        ]
    )
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    heldout_comparisons = pd.DataFrame(
        [
            paired_bootstrap(
                heldout,
                METHOD,
                baseline,
                metric,
                n_boot=4000,
                seed=seed,
            )
            for baseline in comparison_baselines
            for metric in REBALANCING_METRIC_NAMES
        ]
    )
    heldout_comparisons.to_csv(
        output_dir / "heldout_test_paired_comparisons.csv", index=False
    )
    protocol = {
        "method_name": METHOD,
        "training_population": "PANDIT development-240 only",
        "external_population": "PANTHER v19 uniform 1,000-family sample",
        "checkpoints": "5 outer-fold preprocessors x 5 seeds; equal prediction average",
        "panther_targets_used_for_model_selection": False,
        "panther_targets_used_during_inference": False,
        "panther_targets_used_for_evaluation_only": True,
        "heldout_test_disclosed_after_frozen_transfer": True,
        "heldout_test_allowed_for_future_model_selection": False,
        "future_final_evaluation": "new PANTHER families outside the current 1,000-family sample",
        "inference_requires_msa": False,
        "inference_requires_tree": False,
        "evaluation_rooting": "official PANTHER as-is root",
        "current_pandit_test_used": False,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False, default=json_default)
    )
    return combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transfer the frozen adaptive model to PANTHER")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--embedding-root", type=Path, required=True)
    parser.add_argument("--stage-cache-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--classical-output-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=20260802)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    combined = run_panther_adaptive_transfer(
        dataset_dir=args.dataset_dir,
        embedding_root=args.embedding_root,
        stage_cache_root=args.stage_cache_root,
        checkpoint_root=args.checkpoint_root,
        classical_output_dir=args.classical_output_dir,
        output_dir=args.output_dir,
        device_name=args.device,
        seed=args.seed,
    )
    print(combined.groupby("method_name")["phylogenetic_z2"].mean().sort_values())


if __name__ == "__main__":
    main()
