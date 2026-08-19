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

from analysis.classical_comparison import gap_ignored_identity_matrix
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import (
    alignment_matrix,
    gsc94_weights,
    henikoff_weights,
    identity_neighbor_weights,
    json_default,
    paired_bootstrap,
    prepare_tree,
)
from analysis.phylogenetic_weight_metrics import evaluate_phylogenetic_family
from analysis.run_panther_adaptive_transfer import (
    _fixed_native_geometry,
    _load_family_embedding,
    build_external_fold_features,
)
from analysis.run_panther_external_study import (
    HENIKOFF,
    IDEAL_GSC94,
    PANDIT_FROZEN_CLUSTERING,
    PANTHER_SELECTED_CLUSTERING,
    STANDARD_CLUSTERING,
    UNIFORM,
    _aggregate,
    _selected_clustering_prediction,
    _size_strata,
    _stratified_summary,
    pandit_frozen_clustering_prediction,
)
from analysis.sa_residue_models import load_residue_static_features
from analysis.train_panther_adaptive_final import ENSEMBLE_METHOD
from analysis.tree_wasserstein_models import (
    AdaptiveKernelConfig,
    AdaptiveKernelWeighting,
    FamilyKernelStore,
    MultiScaleAdaptiveWeighting,
    MultiScaleKernelConfig,
)


METHOD = ENSEMBLE_METHOD
ERROR_METRICS = (
    "phylogenetic_z2",
    "phylogenetic_z4",
    "rmse",
    "representation_weighted_rmse",
    "normalized_tree_wasserstein",
    "mae",
    "quantile_balanced_mae",
    "log_neff_error",
)
BASELINES = (
    UNIFORM,
    HENIKOFF,
    STANDARD_CLUSTERING,
    PANDIT_FROZEN_CLUSTERING,
    PANTHER_SELECTED_CLUSTERING,
)


def validate_fresh_holdout(
    manifest: pd.DataFrame,
    split: pd.DataFrame,
    expected_families: int = 200,
    minimum_sampling_rank: int = 1047,
) -> None:
    """Reject any final set that could contain an earlier disclosed family."""
    required_manifest = {
        "FAM",
        "ANO",
        "sampling_rank",
        "exact_sequence_overlap_count",
    }
    missing = required_manifest - set(manifest)
    if missing:
        raise ValueError(f"Fresh manifest is missing columns: {sorted(missing)}")
    if len(manifest) != expected_families or manifest["FAM"].nunique() != len(manifest):
        raise AssertionError(f"Expected {expected_families} unique fresh families")
    if int(manifest["sampling_rank"].min()) < minimum_sampling_rank:
        raise AssertionError("Fresh holdout overlaps the disclosed sampling ranks")
    if manifest["exact_sequence_overlap_count"].fillna(0).gt(0).any():
        raise AssertionError("Fresh holdout contains an exact old sequence")
    if split["FAM"].duplicated().any() or set(split["FAM"]) != set(manifest["FAM"]):
        raise AssertionError("Fresh split must contain each manifest family exactly once")
    if set(split["split"]) != {"test"}:
        raise AssertionError("Every fresh family must be evaluation-only test data")


def load_frozen_clustering_config(protocol_path: str | Path) -> pd.Series:
    protocol = json.loads(Path(protocol_path).read_text())
    config = protocol["panther_selected_clustering"]
    required = {"config_id", "identity_mode", "weighting_mode", "threshold", "power"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Frozen clustering config is missing: {sorted(missing)}")
    return pd.Series(config)


def _load_final_models(
    checkpoint_root: Path,
    device: torch.device,
) -> list[tuple[int, torch.nn.Module]]:
    models = []
    for seed in (42, 43, 44, 45, 46):
        path = checkpoint_root / f"seed_{seed}" / "checkpoint.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        audit = checkpoint.get(
            "disclosed_test_was_used", checkpoint.get("disclosed_test_used")
        )
        if audit is not False:
            raise AssertionError(f"Checkpoint audit failed: {path}")
        architecture = checkpoint.get("architecture", "current")
        if architecture == "multiscale":
            config_class = MultiScaleKernelConfig
            model_class = MultiScaleAdaptiveWeighting
        elif architecture in {"current", "adaptive_kernel"}:
            config_class = AdaptiveKernelConfig
            model_class = AdaptiveKernelWeighting
        else:
            raise ValueError(f"Unknown checkpoint architecture: {architecture}")
        config_fields = {field.name for field in fields(config_class)}
        values = {
            key: value
            for key, value in checkpoint["model_config"].items()
            if key in config_fields
        }
        model = model_class(config_class(**values))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        models.append((seed, model.to(device).eval()))
    return models


def _fresh_rows(family_id: str, names: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "FAM": family_id,
            "ANO": len(names),
            "sequence": names,
            # Feature construction never reads the label. Keeping it absent of
            # any GSC94 information makes the inference/evaluation boundary auditable.
            "phylo_weight": np.nan,
            "split": "test",
        }
    )


@torch.inference_mode()
def _predict_model_phase(
    manifest: pd.DataFrame,
    dataset_dir: Path,
    embedding_root: Path,
    checkpoint_root: Path,
    output_dir: Path,
    device: torch.device,
    method_name: str = METHOD,
    feature_stage_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    models = _load_final_models(checkpoint_root, device)
    embedding_dir = embedding_root / "embeddings"
    residue_root = embedding_root / "residue_summaries"
    stage_dir = (
        feature_stage_dir
        if feature_stage_dir is not None
        else checkpoint_root / "final_stage"
    )
    prediction_rows = []
    runtime_rows = []
    diagnostic_rows = []

    for position, family_id in enumerate(manifest["FAM"], start=1):
        started = time.perf_counter()
        family = load_panther_family(dataset_dir / "families", family_id)
        names = list(family["RAW"])
        rows = _fresh_rows(family_id, names)
        embeddings = _load_family_embedding(embedding_dir, family_id, names)
        residue_static = load_residue_static_features(rows, residue_root)

        feature_started = time.perf_counter()
        fixed_native = _fixed_native_geometry(embeddings)
        features, latent = build_external_fold_features(
            rows,
            embeddings,
            residue_static,
            stage_dir,
            fixed_native=fixed_native,
        )
        kernel_store = FamilyKernelStore(rows, latent)
        feature_tensor = torch.from_numpy(features).to(device)
        distance, statistics = kernel_store.tensors(family_id, device)
        if device.type == "mps":
            torch.mps.synchronize()
        feature_seconds = time.perf_counter() - feature_started

        prediction_sum = np.zeros(len(names), dtype=np.float64)
        forward_started = time.perf_counter()
        for seed, model in models:
            output = model(feature_tensor, distance, statistics)
            if device.type == "mps":
                torch.mps.synchronize()
            prediction_sum += output["weight"].float().cpu().numpy()
            diagnostic_rows.append(
                {
                    "FAM": family_id,
                    "ANO": len(names),
                    "seed": seed,
                    "threshold": (
                        float(output["threshold"].cpu())
                        if "threshold" in output
                        else np.nan
                    ),
                    "softness": (
                        float(output["softness"].cpu())
                        if "softness" in output
                        else np.nan
                    ),
                    "alpha": float(output["alpha"].cpu()),
                    "bandwidth": (
                        float(output["bandwidth"].cpu())
                        if "bandwidth" in output
                        else float(output["effective_scale"].cpu())
                    ),
                    "neighbor_mixture": (
                        float(output["mixture"].cpu())
                        if "mixture" in output
                        else np.nan
                    ),
                    "residual_scale": float(output["residual_scale"].cpu()),
                    "temperature": (
                        float(output["temperature"].cpu())
                        if "temperature" in output
                        else np.nan
                    ),
                    "scale_entropy": (
                        float(output["scale_entropy"].cpu())
                        if "scale_entropy" in output
                        else np.nan
                    ),
                }
            )
        forward_seconds = time.perf_counter() - forward_started
        prediction = prediction_sum / len(models)
        prediction *= len(names) / prediction.sum()
        if not np.isfinite(prediction).all() or np.any(prediction <= 0):
            raise ValueError(f"Invalid model prediction for {family_id}")
        prediction_rows.extend(
            {
                "method_name": method_name,
                "FAM": family_id,
                "ANO": len(names),
                "sequence": name,
                "prediction_weight": float(prediction[index]),
            }
            for index, name in enumerate(names)
        )
        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": len(names),
                "feature_seconds": feature_seconds,
                "five_seed_forward_seconds": forward_seconds,
                "total_head_seconds": time.perf_counter() - started,
            }
        )
        if position % 20 == 0 or position == len(manifest):
            print(f"Fresh model inference: {position}/{len(manifest)} families", flush=True)
        del embeddings, residue_static, fixed_native, features, latent
        del kernel_store, feature_tensor, distance, statistics
        if position % 40 == 0:
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

    return (
        pd.DataFrame(prediction_rows),
        pd.DataFrame(runtime_rows),
        pd.DataFrame(diagnostic_rows),
    )


def _validate_reused_predictions(
    predictions: pd.DataFrame,
    manifest: pd.DataFrame,
    dataset_dir: Path,
    method_name: str = METHOD,
) -> None:
    if set(predictions["method_name"]) != {method_name}:
        raise AssertionError("Reused file has the wrong model method")
    if set(predictions["FAM"]) != set(manifest["FAM"]):
        raise AssertionError("Reused predictions do not cover the fresh holdout")
    for family_id, group in predictions.groupby("FAM", sort=False):
        names = list(load_panther_family(dataset_dir / "families", family_id)["RAW"])
        if group["sequence"].astype(str).tolist() != names:
            raise AssertionError(f"Reused prediction order differs for {family_id}")
        if not np.isclose(group["prediction_weight"].sum(), len(names), atol=1e-5):
            raise AssertionError(f"Reused prediction is not normalized for {family_id}")


def _paired_error_comparisons(
    metrics: pd.DataFrame,
    seed: int,
    method_name: str = METHOD,
) -> pd.DataFrame:
    rows = []
    for baseline in BASELINES:
        for metric in ERROR_METRICS:
            result = paired_bootstrap(
                metrics,
                baseline,
                method_name,
                metric,
                n_boot=4000,
                seed=seed,
            )
            result["interpretation"] = "positive mean_delta favors the adaptive model"
            rows.append(result)
    return pd.DataFrame(rows)


def _evaluate_phase(
    manifest: pd.DataFrame,
    dataset_dir: Path,
    model_predictions: pd.DataFrame,
    frozen_config: pd.Series,
    seed: int,
    method_name: str = METHOD,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_by_family = {
        family_id: group.set_index("sequence")["prediction_weight"]
        for family_id, group in model_predictions.groupby("FAM", sort=False)
    }
    metadata = manifest.set_index("FAM").to_dict("index")
    metric_rows = []
    prediction_rows = []
    runtime_rows = []
    for position, family_id in enumerate(manifest["FAM"], start=1):
        family = load_panther_family(dataset_dir / "families", family_id)
        names = list(family["ASQ"])
        n = len(names)
        target_started = time.perf_counter()
        target_map = gsc94_weights(family["APH"], "as_is", n)
        target = np.asarray([target_map[name] for name in names], dtype=np.float64)
        target_seconds = time.perf_counter() - target_started

        alignment_started = time.perf_counter()
        encoded = alignment_matrix(family["ASQ"], names)
        henikoff = henikoff_weights(encoded)
        henikoff_seconds = time.perf_counter() - alignment_started

        cluster_started = time.perf_counter()
        identity = gap_ignored_identity_matrix(encoded)
        standard = identity_neighbor_weights(identity, 0.80)
        pandit_frozen = pandit_frozen_clustering_prediction(identity)
        panther_frozen = _selected_clustering_prediction(encoded, frozen_config)
        clustering_seconds = time.perf_counter() - cluster_started
        model_prediction = prediction_by_family[family_id].loc[names].to_numpy(dtype=float)
        predictions = {
            method_name: model_prediction,
            UNIFORM: np.ones(n, dtype=np.float64),
            HENIKOFF: henikoff,
            STANDARD_CLUSTERING: standard,
            PANDIT_FROZEN_CLUSTERING: pandit_frozen,
            PANTHER_SELECTED_CLUSTERING: panther_frozen,
            IDEAL_GSC94: target,
        }
        tree = prepare_tree(family["APH"], "as_is")
        family_meta = metadata[family_id]
        for method, prediction in predictions.items():
            values = evaluate_phylogenetic_family(tree, names, target, prediction)
            metric_rows.append(
                {
                    "method_name": method,
                    "FAM": family_id,
                    "ANO": n,
                    "split": "fresh_test",
                    "size_stratum": family_meta["size_stratum"],
                    "sampling_rank": int(family_meta["sampling_rank"]),
                    "exact_sequence_overlap_count": int(
                        family_meta["exact_sequence_overlap_count"]
                    ),
                    **values,
                }
            )
            prediction_rows.extend(
                {
                    "method_name": method,
                    "FAM": family_id,
                    "ANO": n,
                    "sequence": name,
                    "phylo_weight": float(target[index]),
                    "prediction_weight": float(prediction[index]),
                }
                for index, name in enumerate(names)
            )
        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": n,
                "alignment_length": encoded.shape[1],
                "gsc94_target_seconds": target_seconds,
                "henikoff_from_msa_seconds": henikoff_seconds,
                "all_clustering_from_msa_seconds": clustering_seconds,
            }
        )
        if position % 20 == 0 or position == len(manifest):
            print(f"Fresh frozen evaluation: {position}/{len(manifest)} families", flush=True)
    return pd.DataFrame(metric_rows), pd.DataFrame(prediction_rows), pd.DataFrame(runtime_rows)


def evaluate_panther_fresh_holdout(
    dataset_dir: str | Path,
    embedding_root: str | Path,
    checkpoint_root: str | Path,
    classical_protocol_path: str | Path,
    output_dir: str | Path,
    device_name: str = "mps",
    seed: int = 20260803,
    reuse: bool = False,
    method_name: str = METHOD,
    minimum_sampling_rank: int = 1047,
    feature_stage_dir: str | Path | None = None,
    primary_metric_description: str = "macro-family phylogenetic_z2 (lower is better)",
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    embedding_root = Path(embedding_root)
    checkpoint_root = Path(checkpoint_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv").sort_values(
        "sampling_rank"
    )
    split = pd.read_csv(dataset_dir / "family_split.csv")
    validate_fresh_holdout(
        manifest,
        split,
        minimum_sampling_rank=minimum_sampling_rank,
    )
    manifest["size_stratum"] = _size_strata(manifest)
    frozen_config = load_frozen_clustering_config(classical_protocol_path)
    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    prediction_path = output_dir / "adaptive_predictions_before_target_access.csv.gz"
    if reuse and prediction_path.exists():
        model_predictions = pd.read_csv(prediction_path)
        _validate_reused_predictions(
            model_predictions, manifest, dataset_dir, method_name
        )
        model_runtime_path = output_dir / "adaptive_runtime_per_family.csv"
        diagnostic_path = output_dir / "adaptive_seed_diagnostics.csv.gz"
        model_runtime = pd.read_csv(model_runtime_path) if model_runtime_path.exists() else pd.DataFrame()
        diagnostics = pd.read_csv(diagnostic_path) if diagnostic_path.exists() else pd.DataFrame()
        print("Fresh model inference: reused target-free predictions", flush=True)
    else:
        model_predictions, model_runtime, diagnostics = _predict_model_phase(
            manifest,
            dataset_dir,
            embedding_root,
            checkpoint_root,
            output_dir,
            device,
            method_name,
            Path(feature_stage_dir) if feature_stage_dir is not None else None,
        )
        # This artifact is deliberately persisted before GSC94 targets are computed.
        model_predictions.to_csv(prediction_path, index=False, compression="gzip")
        model_runtime.to_csv(output_dir / "adaptive_runtime_per_family.csv", index=False)
        diagnostics.to_csv(
            output_dir / "adaptive_seed_diagnostics.csv.gz",
            index=False,
            compression="gzip",
        )

    metrics, predictions, classical_runtime = _evaluate_phase(
        manifest,
        dataset_dir,
        model_predictions,
        frozen_config,
        seed,
        method_name,
    )
    metrics.to_csv(output_dir / "metrics_per_family.csv", index=False)
    predictions.to_csv(
        output_dir / "target_and_all_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    classical_runtime.to_csv(output_dir / "classical_runtime_per_family.csv", index=False)
    summary = _aggregate(metrics, seed)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    _stratified_summary(metrics).to_csv(
        output_dir / "metrics_by_size_stratum.csv", index=False
    )
    _paired_error_comparisons(metrics, seed, method_name).to_csv(
        output_dir / "paired_error_comparisons.csv", index=False
    )

    embedding_summary_path = embedding_root / "embedding_runtime_summary.json"
    embedding_summary = (
        json.loads(embedding_summary_path.read_text())
        if embedding_summary_path.exists()
        else {}
    )
    runtime_summary = {
        "families": len(manifest),
        "sequences": int(manifest["ANO"].sum()),
        "sa_embedding_compute_seconds": embedding_summary.get(
            "embedding_compute_seconds"
        ),
        "adaptive_head_total_seconds": (
            float(model_runtime["total_head_seconds"].sum())
            if len(model_runtime) and "total_head_seconds" in model_runtime
            else None
        ),
        "henikoff_from_supplied_msa_seconds": float(
            classical_runtime["henikoff_from_msa_seconds"].sum()
        ),
        "all_frozen_clustering_predictions_from_supplied_msa_seconds": float(
            classical_runtime["all_clustering_from_msa_seconds"].sum()
        ),
        "msa_construction_time_included_for_classical_methods": False,
        "model_download_or_load_time_included_for_adaptive_method": False,
    }
    (output_dir / "runtime_summary.json").write_text(
        json.dumps(runtime_summary, indent=2, default=json_default)
    )
    protocol = {
        "dataset": "PANTHER v19 fresh continuation holdout",
        "families": len(manifest),
        "sequences": int(manifest["ANO"].sum()),
        "sampling_rank_min": int(manifest["sampling_rank"].min()),
        "sampling_rank_max": int(manifest["sampling_rank"].max()),
        "exact_sequence_overlap_count": int(
            manifest["exact_sequence_overlap_count"].sum()
        ),
        "adaptive_method": method_name,
        "adaptive_training": "PANTHER development-800, excluding disclosed test-200",
        "adaptive_checkpoints": "five seeds selected and refitted before fresh data evaluation",
        "adaptive_predictions_written_before_target_access": prediction_path.name,
        "fresh_targets_used_for_selection": False,
        "fresh_targets_used_for_inference": False,
        "fresh_targets_used_for_evaluation_only": True,
        "fresh_holdout_disclosed_once": True,
        "fresh_holdout_allowed_for_future_selection": False,
        "panther_clustering_config_source": str(classical_protocol_path),
        "panther_clustering_config_frozen_before_fresh_evaluation": {
            key: frozen_config[key]
            for key in ("config_id", "identity_mode", "weighting_mode", "threshold", "power")
        },
        "evaluation_rooting": "official PANTHER as_is root",
        "primary_metric": primary_metric_description,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False, default=json_default)
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-shot evaluation on fresh PANTHER families"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--embedding-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--classical-protocol-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--method-name", default=METHOD)
    parser.add_argument("--minimum-sampling-rank", type=int, default=1047)
    parser.add_argument("--feature-stage-dir", type=Path)
    parser.add_argument(
        "--primary-metric-description",
        default="macro-family phylogenetic_z2 (lower is better)",
        help="Predeclared primary metric recorded in the evaluation protocol.",
    )
    parser.add_argument("--reuse", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_panther_fresh_holdout(
        dataset_dir=args.dataset_dir,
        embedding_root=args.embedding_root,
        checkpoint_root=args.checkpoint_root,
        classical_protocol_path=args.classical_protocol_path,
        output_dir=args.output_dir,
        device_name=args.device,
        seed=args.seed,
        reuse=args.reuse,
        method_name=args.method_name,
        minimum_sampling_rank=args.minimum_sampling_rank,
        feature_stage_dir=args.feature_stage_dir,
        primary_metric_description=args.primary_metric_description,
    )
    print(metrics.groupby("method_name")["phylogenetic_z2"].mean().sort_values())


if __name__ == "__main__":
    main()
