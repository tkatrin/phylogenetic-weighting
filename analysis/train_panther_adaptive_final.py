from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import fit_feature_standardizer
from analysis.distillation import (
    build_augmented_features,
    center_embeddings_within_families,
    fit_student_pca_control,
    latent_geometry_features,
)
from analysis.embedding_feature_study import (
    FeatureStudyConfig,
    fit_evolutionary_distance_probe,
    load_ordered_embeddings,
)
from analysis.nested_grouped_cv import NestedCVConfig, prepare_fold_geometry
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import gsc94_weights, json_default
from analysis.run_adaptive_kernel_tree_cv import _load_cached_stage_features
from analysis.sa_residue_models import load_residue_static_features
from analysis.tree_wasserstein_models import (
    TREE_OBJECTIVES,
    AdaptiveKernelConfig,
    AdaptiveKernelWeighting,
    FamilyKernelStore,
    TreeTrainingConfig,
    build_tree_geometries,
    refit_tree_model,
    selection_score,
    train_tree_model,
)


METHOD = "sa_adaptive_kernel_tree__panther_development800"
ENSEMBLE_METHOD = f"{METHOD}__seed_ensemble"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def validate_development_split(
    family_split: pd.DataFrame,
    expected_train: int = 600,
    expected_validation: int = 200,
) -> None:
    if family_split["FAM"].duplicated().any():
        raise AssertionError("Each family must have exactly one split")
    observed = family_split["split"].value_counts().to_dict()
    expected = {"train": expected_train, "validation": expected_validation}
    if observed != expected:
        raise AssertionError(
            f"Expected development split {expected}, observed {observed}"
        )
    if family_split["split"].eq("test").any():
        raise AssertionError("Disclosed test families cannot enter development")


def build_panther_development_rows(
    dataset_dir: str | Path,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    dataset_dir = Path(dataset_dir)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv").sort_values(
        "sampling_rank"
    )
    split = pd.read_csv(dataset_dir / "family_split.csv")[["FAM", "split"]]
    development = manifest.merge(split, on="FAM", validate="one_to_one")
    development = development[
        development["split"].isin(["train", "validation"])
    ].copy()
    validate_development_split(development[["FAM", "split"]])

    parts = []
    families: dict[str, dict] = {}
    for record in development.itertuples(index=False):
        family = load_panther_family(dataset_dir / "families", record.FAM)
        names = list(family["RAW"])
        target_map = gsc94_weights(family["APH"], "as_is", len(names))
        target = np.asarray([target_map[name] for name in names], dtype=np.float32)
        if not np.isfinite(target).all() or not np.isclose(target.sum(), len(names)):
            raise ValueError(f"Invalid GSC94 target for {record.FAM}")
        parts.append(
            pd.DataFrame(
                {
                    "FAM": record.FAM,
                    "ANO": len(names),
                    "sequence": names,
                    "phylo_weight": target,
                    "split": record.split,
                    "sampling_rank": int(record.sampling_rank),
                }
            )
        )
        families[record.FAM] = {"APH": family["APH"]}
    rows = pd.concat(parts, ignore_index=True)
    family_counts = rows.groupby("FAM")["sequence"].size()
    if not np.array_equal(
        family_counts.sort_index().to_numpy(),
        rows.groupby("FAM")["ANO"].first().sort_index().to_numpy(),
    ):
        raise AssertionError("ANO must equal the sequence count")
    if rows.duplicated(["FAM", "sequence"]).any():
        raise AssertionError("Sequence names must be unique within each family")
    return rows, families


def _stage_complete(stage_dir: Path) -> bool:
    return all(
        (stage_dir / relative).exists()
        for relative in (
            "native_geometry.npz",
            "centered_pca256.npz",
            "feature_standardizers.npz",
            "distance_probe/embedding_distance_probe.npz",
            "stage_metadata.json",
        )
    )


def _fit_feature_stage(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    centered: np.ndarray,
    fixed_geometry: np.ndarray,
    residue_static: np.ndarray,
    families: dict[str, dict],
    dataset_dir: Path,
    stage_dir: Path,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    stage_dir.mkdir(parents=True, exist_ok=True)
    fit_mask = rows["split"].eq("train").to_numpy()
    if not fit_mask.any() or rows.loc[fit_mask, "FAM"].nunique() < 2:
        raise AssertionError("Feature stage needs at least two training families")
    probe = fit_evolutionary_distance_probe(
        rows,
        embeddings,
        dataset_dir,
        stage_dir / "distance_probe",
        FeatureStudyConfig(seed=seed),
        families=families,
    )
    native, native_runtime = prepare_fold_geometry(
        rows,
        embeddings,
        fixed_geometry,
        probe["top_indices"],
        probe["raw_coefficient"],
        stage_dir / "native_geometry.npz",
        NestedCVConfig(
            seed=seed,
            expected_families=rows["FAM"].nunique(),
            cache_version=10,
        ),
    )
    native_runtime.to_csv(stage_dir / "native_geometry_runtime.csv", index=False)
    projector = fit_student_pca_control(centered, fit_mask, 256, seed)
    projector.save(stage_dir / "centered_pca256.npz")
    latent = projector.transform(centered)[:, :128]
    latent_geometry, latent_runtime = latent_geometry_features(rows, latent)
    latent_runtime.to_csv(stage_dir / "pca128_geometry_runtime.csv", index=False)
    augmented = build_augmented_features(
        embeddings, native, latent, latent_geometry
    )
    combined = np.hstack([augmented, residue_static]).astype(np.float32)
    mean, scale = fit_feature_standardizer(combined, fit_mask)
    features = ((combined - mean) / scale).astype(np.float32)
    np.savez_compressed(
        stage_dir / "feature_standardizers.npz",
        residue_mean=mean,
        residue_scale=scale,
    )
    metadata = {
        "fit_families": int(rows.loc[fit_mask, "FAM"].nunique()),
        "application_families": int(rows["FAM"].nunique()),
        "input_dim": int(features.shape[1]),
        "pca_components": 256,
        "kernel_geometry_components": 128,
        "rooting": "as_is",
        "test_was_used": False,
    }
    (stage_dir / "stage_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    return features, latent


def _stage_features(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    centered: np.ndarray,
    fixed_geometry: np.ndarray,
    residue_static: np.ndarray,
    families: dict[str, dict],
    dataset_dir: Path,
    stage_dir: Path,
    seed: int,
    reuse: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if not (reuse and _stage_complete(stage_dir)):
        return _fit_feature_stage(
            rows,
            embeddings,
            centered,
            fixed_geometry,
            residue_static,
            families,
            dataset_dir,
            stage_dir,
            seed,
        )
    return _load_cached_stage_features(
        rows, embeddings, centered, residue_static, stage_dir
    )


def _select_objective_and_epochs(
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    tree_geometries: dict,
    model_config: AdaptiveKernelConfig,
    training_config: TreeTrainingConfig,
    device: torch.device,
    output_dir: Path,
) -> dict:
    candidates = []
    histories = []
    runtimes = []
    for objective in TREE_OBJECTIVES:
        print(f"PANTHER selection: objective={objective.name}", flush=True)
        result = train_tree_model(
            rows,
            features,
            kernel_store,
            tree_geometries,
            AdaptiveKernelWeighting(model_config),
            objective,
            training_config,
            device,
        )
        metrics = result["best_validation_metrics"]
        candidates.append(
            {
                "objective": objective.name,
                "selected_epochs": int(result["best_epoch"]),
                "selection_score": float(result["best_score"]),
                **metrics,
            }
        )
        history = result["history"].copy()
        history["objective"] = objective.name
        histories.append(history)
        runtimes.append(
            {
                "objective": objective.name,
                "training_seconds": float(result["training_seconds"]),
                "epochs_run": len(history),
            }
        )
        del result
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
    candidate_frame = pd.DataFrame(candidates).sort_values(
        ["selection_score", "normalized_tree_wasserstein", "objective"]
    )
    chosen = candidate_frame.iloc[0]
    candidate_frame["selected"] = candidate_frame["objective"].eq(
        chosen["objective"]
    )
    candidate_frame.to_csv(output_dir / "validation_objective_selection.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(
        output_dir / "validation_training_history.csv", index=False
    )
    pd.DataFrame(runtimes).to_csv(
        output_dir / "validation_training_runtime.csv", index=False
    )
    selection = {
        "selected_objective": str(chosen["objective"]),
        "selected_epochs": int(chosen["selected_epochs"]),
        "selection_score": float(chosen["selection_score"]),
        "validation_metrics": {
            key: float(chosen[key])
            for key in (
                "normalized_tree_wasserstein",
                "mae",
                "quantile_balanced_mae",
                "log_neff_error",
            )
        },
        "selection_rule": (
            "minimum validation normalized tree-Wasserstein + 0.05 * "
            "quantile-balanced MAE + 0.05 * absolute log-Neff error"
        ),
        "selection_seed": training_config.seed,
        "disclosed_test_was_used": False,
    }
    (output_dir / "selection.json").write_text(json.dumps(selection, indent=2))
    return selection


def _objective(name: str):
    return next(objective for objective in TREE_OBJECTIVES if objective.name == name)


def _save_final_checkpoint(
    path: Path,
    model: torch.nn.Module,
    seed: int,
    model_config: AdaptiveKernelConfig,
    training_config: TreeTrainingConfig,
    objective,
    epochs: int,
) -> None:
    torch.save(
        {
            "state_dict": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "method_name": METHOD,
            "seed": seed,
            "model_config": asdict(model_config),
            "training_config": asdict(training_config),
            "objective": asdict(objective),
            "epochs": epochs,
            "training_population": "PANTHER development-800",
            "feature_stage": "final_stage fitted on development-800",
            "rooting": "as_is",
            "disclosed_test_was_used": False,
        },
        path,
    )


def train_panther_adaptive_final(
    dataset_dir: str | Path,
    embedding_root: str | Path,
    output_dir: str | Path,
    device_name: str = "mps",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    max_epochs: int = 20,
    patience: int = 4,
    reuse: bool = False,
) -> dict:
    dataset_dir = Path(dataset_dir)
    embedding_root = Path(embedding_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_seeds = tuple(sorted(set(map(int, seeds))))
    if not selected_seeds:
        raise ValueError("At least one seed is required")
    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    print("Building PANTHER development rows", flush=True)
    rows, families = build_panther_development_rows(dataset_dir)
    rows.to_csv(
        output_dir / "development_rows.csv.gz", index=False, compression="gzip"
    )
    pd.read_csv(dataset_dir / "family_split.csv").query(
        "split in ['train', 'validation']"
    ).to_csv(output_dir / "development_family_split.csv", index=False)

    print("Loading frozen SaAMPLIFY features", flush=True)
    embeddings = load_ordered_embeddings(rows, embedding_root / "embeddings")
    centered = center_embeddings_within_families(rows, embeddings)
    fixed_geometry, fixed_runtime = latent_geometry_features(rows, embeddings)
    fixed_runtime.to_csv(output_dir / "fixed_geometry_runtime.csv", index=False)
    residue_static = load_residue_static_features(
        rows, embedding_root / "residue_summaries"
    )
    tree_geometries = build_tree_geometries(rows, families, rooting="as_is")
    base_training_config = TreeTrainingConfig(
        seed=42, max_epochs=max_epochs, patience=patience
    )

    selection_stage = output_dir / "selection_stage"
    selection_features, selection_latent = _stage_features(
        rows,
        embeddings,
        centered,
        fixed_geometry,
        residue_static,
        families,
        dataset_dir,
        selection_stage,
        20260803,
        reuse,
    )
    selection_path = output_dir / "selection.json"
    if reuse and selection_path.exists():
        selection = json.loads(selection_path.read_text())
    else:
        selection = _select_objective_and_epochs(
            rows,
            selection_features,
            FamilyKernelStore(rows, selection_latent),
            tree_geometries,
            AdaptiveKernelConfig(input_dim=selection_features.shape[1]),
            base_training_config,
            device,
            output_dir,
        )
    del selection_features, selection_latent
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    final_rows = rows.copy()
    final_rows["split"] = "train"
    final_stage = output_dir / "final_stage"
    final_features, final_latent = _stage_features(
        final_rows,
        embeddings,
        centered,
        fixed_geometry,
        residue_static,
        families,
        dataset_dir,
        final_stage,
        20260804,
        reuse,
    )
    final_kernel = FamilyKernelStore(final_rows, final_latent)
    model_config = AdaptiveKernelConfig(input_dim=final_features.shape[1])
    selected_objective = _objective(selection["selected_objective"])
    selected_epochs = int(selection["selected_epochs"])
    runtime_rows = []
    for seed in selected_seeds:
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = seed_dir / "checkpoint.pt"
        if reuse and checkpoint_path.exists():
            print(f"PANTHER refit seed {seed}: reused", flush=True)
            runtime_path = seed_dir / "runtime.json"
            if runtime_path.exists():
                runtime_rows.append(json.loads(runtime_path.read_text()))
            continue
        print(
            f"PANTHER refit seed {seed}: {selected_objective.name}, "
            f"epochs={selected_epochs}",
            flush=True,
        )
        training_config = replace(base_training_config, seed=seed)
        result = refit_tree_model(
            final_rows,
            final_features,
            final_kernel,
            tree_geometries,
            AdaptiveKernelWeighting(model_config),
            selected_objective,
            training_config,
            selected_epochs,
            device,
        )
        _save_final_checkpoint(
            checkpoint_path,
            result["model"],
            seed,
            model_config,
            training_config,
            selected_objective,
            selected_epochs,
        )
        history = result["history"].copy()
        history["seed"] = seed
        history.to_csv(seed_dir / "training_history.csv", index=False)
        runtime = {
            "seed": seed,
            "training_seconds": float(result["training_seconds"]),
            "epochs": selected_epochs,
        }
        (seed_dir / "runtime.json").write_text(json.dumps(runtime, indent=2))
        runtime_rows.append(runtime)
        del result
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
    pd.DataFrame(runtime_rows).drop_duplicates("seed").sort_values("seed").to_csv(
        output_dir / "refit_runtime.csv", index=False
    )
    protocol = {
        "method_name": METHOD,
        "selection_population": "PANTHER train-600",
        "selection_holdout": "PANTHER validation-200",
        "refit_population": "PANTHER train+validation development-800",
        "excluded_population": "disclosed PANTHER test-200",
        "architecture": asdict(model_config),
        "objective_candidates": [asdict(value) for value in TREE_OBJECTIVES],
        "selected_objective": selection["selected_objective"],
        "selected_epochs": selected_epochs,
        "seeds": list(selected_seeds),
        "seed_ensemble": "equal arithmetic mean of normalized family weights",
        "feature_selection_stage": "all transforms fitted on train-600 only",
        "feature_refit_stage": "all transforms refitted on development-800",
        "tree_supervision_rooting": "official PANTHER as_is root",
        "disclosed_test_was_used": False,
        "future_evaluation": "new PANTHER families with sampling_rank > 1046",
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False, default=json_default)
    )
    return {
        "selection": selection,
        "protocol": protocol,
        "runtime": pd.DataFrame(runtime_rows),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the frozen adaptive architecture on PANTHER development-800"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--embedding-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--reuse", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_panther_adaptive_final(
        dataset_dir=args.dataset_dir,
        embedding_root=args.embedding_root,
        output_dir=args.output_dir,
        device_name=args.device,
        seeds=tuple(args.seeds),
        max_epochs=args.max_epochs,
        patience=args.patience,
        reuse=args.reuse,
    )
    print(json.dumps(result["selection"], indent=2))


if __name__ == "__main__":
    main()
