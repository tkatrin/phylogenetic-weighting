from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.distillation import (
    StudentPCAControl,
    build_augmented_features,
    center_embeddings_within_families,
    latent_geometry_features,
)
from analysis.embedding_feature_study import load_ordered_embeddings
from analysis.phylo_local import (
    bootstrap_mean_ci,
    json_default,
    paired_bootstrap,
    parse_pandit_families,
)
from analysis.phylogenetic_weight_metrics import (
    PHYLOGENETIC_METRIC_NAMES,
    evaluate_phylogenetic_predictions,
)
from analysis.run_clustering_tree_wasserstein_comparison import BEST_CLUSTERING
from analysis.run_phylogenetic_metric_reassessment import (
    CALIBRATED_GRAPH,
    CURRENT_GRAPH,
    MODEL_METHODS,
    UNIFORM,
    WEIGHT_FIRST_RESIDUAL,
    _uniform_predictions,
)
from analysis.run_sa_residue_cv import _fold_rows
from analysis.sa_residue_models import (
    ensemble_seed_predictions,
    load_residue_static_features,
)
from analysis.tree_wasserstein_models import (
    TREE_OBJECTIVES,
    AdaptiveKernelConfig,
    AdaptiveKernelWeighting,
    FamilyKernelStore,
    TreeObjective,
    TreeTrainingConfig,
    build_tree_geometries,
    predict_tree_model,
    refit_tree_model,
    train_tree_model,
)


METHOD = "sa_adaptive_kernel_tree"
ENSEMBLE_METHOD = f"{METHOD}__seed_ensemble"


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }


def _load_cached_stage_features(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    centered: np.ndarray,
    residue_static: np.ndarray,
    stage_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    stage_dir = Path(stage_dir)
    native_state = np.load(stage_dir / "native_geometry.npz")
    if int(native_state["n_rows"][0]) != len(rows):
        raise AssertionError("Cached native geometry row count mismatch")
    native_geometry = native_state["geometry"].astype(np.float32)
    projector = StudentPCAControl.load(stage_dir / "centered_pca256.npz")
    latent = projector.transform(centered)[:, :128]
    latent_geometry, _ = latent_geometry_features(rows, latent)
    augmented = build_augmented_features(
        embeddings,
        native_geometry,
        latent,
        latent_geometry,
    )
    combined = np.hstack([augmented, residue_static]).astype(np.float32)
    standardizers = np.load(stage_dir / "feature_standardizers.npz")
    mean = standardizers["residue_mean"].astype(np.float32)
    scale = standardizers["residue_scale"].astype(np.float32)
    if combined.shape[1] != len(mean) or mean.shape != scale.shape:
        raise AssertionError("Cached residue standardizer shape mismatch")
    features = (combined - mean) / np.maximum(scale, 1e-6)
    if not np.isfinite(features).all() or not np.isfinite(latent).all():
        raise ValueError("Cached stage produced non-finite features")
    return features.astype(np.float32), latent.astype(np.float32)


def _objective_by_name(name: str) -> TreeObjective:
    for objective in TREE_OBJECTIVES:
        if objective.name == name:
            return objective
    raise KeyError(name)


def _select_inner_objective(
    fold: int,
    inner_rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    tree_geometries: dict,
    device: torch.device,
    model_config: AdaptiveKernelConfig,
    training_config: TreeTrainingConfig,
    fold_dir: Path,
) -> dict:
    candidates = []
    histories = []
    runtime_rows = []
    for objective in TREE_OBJECTIVES:
        print(f"Fold {fold}: inner objective {objective.name}")
        result = train_tree_model(
            inner_rows,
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
                "outer_fold": fold,
                "objective": objective.name,
                "selected_epochs": int(result["best_epoch"]),
                "selection_score": float(result["best_score"]),
                **metrics,
            }
        )
        history = result["history"].copy()
        history["outer_fold"] = fold
        history["objective"] = objective.name
        histories.append(history)
        runtime_rows.append(
            {
                "outer_fold": fold,
                "stage": "inner_selection",
                "objective": objective.name,
                "seed": training_config.seed,
                "epochs": len(result["history"]),
                "training_seconds": result["training_seconds"],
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
    candidate_frame.to_csv(fold_dir / "inner_objective_selection.csv", index=False)
    pd.concat(histories, ignore_index=True).to_csv(
        fold_dir / "inner_training_history.csv",
        index=False,
    )
    pd.DataFrame(runtime_rows).to_csv(
        fold_dir / "inner_training_runtime.csv",
        index=False,
    )
    selection = {
        "outer_fold": fold,
        "selection_seed": training_config.seed,
        "selected_objective": str(chosen["objective"]),
        "selected_epochs": int(chosen["selected_epochs"]),
        "selection_score": float(chosen["selection_score"]),
        "validation_metrics": {
            metric: float(chosen[metric])
            for metric in (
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
        "test_was_used": False,
    }
    (fold_dir / "selection.json").write_text(
        json.dumps(selection, indent=2)
    )
    return selection


def _seed_complete(seed_dir: Path) -> bool:
    return all(
        (seed_dir / name).exists()
        for name in (
            "checkpoint.pt",
            "outer_predictions.csv.gz",
            "family_diagnostics.csv",
            "training_history.csv",
            "runtime.json",
        )
    )


def _run_outer_seed(
    fold: int,
    seed: int,
    outer_rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    tree_geometries: dict,
    selection: dict,
    model_config: AdaptiveKernelConfig,
    base_training_config: TreeTrainingConfig,
    device: torch.device,
    seed_dir: Path,
) -> None:
    seed_dir.mkdir(parents=True, exist_ok=True)
    objective = _objective_by_name(selection["selected_objective"])
    training_config = replace(base_training_config, seed=seed)
    print(
        f"Fold {fold}, seed {seed}: outer {objective.name} "
        f"for {selection['selected_epochs']} epochs"
    )
    result = refit_tree_model(
        outer_rows,
        features,
        kernel_store,
        tree_geometries,
        AdaptiveKernelWeighting(model_config),
        objective,
        training_config,
        int(selection["selected_epochs"]),
        device,
    )
    predictions, diagnostics = predict_tree_model(
        result["model"],
        outer_rows,
        features,
        kernel_store,
        "outer_test",
        device,
        METHOD,
    )
    predictions["outer_fold"] = fold
    predictions["seed"] = seed
    diagnostics["outer_fold"] = fold
    diagnostics["seed"] = seed
    predictions.to_csv(
        seed_dir / "outer_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    diagnostics.to_csv(seed_dir / "family_diagnostics.csv", index=False)
    history = result["history"].copy()
    history["outer_fold"] = fold
    history["seed"] = seed
    history["objective"] = objective.name
    history.to_csv(seed_dir / "training_history.csv", index=False)
    torch.save(
        {
            "state_dict": _cpu_state_dict(result["model"]),
            "outer_fold": fold,
            "seed": seed,
            "method_name": METHOD,
            "objective": asdict(objective),
            "training_config": asdict(training_config),
            "model_config": asdict(model_config),
            "epochs": int(selection["selected_epochs"]),
            "test_was_used": False,
        },
        seed_dir / "checkpoint.pt",
    )
    (seed_dir / "runtime.json").write_text(
        json.dumps(
            {
                "training_seconds": result["training_seconds"],
                "epochs": int(selection["selected_epochs"]),
                "prediction_seconds": float(diagnostics["forward_seconds"].sum()),
            },
            indent=2,
        )
    )
    del result
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def _aggregate_metrics(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method_name, group in evaluation.groupby("method_name", sort=False):
        for metric in PHYLOGENETIC_METRIC_NAMES:
            values = group[metric].dropna().to_numpy(dtype=float)
            mean, low, high = bootstrap_mean_ci(values, n_boot=8000, seed=42)
            rows.append(
                {
                    "method_name": method_name,
                    "metric": metric,
                    "n_families": len(values),
                    "mean": mean,
                    "median": float(np.median(values)),
                    "ci_2.5": low,
                    "ci_97.5": high,
                }
            )
    return pd.DataFrame(rows)


def _paired_comparisons(evaluation: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        (ENSEMBLE_METHOD, UNIFORM),
        (ENSEMBLE_METHOD, CURRENT_GRAPH),
        (ENSEMBLE_METHOD, CALIBRATED_GRAPH),
        (ENSEMBLE_METHOD, WEIGHT_FIRST_RESIDUAL),
        (ENSEMBLE_METHOD, BEST_CLUSTERING),
        (BEST_CLUSTERING, WEIGHT_FIRST_RESIDUAL),
    ]
    return pd.DataFrame(
        [
            paired_bootstrap(
                evaluation,
                first,
                second,
                metric,
                n_boot=8000,
                seed=42,
            )
            for first, second in pairs
            for metric in PHYLOGENETIC_METRIC_NAMES
        ]
    )


def _summarize(
    output_dir: Path,
    expected_seeds: tuple[int, ...],
    model_predictions_path: str | Path,
    clustering_predictions_path: str | Path,
    family_newicks: dict[str, str],
) -> dict[str, pd.DataFrame]:
    seed_dirs = sorted(output_dir.glob("fold_*/seed_*"))
    complete = [path for path in seed_dirs if _seed_complete(path)]
    if len(complete) != 5 * len(expected_seeds):
        raise RuntimeError(
            f"Expected {5 * len(expected_seeds)} complete outer fits, got {len(complete)}"
        )
    seed_predictions = pd.concat(
        [pd.read_csv(path / "outer_predictions.csv.gz") for path in complete],
        ignore_index=True,
    )
    seed_predictions.to_csv(
        output_dir / "outer_seed_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    ensemble_predictions, _ = ensemble_seed_predictions(
        seed_predictions,
        ENSEMBLE_METHOD,
    )
    ensemble_predictions.to_csv(
        output_dir / "ensemble_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    model_predictions = pd.read_csv(model_predictions_path)
    if set(model_predictions["method_name"]) != set(MODEL_METHODS):
        raise AssertionError("Expected three frozen learned baselines")
    clustering_predictions = pd.read_csv(clustering_predictions_path)
    clustering_predictions = clustering_predictions[
        clustering_predictions["method_name"].eq(BEST_CLUSTERING)
    ].copy()
    if clustering_predictions["FAM"].nunique() != 240:
        raise AssertionError("Expected the complete best clustering baseline")
    complete_predictions = pd.concat(
        [
            model_predictions,
            _uniform_predictions(model_predictions),
            clustering_predictions,
            ensemble_predictions,
        ],
        ignore_index=True,
    )
    evaluation = evaluate_phylogenetic_predictions(
        complete_predictions,
        family_newicks,
        rooting="midpoint",
    )
    if evaluation.groupby("method_name")["FAM"].nunique().ne(240).any():
        raise AssertionError("Every method must cover all 240 families")
    evaluation.to_csv(output_dir / "tree_metrics_per_family.csv", index=False)
    summary = _aggregate_metrics(evaluation)
    summary.to_csv(output_dir / "tree_metrics_summary.csv", index=False)
    comparisons = _paired_comparisons(evaluation)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    diagnostics = pd.concat(
        [pd.read_csv(path / "family_diagnostics.csv") for path in complete],
        ignore_index=True,
    )
    diagnostics.to_csv(output_dir / "family_diagnostics.csv", index=False)
    runtime_rows = []
    for path in complete:
        runtime = json.loads((path / "runtime.json").read_text())
        runtime_rows.append(
            {
                "outer_fold": int(path.parent.name.split("_")[-1]),
                "seed": int(path.name.split("_")[-1]),
                **runtime,
            }
        )
    runtime = pd.DataFrame(runtime_rows)
    runtime.to_csv(output_dir / "outer_runtime.csv", index=False)
    return {
        "seed_predictions": seed_predictions,
        "ensemble_predictions": ensemble_predictions,
        "evaluation": evaluation,
        "summary": summary,
        "comparisons": comparisons,
        "diagnostics": diagnostics,
        "runtime": runtime,
    }


def run_adaptive_kernel_cv(
    rows_path: str | Path,
    embedding_dir: str | Path,
    residue_store_dir: str | Path,
    pandit_path: str | Path,
    folds_path: str | Path,
    stage_cache_root: str | Path,
    model_predictions_path: str | Path,
    clustering_predictions_path: str | Path,
    output_dir: str | Path,
    device_name: str = "mps",
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    max_epochs: int = 20,
    patience: int = 4,
    reuse: bool = False,
) -> dict[str, pd.DataFrame]:
    source_rows = pd.read_csv(rows_path)
    test_families = set(
        source_rows.loc[source_rows["split"].eq("test"), "FAM"]
    )
    rows = source_rows[
        source_rows["split"].isin(["train", "validation"])
    ].reset_index(drop=True)
    if rows["FAM"].nunique() != 240 or set(rows["FAM"]) & test_families:
        raise AssertionError("Expected 240 development families without test")
    rows["split"] = "train"
    assignments = pd.read_csv(folds_path)
    if set(assignments["FAM"]) != set(rows["FAM"]):
        raise AssertionError("Fold assignments do not match development families")
    selected_folds = tuple(sorted(set(map(int, folds))))
    selected_seeds = tuple(sorted(set(map(int, seeds))))
    if not set(selected_folds).issubset(set(range(5))) or not selected_seeds:
        raise ValueError("Invalid folds or seeds")
    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(output_dir / "nested_cv_family_folds.csv", index=False)

    print("Loading frozen SaAMPLIFY features")
    embeddings = load_ordered_embeddings(rows, embedding_dir)
    centered = center_embeddings_within_families(rows, embeddings)
    residue_static = load_residue_static_features(rows, residue_store_dir)
    families = parse_pandit_families(pandit_path, rows["FAM"].unique())
    tree_geometries = build_tree_geometries(rows, families)
    family_newicks = {
        family_id: family["APH"] for family_id, family in families.items()
    }
    stage_cache_root = Path(stage_cache_root)
    base_training_config = TreeTrainingConfig(
        seed=42,
        max_epochs=max_epochs,
        patience=patience,
    )

    for fold in selected_folds:
        print(f"\n========== Adaptive kernel outer fold {fold + 1}/5 ==========")
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        inner_rows = _fold_rows(rows, assignments, fold, outer_stage=False)
        outer_rows = _fold_rows(rows, assignments, fold, outer_stage=True)
        selection_path = fold_dir / "selection.json"
        if reuse and selection_path.exists():
            selection = json.loads(selection_path.read_text())
            print(
                f"Fold {fold}: reused objective {selection['selected_objective']}"
            )
        else:
            inner_features, inner_latent = _load_cached_stage_features(
                rows,
                embeddings,
                centered,
                residue_static,
                stage_cache_root / f"fold_{fold}" / "inner_stage",
            )
            inner_kernel = FamilyKernelStore(rows, inner_latent)
            model_config = AdaptiveKernelConfig(input_dim=inner_features.shape[1])
            selection = _select_inner_objective(
                fold,
                inner_rows,
                inner_features,
                inner_kernel,
                tree_geometries,
                device,
                model_config,
                base_training_config,
                fold_dir,
            )
            del inner_features, inner_latent, inner_kernel
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
        if reuse and all(
            _seed_complete(fold_dir / f"seed_{seed}")
            for seed in selected_seeds
        ):
            print(f"Fold {fold}: all requested outer seeds reused")
            continue
        outer_features, outer_latent = _load_cached_stage_features(
            rows,
            embeddings,
            centered,
            residue_static,
            stage_cache_root / f"fold_{fold}" / "outer_stage",
        )
        outer_kernel = FamilyKernelStore(rows, outer_latent)
        model_config = AdaptiveKernelConfig(input_dim=outer_features.shape[1])
        for seed in selected_seeds:
            seed_dir = fold_dir / f"seed_{seed}"
            if reuse and _seed_complete(seed_dir):
                print(f"Fold {fold}, seed {seed}: reused")
                continue
            _run_outer_seed(
                fold,
                seed,
                outer_rows,
                outer_features,
                outer_kernel,
                tree_geometries,
                selection,
                model_config,
                base_training_config,
                device,
                seed_dir,
            )
        del outer_features, outer_latent, outer_kernel
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    result = _summarize(
        output_dir,
        selected_seeds,
        model_predictions_path,
        clustering_predictions_path,
        family_newicks,
    )
    protocol = {
        "development_population": (
            "original train-180 plus validation-60; current test-60 excluded"
        ),
        "outer_folds": 5,
        "inner_validation_families_per_fold": 39,
        "seeds": list(selected_seeds),
        "architecture": (
            "family-adaptive differentiable kernel density weighting in "
            "fold-local SaAMPLIFY PCA-128 geometry plus a small residue-summary "
            "residual head"
        ),
        "inference_requires_msa": False,
        "tree_used_during_inference": False,
        "tree_supervision": "PANDIT midpoint-rooted APH trees on training only",
        "inner_objectives": [asdict(objective) for objective in TREE_OBJECTIVES],
        "epoch_and_objective_selection": (
            "inner validation only: tree-W + 0.05 balanced-MAE + 0.05 log-Neff"
        ),
        "seed_ensemble": "equal arithmetic mean of normalized family weights",
        "frozen_embedding_model": "chandar-lab/SaAMPLIFY_120M last layer",
        "model_predictions_are_outer_frozen": True,
        "current_test_was_used": False,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, default=json_default)
    )
    metadata = {
        "complete_outer_folds": sorted(
            map(int, result["seed_predictions"]["outer_fold"].unique())
        ),
        "complete_seeds": sorted(
            map(int, result["seed_predictions"]["seed"].unique())
        ),
        "families_evaluated": int(result["evaluation"]["FAM"].nunique()),
        "current_test_was_used": False,
    }
    (output_dir / "summary_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--residue-store-dir", type=Path, required=True)
    parser.add_argument("--pandit", type=Path, required=True)
    parser.add_argument("--folds-path", type=Path, required=True)
    parser.add_argument("--stage-cache-root", type=Path, required=True)
    parser.add_argument("--model-predictions", type=Path, required=True)
    parser.add_argument("--clustering-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--folds", nargs="+", type=int, default=(0, 1, 2, 3, 4))
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=(42, 43, 44, 45, 46),
    )
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    result = run_adaptive_kernel_cv(
        rows_path=args.rows,
        embedding_dir=args.embedding_dir,
        residue_store_dir=args.residue_store_dir,
        pandit_path=args.pandit,
        folds_path=args.folds_path,
        stage_cache_root=args.stage_cache_root,
        model_predictions_path=args.model_predictions,
        clustering_predictions_path=args.clustering_predictions,
        output_dir=args.output,
        device_name=args.device,
        folds=tuple(args.folds),
        seeds=tuple(args.seeds),
        max_epochs=args.max_epochs,
        patience=args.patience,
        reuse=args.reuse,
    )
    print(
        result["summary"]
        .pivot(index="method_name", columns="metric", values="mean")
        .to_string()
    )


if __name__ == "__main__":
    main()
