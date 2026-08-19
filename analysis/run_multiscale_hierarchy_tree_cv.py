from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import family_indices
from analysis.distillation import center_embeddings_within_families
from analysis.embedding_feature_study import load_ordered_embeddings
from analysis.multiscale_hierarchy_models import (
    MultiscaleHierarchyConfig,
    MultiscaleHierarchyWeighting,
)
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
from analysis.run_adaptive_kernel_tree_cv import (
    ENSEMBLE_METHOD as ADAPTIVE_ENSEMBLE,
    _load_cached_stage_features,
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
    FamilyKernelStore,
    TreeTrainingConfig,
    build_tree_geometries,
    refit_tree_model,
)


METHOD = "sa_multiscale_hierarchy_knn_tree"
ENSEMBLE_METHOD = f"{METHOD}__seed_ensemble"
DIAGNOSTIC_KEYS = (
    "terminal_mass_fraction",
    "scale_0_fraction",
    "scale_1_fraction",
    "scale_2_fraction",
    "scale_3_fraction",
    "scale_4_fraction",
    "minimum_scale",
    "maximum_scale",
    "correction_rms",
    "terminal_alpha",
)


def _objective_by_name(name: str):
    for objective in TREE_OBJECTIVES:
        if objective.name == name:
            return objective
    raise KeyError(name)


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }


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


@torch.inference_mode()
def _predict(
    model: MultiscaleHierarchyWeighting,
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    split: str,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    parts = []
    diagnostics = []
    for family_id, index in family_indices(rows, split).items():
        feature_tensor = torch.from_numpy(features[index]).to(
            device=device, dtype=torch.float32
        )
        distances, statistics = kernel_store.tensors(family_id, device)
        started = time.perf_counter()
        output = model(feature_tensor, distances, statistics)
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        part = rows.loc[
            index, ["FAM", "ANO", "sequence", "phylo_weight"]
        ].copy()
        part["prediction_weight"] = output["weight"].cpu().numpy()
        part["zero_probability"] = np.nan
        part["method_name"] = METHOD
        parts.append(part)
        diagnostics.append(
            {
                "FAM": family_id,
                "ANO": len(index),
                "predicted_neff": float(output["neff"].cpu()),
                "forward_seconds": elapsed,
                **{
                    key: float(output[key].cpu()) for key in DIAGNOSTIC_KEYS
                },
            }
        )
    return pd.concat(parts, ignore_index=True), pd.DataFrame(diagnostics)


def _run_outer_seed(
    fold: int,
    seed: int,
    outer_rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    tree_geometries: dict,
    selection: dict,
    base_training_config: TreeTrainingConfig,
    device: torch.device,
    seed_dir: Path,
) -> None:
    seed_dir.mkdir(parents=True, exist_ok=True)
    objective = _objective_by_name(selection["selected_objective"])
    training_config = replace(base_training_config, seed=seed)
    model_config = MultiscaleHierarchyConfig(input_dim=features.shape[1])
    print(
        f"Fold {fold}, seed {seed}: fixed {objective.name} objective for "
        f"{selection['selected_epochs']} epochs"
    )
    result = refit_tree_model(
        outer_rows,
        features,
        kernel_store,
        tree_geometries,
        MultiscaleHierarchyWeighting(model_config),
        objective,
        training_config,
        int(selection["selected_epochs"]),
        device,
    )
    predictions, diagnostics = _predict(
        result["model"],
        outer_rows,
        features,
        kernel_store,
        "outer_test",
        device,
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
            "selection_source": "frozen adaptive-kernel inner selection",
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
    records = []
    for method_name, group in evaluation.groupby("method_name", sort=False):
        for metric in PHYLOGENETIC_METRIC_NAMES:
            values = group[metric].dropna().to_numpy(dtype=float)
            mean, low, high = bootstrap_mean_ci(values, n_boot=8000, seed=42)
            records.append(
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
    return pd.DataFrame(records)


def _paired_comparisons(evaluation: pd.DataFrame) -> pd.DataFrame:
    pairs = (
        (ENSEMBLE_METHOD, UNIFORM),
        (ENSEMBLE_METHOD, CURRENT_GRAPH),
        (ENSEMBLE_METHOD, CALIBRATED_GRAPH),
        (ENSEMBLE_METHOD, WEIGHT_FIRST_RESIDUAL),
        (ENSEMBLE_METHOD, ADAPTIVE_ENSEMBLE),
        (ENSEMBLE_METHOD, BEST_CLUSTERING),
        (ADAPTIVE_ENSEMBLE, WEIGHT_FIRST_RESIDUAL),
    )
    return pd.DataFrame(
        [
            paired_bootstrap(
                evaluation, first, second, metric, n_boot=8000, seed=42
            )
            for first, second in pairs
            for metric in PHYLOGENETIC_METRIC_NAMES
        ]
    )


def _summarize(
    output_dir: Path,
    expected_seeds: tuple[int, ...],
    model_predictions_path: str | Path,
    adaptive_predictions_path: str | Path,
    clustering_predictions_path: str | Path,
    family_newicks: dict[str, str],
) -> dict[str, pd.DataFrame]:
    complete = [
        path
        for path in sorted(output_dir.glob("fold_*/seed_*"))
        if _seed_complete(path)
    ]
    if len(complete) != 5 * len(expected_seeds):
        raise RuntimeError(
            f"Expected {5 * len(expected_seeds)} complete fits, got {len(complete)}"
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
        seed_predictions, ENSEMBLE_METHOD
    )
    ensemble_predictions.to_csv(
        output_dir / "ensemble_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    model_predictions = pd.read_csv(model_predictions_path)
    if set(model_predictions["method_name"]) != set(MODEL_METHODS):
        raise AssertionError("Expected the three frozen learned baselines")
    adaptive_predictions = pd.read_csv(adaptive_predictions_path)
    if set(adaptive_predictions["method_name"]) != {ADAPTIVE_ENSEMBLE}:
        raise AssertionError("Expected one frozen adaptive-kernel ensemble")
    clustering_predictions = pd.read_csv(clustering_predictions_path)
    clustering_predictions = clustering_predictions[
        clustering_predictions["method_name"].eq(BEST_CLUSTERING)
    ].copy()
    complete_predictions = pd.concat(
        [
            model_predictions,
            _uniform_predictions(model_predictions),
            adaptive_predictions,
            clustering_predictions,
            ensemble_predictions,
        ],
        ignore_index=True,
    )
    evaluation = evaluate_phylogenetic_predictions(
        complete_predictions, family_newicks, rooting="midpoint"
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
        runtime_rows.append(
            {
                "outer_fold": int(path.parent.name.split("_")[-1]),
                "seed": int(path.name.split("_")[-1]),
                **json.loads((path / "runtime.json").read_text()),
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


def run_multiscale_hierarchy_cv(
    rows_path: str | Path,
    embedding_dir: str | Path,
    residue_store_dir: str | Path,
    pandit_path: str | Path,
    folds_path: str | Path,
    stage_cache_root: str | Path,
    frozen_selection_root: str | Path,
    model_predictions_path: str | Path,
    adaptive_predictions_path: str | Path,
    clustering_predictions_path: str | Path,
    output_dir: str | Path,
    device_name: str = "mps",
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    reuse: bool = False,
    summarize: bool = True,
) -> dict[str, pd.DataFrame]:
    source_rows = pd.read_csv(rows_path)
    test_families = set(
        source_rows.loc[source_rows["split"].eq("test"), "FAM"]
    )
    rows = source_rows[
        source_rows["split"].isin(["train", "validation"])
    ].reset_index(drop=True)
    if rows["FAM"].nunique() != 240 or set(rows["FAM"]) & test_families:
        raise AssertionError("Expected development-240 without test")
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

    print("Loading the exact frozen features used by adaptive-kernel")
    embeddings = load_ordered_embeddings(rows, embedding_dir)
    centered = center_embeddings_within_families(rows, embeddings)
    residue_static = load_residue_static_features(rows, residue_store_dir)
    families = parse_pandit_families(pandit_path, rows["FAM"].unique())
    tree_geometries = build_tree_geometries(rows, families)
    family_newicks = {
        family_id: family["APH"] for family_id, family in families.items()
    }
    stage_cache_root = Path(stage_cache_root)
    frozen_selection_root = Path(frozen_selection_root)
    base_training_config = TreeTrainingConfig(seed=42, max_epochs=20, patience=4)

    for fold in selected_folds:
        print(f"\n========== Multiscale hierarchy outer fold {fold + 1}/5 ==========")
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        selection = json.loads(
            (frozen_selection_root / f"fold_{fold}" / "selection.json").read_text()
        )
        frozen_copy = {
            **selection,
            "selection_source": "adaptive-kernel experiment; frozen before this model",
            "new_model_was_used_for_selection": False,
        }
        (fold_dir / "frozen_selection.json").write_text(
            json.dumps(frozen_copy, indent=2)
        )
        if reuse and all(
            _seed_complete(fold_dir / f"seed_{seed}") for seed in selected_seeds
        ):
            print(f"Fold {fold}: all requested seeds reused")
            continue
        outer_rows = _fold_rows(rows, assignments, fold, outer_stage=True)
        outer_features, outer_latent = _load_cached_stage_features(
            rows,
            embeddings,
            centered,
            residue_static,
            stage_cache_root / f"fold_{fold}" / "outer_stage",
        )
        kernel_store = FamilyKernelStore(rows, outer_latent)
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
                kernel_store,
                tree_geometries,
                selection,
                base_training_config,
                device,
                seed_dir,
            )
        del outer_features, outer_latent, kernel_store
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    if not summarize:
        return {
            "partial": pd.DataFrame(
                {
                    "completed_fold": list(selected_folds),
                    "requested_seed_count": len(selected_seeds),
                }
            )
        }

    result = _summarize(
        output_dir,
        selected_seeds,
        model_predictions_path,
        adaptive_predictions_path,
        clustering_predictions_path,
        family_newicks,
    )
    protocol = {
        "development_population": "train-180 plus validation-60; test-60 excluded",
        "outer_folds": 5,
        "seeds": list(selected_seeds),
        "architecture": (
            "fine-to-coarse recurrent soft-clade network over nested 2/4/16/64/all "
            "neighbourhoods; terminal mass starts from nearest-neighbour distance, "
            "internal branch mass is apportioned in proportion to finer-level mass, "
            "and six additive component distributions are mixed per family"
        ),
        "controlled_change": "model architecture only",
        "features": "byte-identical fold-local cached features used by adaptive-kernel",
        "pairwise_geometry": "same fold-local SaAMPLIFY PCA-128 cosine distances",
        "optimizer_and_loss": "same TreeTrainingConfig and TreeObjective definitions",
        "epochs_and_objective": (
            "copied per fold from adaptive-kernel inner selection before this model; "
            "no retuning"
        ),
        "inference_requires_msa": False,
        "tree_used_during_inference": False,
        "tree_supervision": "PANDIT midpoint-rooted trees on outer-train only",
        "frozen_embedding_model": "chandar-lab/SaAMPLIFY_120M last layer",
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
    parser.add_argument("--frozen-selection-root", type=Path, required=True)
    parser.add_argument("--model-predictions", type=Path, required=True)
    parser.add_argument("--adaptive-predictions", type=Path, required=True)
    parser.add_argument("--clustering-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--folds", nargs="+", type=int, default=(0, 1, 2, 3, 4))
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44, 45, 46))
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--skip-summary", action="store_true")
    args = parser.parse_args()
    result = run_multiscale_hierarchy_cv(
        rows_path=args.rows,
        embedding_dir=args.embedding_dir,
        residue_store_dir=args.residue_store_dir,
        pandit_path=args.pandit,
        folds_path=args.folds_path,
        stage_cache_root=args.stage_cache_root,
        frozen_selection_root=args.frozen_selection_root,
        model_predictions_path=args.model_predictions,
        adaptive_predictions_path=args.adaptive_predictions,
        clustering_predictions_path=args.clustering_predictions,
        output_dir=args.output,
        device_name=args.device,
        folds=tuple(args.folds),
        seeds=tuple(args.seeds),
        reuse=args.reuse,
        summarize=not args.skip_summary,
    )
    if "summary" in result:
        print(
            result["summary"]
            .pivot(index="method_name", columns="metric", values="mean")
            .to_string()
        )
    else:
        print(result["partial"].to_string(index=False))


if __name__ == "__main__":
    main()
