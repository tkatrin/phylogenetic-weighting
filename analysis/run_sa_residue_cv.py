from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import (
    TrainingConfig,
    set_reproducible_seed,
)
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
from analysis.nested_grouped_cv import (
    NestedCVConfig,
    make_nested_family_folds,
    prepare_fold_geometry,
)
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    json_default,
    paired_bootstrap,
    parse_pandit_families,
)
from analysis.run_sa_advanced_models import _standardize
from analysis.sa_advanced_models import (
    GraphSpec,
    RankingObjective,
    build_family_graphs,
    predict_graph_model,
    refit_graph_model,
    train_graph_model,
)
from analysis.sa_residue_models import (
    ListwiseTrainingConfig,
    ProjectedResidueStore,
    ResidualGraphConfig,
    ResidueAwareConfig,
    ResidueAwareMLP,
    ResidueResidualGraph,
    ensemble_seed_predictions,
    load_residue_static_features,
    predict_residue_model,
    refit_residue_model,
    target_family_ranks,
    train_residue_model,
)


CURRENT_GRAPH = "current_graph"
RESIDUE_MLP = "residue_aware_mlp"
RESIDUAL_GRAPH = "residue_residual_graph"
METHODS = (CURRENT_GRAPH, RESIDUE_MLP, RESIDUAL_GRAPH)


def _fold_rows(
    rows: pd.DataFrame,
    assignments: pd.DataFrame,
    fold: int,
    outer_stage: bool,
) -> pd.DataFrame:
    role = assignments[
        assignments["outer_fold"].eq(fold)
    ].set_index("FAM")["role"]
    result = rows.copy()
    if outer_stage:
        result["split"] = result["FAM"].map(
            lambda family_id: (
                "outer_test"
                if role[family_id] == "outer_test"
                else "train"
            )
        )
    else:
        result["split"] = result["FAM"].map(
            {
                family_id: (
                    "train"
                    if family_role == "inner_train"
                    else "validation"
                    if family_role == "inner_validation"
                    else "outer_test"
                )
                for family_id, family_role in role.items()
            }
        )
    if result["split"].isna().any():
        raise AssertionError("Incomplete family roles")
    return result


def _prepare_stage(
    rows: pd.DataFrame,
    stage_rows: pd.DataFrame,
    embeddings: np.ndarray,
    centered: np.ndarray,
    fixed_geometry: np.ndarray,
    residue_static: np.ndarray,
    families: dict[str, dict],
    pandit_path: Path,
    stage_dir: Path,
    seed: int,
) -> dict:
    stage_dir.mkdir(parents=True, exist_ok=True)
    fit_mask = stage_rows["split"].eq("train").to_numpy()
    if not fit_mask.any():
        raise AssertionError("Stage has no training families")
    probe_rows = rows.loc[fit_mask].reset_index(drop=True).copy()
    probe_rows["split"] = "train"
    probe = fit_evolutionary_distance_probe(
        probe_rows,
        embeddings[fit_mask],
        pandit_path,
        stage_dir / "distance_probe",
        FeatureStudyConfig(seed=seed),
        families=families,
    )
    geometry, geometry_runtime = prepare_fold_geometry(
        rows,
        embeddings,
        fixed_geometry,
        probe["top_indices"],
        probe["raw_coefficient"],
        stage_dir / "native_geometry.npz",
        NestedCVConfig(
            seed=seed,
            expected_families=rows["FAM"].nunique(),
            cache_version=8,
        ),
    )
    geometry_runtime.to_csv(
        stage_dir / "native_geometry_runtime.csv",
        index=False,
    )
    projector = fit_student_pca_control(
        centered,
        fit_mask,
        256,
        seed,
    )
    projector.save(stage_dir / "centered_pca256.npz")
    full_latent = projector.transform(centered)
    latent = full_latent[:, :128]
    latent_geometry, latent_runtime = latent_geometry_features(
        rows,
        latent,
    )
    latent_runtime.to_csv(
        stage_dir / "pca128_geometry_runtime.csv",
        index=False,
    )
    augmented = build_augmented_features(
        embeddings,
        geometry,
        latent,
        latent_geometry,
    )
    baseline_features, baseline_mean, baseline_scale = _standardize(
        augmented,
        fit_mask,
    )
    residue_combined = np.hstack(
        [augmented, residue_static]
    ).astype(np.float32)
    residue_features, residue_mean, residue_scale = _standardize(
        residue_combined,
        fit_mask,
    )
    np.savez_compressed(
        stage_dir / "feature_standardizers.npz",
        baseline_mean=baseline_mean,
        baseline_scale=baseline_scale,
        residue_mean=residue_mean,
        residue_scale=residue_scale,
    )
    graphs = build_family_graphs(
        rows,
        latent,
        k_values=(10,),
    )[10]
    metadata = {
        "fit_families": int(stage_rows.loc[fit_mask, "FAM"].nunique()),
        "baseline_feature_dim": int(baseline_features.shape[1]),
        "residue_static_feature_dim": int(residue_static.shape[1]),
        "residue_model_static_dim": int(residue_features.shape[1]),
        "graph": "fold-local centered PCA-128 kNN, k=10",
        "test_was_used": False,
    }
    (stage_dir / "stage_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    return {
        "baseline_features": baseline_features,
        "residue_features": residue_features,
        "graphs": graphs,
        "metadata": metadata,
    }


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
    }


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    metadata: dict,
) -> None:
    torch.save(
        {
            "state_dict": _cpu_state_dict(model),
            **metadata,
        },
        path,
    )


def _seed_complete(seed_dir: Path) -> bool:
    return all(
        (seed_dir / name).exists()
        for name in (
            "inner_selection.json",
            "outer_predictions.csv.gz",
            "outer_evaluation.csv",
            "training_history.csv",
            "runtime.csv",
        )
    )


def _load_seed(seed_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "predictions": pd.read_csv(
            seed_dir / "outer_predictions.csv.gz"
        ),
        "evaluation": pd.read_csv(seed_dir / "outer_evaluation.csv"),
        "history": pd.read_csv(seed_dir / "training_history.csv"),
        "runtime": pd.read_csv(seed_dir / "runtime.csv"),
        "selection": pd.DataFrame(
            [json.loads((seed_dir / "inner_selection.json").read_text())]
        ),
    }


def _run_one_seed(
    seed: int,
    fold: int,
    inner_rows: pd.DataFrame,
    outer_rows: pd.DataFrame,
    inner_stage: dict,
    outer_stage: dict,
    target_ranks: np.ndarray,
    store: ProjectedResidueStore,
    device: torch.device,
    seed_dir: Path,
    max_epochs: int,
    patience: int,
    fixed_selection: dict | None = None,
) -> dict[str, pd.DataFrame]:
    seed_dir.mkdir(parents=True, exist_ok=True)
    baseline_spec = GraphSpec(
        name="knn10_layers2",
        k=10,
        message_layers=2,
    )
    baseline_objective = RankingObjective(name="standard_multitask")
    baseline_training = TrainingConfig(
        seed=seed,
        max_epochs=max_epochs,
        patience=patience,
        learning_rate=8e-4,
        weight_decay=2e-4,
    )
    listwise_training = ListwiseTrainingConfig(
        seed=seed,
        max_epochs=max_epochs,
        patience=patience,
    )
    residue_config = ResidueAwareConfig(
        static_dim=inner_stage["residue_features"].shape[1],
    )
    residual_config = ResidualGraphConfig()
    history_parts = []
    runtime_rows = []
    if fixed_selection is None:
        print(f"Fold {fold}, seed {seed}: inner current graph")
        inner_baseline = train_graph_model(
            inner_rows,
            inner_stage["baseline_features"],
            inner_stage["graphs"],
            baseline_spec,
            baseline_training,
            baseline_objective,
            device,
            f"{CURRENT_GRAPH}__inner_fold{fold}_seed{seed}",
        )
        print(f"Fold {fold}, seed {seed}: inner residue-aware MLP")
        set_reproducible_seed(seed)
        inner_mlp = train_residue_model(
            inner_rows,
            inner_stage["residue_features"],
            target_ranks,
            store,
            ResidueAwareMLP(residue_config),
            listwise_training,
            device,
            f"{RESIDUE_MLP}__inner_fold{fold}_seed{seed}",
        )
        print(f"Fold {fold}, seed {seed}: inner residual graph")
        set_reproducible_seed(seed)
        inner_residual = train_residue_model(
            inner_rows,
            inner_stage["residue_features"],
            target_ranks,
            store,
            ResidueResidualGraph(
                inner_mlp["model"],
                residual_config,
            ),
            listwise_training,
            device,
            f"{RESIDUAL_GRAPH}__inner_fold{fold}_seed{seed}",
            inner_stage["graphs"],
        )
        selected_epochs = {
            CURRENT_GRAPH: int(inner_baseline["best_epoch"]),
            RESIDUE_MLP: int(inner_mlp["best_epoch"]),
            RESIDUAL_GRAPH: int(inner_residual["best_epoch"]),
        }
        inner_scores = {
            CURRENT_GRAPH: float(
                inner_baseline["best_validation_spearman"]
            ),
            RESIDUE_MLP: float(
                inner_mlp["best_validation_spearman"]
            ),
            RESIDUAL_GRAPH: float(
                inner_residual["best_validation_spearman"]
            ),
        }
        selection_source_seed = seed
        for method_name, result in (
            (CURRENT_GRAPH, inner_baseline),
            (RESIDUE_MLP, inner_mlp),
            (RESIDUAL_GRAPH, inner_residual),
        ):
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["seed"] = seed
            history["method_name"] = method_name
            history["stage"] = "inner_selection"
            history_parts.append(history)
            runtime_rows.append(
                {
                    "outer_fold": fold,
                    "seed": seed,
                    "method_name": method_name,
                    "stage": "inner_selection",
                    "training_seconds": result["training_seconds"],
                    "epochs": len(result["history"]),
                }
            )
        del inner_baseline, inner_residual, inner_mlp
        gc.collect()
    else:
        selected_epochs = {
            method: int(value)
            for method, value in fixed_selection[
                "selected_epochs"
            ].items()
        }
        inner_scores = {
            method: float(value)
            for method, value in fixed_selection[
                "inner_validation_spearman"
            ].items()
        }
        selection_source_seed = int(fixed_selection["seed"])
        print(
            f"Fold {fold}, seed {seed}: reusing epochs selected by "
            f"seed {selection_source_seed}"
        )
    selection = {
        "outer_fold": fold,
        "seed": seed,
        "selection_source_seed": selection_source_seed,
        "selected_epochs": selected_epochs,
        "inner_validation_spearman": inner_scores,
        "selection_metric": "macro family Spearman",
        "selection_reused_across_seeds": fixed_selection is not None,
        "test_was_used": False,
    }
    (seed_dir / "inner_selection.json").write_text(
        json.dumps(selection, indent=2)
    )

    print(f"Fold {fold}, seed {seed}: outer current graph refit")
    outer_baseline = refit_graph_model(
        outer_rows,
        outer_stage["baseline_features"],
        outer_stage["graphs"],
        baseline_spec,
        baseline_training,
        baseline_objective,
        selected_epochs[CURRENT_GRAPH],
        device,
    )
    baseline_predictions, baseline_evaluation = predict_graph_model(
        outer_baseline["model"],
        outer_stage["baseline_features"],
        outer_rows,
        outer_stage["graphs"],
        "outer_test",
        device,
        CURRENT_GRAPH,
    )
    print(f"Fold {fold}, seed {seed}: outer residue-aware MLP refit")
    set_reproducible_seed(seed)
    outer_mlp = refit_residue_model(
        outer_rows,
        outer_stage["residue_features"],
        target_ranks,
        store,
        ResidueAwareMLP(
            replace(
                residue_config,
                static_dim=outer_stage["residue_features"].shape[1],
            )
        ),
        listwise_training,
        selected_epochs[RESIDUE_MLP],
        device,
    )
    mlp_predictions, mlp_evaluation = predict_residue_model(
        outer_mlp["model"],
        outer_stage["residue_features"],
        outer_rows,
        store,
        "outer_test",
        device,
        RESIDUE_MLP,
    )
    print(f"Fold {fold}, seed {seed}: outer residual graph refit")
    set_reproducible_seed(seed)
    outer_residual = refit_residue_model(
        outer_rows,
        outer_stage["residue_features"],
        target_ranks,
        store,
        ResidueResidualGraph(
            outer_mlp["model"],
            residual_config,
        ),
        listwise_training,
        selected_epochs[RESIDUAL_GRAPH],
        device,
        outer_stage["graphs"],
    )
    residual_predictions, residual_evaluation = predict_residue_model(
        outer_residual["model"],
        outer_stage["residue_features"],
        outer_rows,
        store,
        "outer_test",
        device,
        RESIDUAL_GRAPH,
        outer_stage["graphs"],
    )

    for method_name, result, model in (
        (CURRENT_GRAPH, outer_baseline, outer_baseline["model"]),
        (RESIDUE_MLP, outer_mlp, outer_mlp["model"]),
        (RESIDUAL_GRAPH, outer_residual, outer_residual["model"]),
    ):
        history = result["history"].copy()
        history["outer_fold"] = fold
        history["seed"] = seed
        history["method_name"] = method_name
        history["stage"] = "outer_refit"
        history_parts.append(history)
        runtime_rows.append(
            {
                "outer_fold": fold,
                "seed": seed,
                "method_name": method_name,
                "stage": "outer_refit",
                "training_seconds": result["training_seconds"],
                "epochs": selected_epochs[method_name],
            }
        )
        metadata = {
            "outer_fold": fold,
            "seed": seed,
            "method_name": method_name,
            "selected_epochs": selected_epochs[method_name],
            "backbone": "chandar-lab/SaAMPLIFY_120M",
            "test_was_used": False,
        }
        if method_name != CURRENT_GRAPH:
            metadata.update(
                {
                    "residue_config": asdict(
                        replace(
                            residue_config,
                            static_dim=outer_stage[
                                "residue_features"
                            ].shape[1],
                        )
                    ),
                    "listwise_training_config": asdict(
                        listwise_training
                    ),
                }
            )
        _save_checkpoint(
            seed_dir / f"{method_name}.pt",
            model,
            metadata,
        )

    prediction_parts = [
        baseline_predictions,
        mlp_predictions,
        residual_predictions,
    ]
    evaluation_parts = [
        baseline_evaluation,
        mlp_evaluation,
        residual_evaluation,
    ]
    for frame in prediction_parts + evaluation_parts:
        frame["outer_fold"] = fold
        frame["seed"] = seed
    predictions = pd.concat(prediction_parts, ignore_index=True)
    evaluation = pd.concat(evaluation_parts, ignore_index=True)
    history = pd.concat(history_parts, ignore_index=True, sort=False)
    runtime = pd.DataFrame(runtime_rows)
    predictions.to_csv(
        seed_dir / "outer_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    evaluation.to_csv(seed_dir / "outer_evaluation.csv", index=False)
    history.to_csv(seed_dir / "training_history.csv", index=False)
    runtime.to_csv(seed_dir / "runtime.csv", index=False)
    return {
        "predictions": predictions,
        "evaluation": evaluation,
        "history": history,
        "runtime": runtime,
        "selection": pd.DataFrame([selection]),
    }


def summarize_available_folds(
    output_dir: Path,
    expected_seeds: tuple[int, ...],
) -> dict[str, pd.DataFrame]:
    loaded = []
    for seed_dir in sorted(output_dir.glob("fold_*/seed_*")):
        if _seed_complete(seed_dir):
            loaded.append(_load_seed(seed_dir))
    if not loaded:
        raise RuntimeError("No completed residue-aware folds")
    predictions = pd.concat(
        [item["predictions"] for item in loaded],
        ignore_index=True,
    )
    evaluation = pd.concat(
        [item["evaluation"] for item in loaded],
        ignore_index=True,
    )
    history = pd.concat(
        [item["history"] for item in loaded],
        ignore_index=True,
        sort=False,
    )
    runtime = pd.concat(
        [item["runtime"] for item in loaded],
        ignore_index=True,
    )
    selection = pd.concat(
        [item["selection"] for item in loaded],
        ignore_index=True,
    )
    predictions.to_csv(
        output_dir / "outer_seed_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    evaluation.to_csv(
        output_dir / "outer_seed_evaluation.csv",
        index=False,
    )
    history.to_csv(output_dir / "training_history.csv", index=False)
    runtime.to_csv(output_dir / "training_runtime.csv", index=False)
    selection.to_csv(output_dir / "inner_selection.csv", index=False)

    ensemble_prediction_parts = []
    ensemble_evaluation_parts = []
    available_seeds = tuple(sorted(predictions["seed"].unique()))
    complete_ensemble = available_seeds == tuple(sorted(expected_seeds))
    for method_name in METHODS:
        part = predictions[
            predictions["method_name"].eq(method_name)
        ].copy()
        ensemble_name = f"{method_name}__seed_ensemble"
        ensemble_predictions, ensemble_evaluation = (
            ensemble_seed_predictions(part, ensemble_name)
        )
        ensemble_prediction_parts.append(ensemble_predictions)
        ensemble_evaluation_parts.append(ensemble_evaluation)
    ensemble_predictions = pd.concat(
        ensemble_prediction_parts,
        ignore_index=True,
    )
    ensemble_evaluation = pd.concat(
        ensemble_evaluation_parts,
        ignore_index=True,
    )
    ensemble_predictions.to_csv(
        output_dir / "ensemble_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    ensemble_evaluation.to_csv(
        output_dir / "ensemble_evaluation.csv",
        index=False,
    )
    summary = aggregate_evaluation(ensemble_evaluation)
    summary.to_csv(output_dir / "ensemble_summary.csv", index=False)

    comparisons = []
    baseline_name = f"{CURRENT_GRAPH}__seed_ensemble"
    for method_name in (
        f"{RESIDUE_MLP}__seed_ensemble",
        f"{RESIDUAL_GRAPH}__seed_ensemble",
    ):
        for metric in METRIC_NAMES:
            comparisons.append(
                paired_bootstrap(
                    ensemble_evaluation,
                    method_name,
                    baseline_name,
                    metric,
                    n_boot=4000,
                    seed=42,
                )
            )
    comparison_frame = pd.DataFrame(comparisons)
    comparison_frame.to_csv(
        output_dir / "paired_comparisons.csv",
        index=False,
    )
    metadata = {
        "available_outer_folds": sorted(
            int(value) for value in predictions["outer_fold"].unique()
        ),
        "available_seeds": list(map(int, available_seeds)),
        "expected_seeds": list(map(int, expected_seeds)),
        "complete_five_seed_ensemble": complete_ensemble,
        "development_families_evaluated": int(
            ensemble_evaluation["FAM"].nunique()
        ),
        "current_test_was_used": False,
    }
    (output_dir / "summary_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    return {
        "predictions": predictions,
        "evaluation": evaluation,
        "ensemble_predictions": ensemble_predictions,
        "ensemble_evaluation": ensemble_evaluation,
        "summary": summary,
        "comparisons": comparison_frame,
        "selection": selection,
        "runtime": runtime,
    }


def run_residue_cv(
    rows_path: str | Path,
    embedding_dir: str | Path,
    residue_store_dir: str | Path,
    pandit_path: str | Path,
    output_dir: str | Path,
    device_name: str = "cpu",
    folds: tuple[int, ...] = (0, 1, 2, 3, 4),
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    max_epochs: int = 30,
    patience: int = 6,
    reuse: bool = False,
) -> dict[str, pd.DataFrame]:
    rows = pd.read_csv(rows_path)
    rows = rows[~rows["split"].eq("test")].reset_index(drop=True)
    if rows["FAM"].nunique() != 240:
        raise AssertionError("Expected 240 development families")
    if set(rows["split"]) != {"train", "validation"}:
        raise AssertionError("Expected original train and validation splits")
    if rows.duplicated(["FAM", "sequence"]).any():
        raise AssertionError("Sequences must be unique within family")
    rows["split"] = "train"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pandit_path = Path(pandit_path)
    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    cv_config = NestedCVConfig(
        seed=42,
        outer_folds=5,
        inner_validation_fraction=0.20,
        size_bins=5,
        expected_families=240,
        cache_version=8,
    )
    assignments = make_nested_family_folds(rows, cv_config)
    assignments.to_csv(
        output_dir / "nested_cv_family_folds.csv",
        index=False,
    )
    selected_folds = tuple(sorted(set(map(int, folds))))
    if not set(selected_folds).issubset(set(range(cv_config.outer_folds))):
        raise ValueError("folds must lie between 0 and 4")
    selected_seeds = tuple(sorted(set(map(int, seeds))))
    if not selected_seeds:
        raise ValueError("At least one seed is required")

    print("Loading mean-pooled SaAMPLIFY embeddings and residue summaries")
    embeddings = load_ordered_embeddings(rows, embedding_dir)
    centered = center_embeddings_within_families(rows, embeddings)
    fixed_geometry, fixed_runtime = latent_geometry_features(rows, embeddings)
    fixed_runtime.to_csv(
        output_dir / "fixed_geometry_runtime.csv",
        index=False,
    )
    residue_static = load_residue_static_features(
        rows,
        residue_store_dir,
    )
    store = ProjectedResidueStore(residue_store_dir, rows)
    target_ranks = target_family_ranks(rows)
    families = parse_pandit_families(
        pandit_path,
        rows["FAM"].unique(),
    )

    for fold in selected_folds:
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if reuse and all(
            _seed_complete(fold_dir / f"seed_{seed}")
            for seed in selected_seeds
        ):
            print(f"Fold {fold}: all requested seeds reused")
            continue
        print(f"\n========== Residue-aware outer fold {fold + 1}/5 ==========")
        inner_rows = _fold_rows(rows, assignments, fold, outer_stage=False)
        outer_rows = _fold_rows(rows, assignments, fold, outer_stage=True)
        inner_stage = _prepare_stage(
            rows,
            inner_rows,
            embeddings,
            centered,
            fixed_geometry,
            residue_static,
            families,
            pandit_path,
            fold_dir / "inner_stage",
            42 + fold,
        )
        outer_stage = _prepare_stage(
            rows,
            outer_rows,
            embeddings,
            centered,
            fixed_geometry,
            residue_static,
            families,
            pandit_path,
            fold_dir / "outer_stage",
            142 + fold,
        )
        selection_seed = selected_seeds[0]
        selection_path = (
            fold_dir
            / f"seed_{selection_seed}"
            / "inner_selection.json"
        )
        fixed_selection = (
            json.loads(selection_path.read_text())
            if reuse and selection_path.exists()
            else None
        )
        for seed in selected_seeds:
            seed_dir = fold_dir / f"seed_{seed}"
            if reuse and _seed_complete(seed_dir):
                print(f"Fold {fold}, seed {seed}: reused")
                if seed == selection_seed and fixed_selection is None:
                    fixed_selection = json.loads(
                        (seed_dir / "inner_selection.json").read_text()
                    )
                continue
            result = _run_one_seed(
                seed,
                fold,
                inner_rows,
                outer_rows,
                inner_stage,
                outer_stage,
                target_ranks,
                store,
                device,
                seed_dir,
                max_epochs,
                patience,
                (
                    None
                    if seed == selection_seed
                    else fixed_selection
                ),
            )
            if seed == selection_seed:
                fixed_selection = result["selection"].iloc[0].to_dict()
            elif fixed_selection is None:
                raise RuntimeError(
                    "Selection seed must run before ensemble seeds"
                )
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

    result = summarize_available_folds(output_dir, selected_seeds)
    protocol = {
        "development_population": (
            "original train-180 plus validation-60; current test-60 excluded"
        ),
        "n_development_families": 240,
        "outer_folds": 5,
        "inner_validation_fraction": 0.20,
        "seeds": list(map(int, selected_seeds)),
        "epoch_selection_seed": int(selected_seeds[0]),
        "epoch_selection_across_seeds": (
            "selected once per fold on inner-validation and frozen for "
            "all five initialization seeds"
        ),
        "methods": list(METHODS),
        "primary_metric": "macro family Spearman",
        "secondary_metrics": list(METRIC_NAMES),
        "seed_ensemble": "equal arithmetic mean of normalized weights",
        "feature_transforms": (
            "evolutionary probe, PCA, geometry and standardization refit "
            "inside each inner/outer training population"
        ),
        "residue_representation": (
            "last SaAMPLIFY layer, fixed Gaussian projection 640->128, "
            "static summaries and four learned attention queries"
        ),
        "residual_graph": (
            "frozen residue-aware MLP plus centered kNN message-passing "
            "score correction"
        ),
        "current_test_was_used": False,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, default=json_default)
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--residue-store-dir", type=Path, required=True)
    parser.add_argument("--pandit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=(0, 1, 2, 3, 4),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=(42, 43, 44, 45, 46),
    )
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    result = run_residue_cv(
        rows_path=args.rows,
        embedding_dir=args.embedding_dir,
        residue_store_dir=args.residue_store_dir,
        pandit_path=args.pandit,
        output_dir=args.output,
        device_name=args.device,
        folds=tuple(args.folds),
        seeds=tuple(args.seeds),
        max_epochs=args.max_epochs,
        patience=args.patience,
        reuse=args.reuse,
    )
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
