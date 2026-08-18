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

from analysis.deepsets_model import TrainingConfig, set_reproducible_seed
from analysis.distillation import (
    center_embeddings_within_families,
    latent_geometry_features,
)
from analysis.embedding_feature_study import load_ordered_embeddings
from analysis.nested_grouped_cv import NestedCVConfig, make_nested_family_folds
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    evaluate_prediction_frame,
    json_default,
    paired_bootstrap,
    parse_pandit_families,
)
from analysis.run_sa_residue_cv import _fold_rows, _prepare_stage
from analysis.sa_advanced_models import (
    GraphSpec,
    RankingObjective,
    predict_graph_model,
    refit_graph_model,
)
from analysis.sa_residue_models import (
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
from analysis.weight_first_models import (
    WEIGHT_FIRST_PROFILES,
    WeightFirstProfile,
    absolute_error_diagnostics,
    fit_power_calibrator,
    power_calibrate_predictions,
)


CURRENT_GRAPH = "current_graph"
CALIBRATED_GRAPH = "current_graph_power_calibrated"
WEIGHT_FIRST_RESIDUAL = "residue_residual_weight_first"
METHODS = (
    CURRENT_GRAPH,
    CALIBRATED_GRAPH,
    WEIGHT_FIRST_RESIDUAL,
)


def _seed_complete(seed_dir: Path) -> bool:
    return all(
        (seed_dir / name).exists()
        for name in (
            "outer_predictions.csv.gz",
            "outer_evaluation.csv",
            "training_history.csv",
            "runtime.csv",
        )
    )


def _load_baseline_predictions(baseline_dir: Path) -> pd.DataFrame:
    path = baseline_dir / "outer_seed_predictions.csv.gz"
    predictions = pd.read_csv(path)
    predictions = predictions[
        predictions["method_name"].eq(CURRENT_GRAPH)
    ].copy()
    key = ["outer_fold", "seed", "FAM", "sequence"]
    if predictions.duplicated(key).any():
        raise AssertionError("Baseline outer predictions are duplicated")
    expected = predictions["FAM"].nunique() * predictions["seed"].nunique()
    if predictions.groupby(["FAM", "sequence"]).size().nunique() != 1:
        raise AssertionError("Incomplete baseline seed predictions")
    if predictions["seed"].nunique() != 5 or expected <= 0:
        raise AssertionError("Expected the complete five-seed baseline")
    return predictions


def _baseline_selected_epochs(
    baseline_dir: Path,
    fold: int,
) -> int:
    selection = json.loads(
        (
            baseline_dir
            / f"fold_{fold}"
            / "seed_42"
            / "inner_selection.json"
        ).read_text()
    )
    return int(selection["selected_epochs"][CURRENT_GRAPH])


def _validation_means(evaluation: pd.DataFrame) -> dict[str, float]:
    return {
        metric: float(evaluation[metric].mean())
        for metric in METRIC_NAMES
    }


def _select_profile(
    candidates: pd.DataFrame,
    baseline_metrics: dict[str, float],
) -> tuple[pd.Series, pd.DataFrame]:
    candidates = candidates.copy()
    candidates["rmse_feasible"] = (
        candidates["rmse"] <= baseline_metrics["rmse"] + 0.005
    )
    candidates["neff_feasible"] = (
        candidates["neff_err"] <= baseline_metrics["neff_err"] + 0.010
    )
    candidates["js_feasible"] = (
        candidates["js"] <= baseline_metrics["js"] + 0.001
    )
    candidates["feasible"] = candidates[
        ["rmse_feasible", "neff_feasible", "js_feasible"]
    ].all(axis=1)
    candidates["fallback_score"] = (
        candidates["mae"]
        + np.maximum(
            candidates["rmse"] - baseline_metrics["rmse"] - 0.005,
            0.0,
        )
        + np.maximum(
            candidates["neff_err"] - baseline_metrics["neff_err"] - 0.010,
            0.0,
        )
        + 5.0
        * np.maximum(
            candidates["js"] - baseline_metrics["js"] - 0.001,
            0.0,
        )
    )
    feasible = candidates[candidates["feasible"]]
    if len(feasible):
        selected_index = feasible["mae"].idxmin()
        candidates["selection_rule"] = (
            "lowest macro MAE among profiles satisfying RMSE/Neff/JS constraints"
        )
    else:
        selected_index = candidates["fallback_score"].idxmin()
        candidates["selection_rule"] = (
            "predefined penalized fallback because no profile met all constraints"
        )
    candidates["selected"] = candidates.index == selected_index
    return candidates.loc[selected_index], candidates


def _fit_inner_selection(
    fold: int,
    inner_rows: pd.DataFrame,
    inner_stage: dict,
    target_ranks: np.ndarray,
    store: ProjectedResidueStore,
    device: torch.device,
    baseline_dir: Path,
    fold_dir: Path,
    max_epochs: int,
    patience: int,
) -> dict:
    baseline_spec = GraphSpec(
        name="knn10_layers2",
        k=10,
        message_layers=2,
    )
    baseline_training = TrainingConfig(
        seed=42,
        max_epochs=max_epochs,
        patience=patience,
        learning_rate=8e-4,
        weight_decay=2e-4,
    )
    baseline_objective = RankingObjective(name="standard_multitask")
    baseline_epochs = _baseline_selected_epochs(baseline_dir, fold)
    print(
        f"Fold {fold}: inner current graph for calibration "
        f"({baseline_epochs} fixed epochs)"
    )
    baseline_started = time.perf_counter()
    inner_baseline = refit_graph_model(
        inner_rows,
        inner_stage["baseline_features"],
        inner_stage["graphs"],
        baseline_spec,
        baseline_training,
        baseline_objective,
        baseline_epochs,
        device,
    )
    calibration_predictions, calibration_evaluation = predict_graph_model(
        inner_baseline["model"],
        inner_stage["baseline_features"],
        inner_rows,
        inner_stage["graphs"],
        "validation",
        device,
        CURRENT_GRAPH,
    )
    calibration = fit_power_calibrator(calibration_predictions)
    calibrated_inner = power_calibrate_predictions(
        calibration_predictions,
        calibration["alpha"],
        CALIBRATED_GRAPH,
    )
    calibrated_inner_evaluation = evaluate_prediction_frame(
        calibrated_inner,
        calibrated_inner["prediction_weight"].to_numpy(),
        CALIBRATED_GRAPH,
    )
    baseline_metrics = _validation_means(calibration_evaluation)
    calibration_metrics = _validation_means(calibrated_inner_evaluation)
    calibration_predictions.to_csv(
        fold_dir / "calibration_inner_predictions.csv.gz",
        index=False,
        compression="gzip",
    )

    history_parts = []
    runtime_rows = [
        {
            "outer_fold": fold,
            "stage": "inner_calibration",
            "profile": "current_graph",
            "model_part": "current_graph",
            "training_seconds": inner_baseline["training_seconds"],
            "wall_seconds": time.perf_counter() - baseline_started,
            "epochs": baseline_epochs,
        }
    ]
    candidate_rows = []
    residue_config = ResidueAwareConfig(
        static_dim=inner_stage["residue_features"].shape[1],
    )
    residual_config = ResidualGraphConfig()
    for profile in WEIGHT_FIRST_PROFILES:
        config = profile.training_config(42, max_epochs, patience)
        print(f"Fold {fold}: inner profile {profile.name}, MLP")
        set_reproducible_seed(42)
        mlp = train_residue_model(
            inner_rows,
            inner_stage["residue_features"],
            target_ranks,
            store,
            ResidueAwareMLP(residue_config),
            config,
            device,
            f"{WEIGHT_FIRST_RESIDUAL}__{profile.name}__mlp",
        )
        print(f"Fold {fold}: inner profile {profile.name}, residual")
        set_reproducible_seed(42)
        residual = train_residue_model(
            inner_rows,
            inner_stage["residue_features"],
            target_ranks,
            store,
            ResidueResidualGraph(mlp["model"], residual_config),
            config,
            device,
            f"{WEIGHT_FIRST_RESIDUAL}__{profile.name}",
            inner_stage["graphs"],
        )
        profile_predictions, _ = predict_residue_model(
            residual["model"],
            inner_stage["residue_features"],
            inner_rows,
            store,
            "validation",
            device,
            f"{WEIGHT_FIRST_RESIDUAL}__{profile.name}",
            inner_stage["graphs"],
        )
        profile_calibration = fit_power_calibrator(
            profile_predictions,
            constraint_reference=baseline_metrics,
        )
        profile_predictions = power_calibrate_predictions(
            profile_predictions,
            profile_calibration["alpha"],
            f"{WEIGHT_FIRST_RESIDUAL}__{profile.name}",
        )
        evaluation = evaluate_prediction_frame(
            profile_predictions,
            profile_predictions["prediction_weight"].to_numpy(),
            f"{WEIGHT_FIRST_RESIDUAL}__{profile.name}",
        )
        metrics = _validation_means(evaluation)
        candidate_rows.append(
            {
                "outer_fold": fold,
                "profile": profile.name,
                "mlp_epochs": int(mlp["best_epoch"]),
                "residual_epochs": int(residual["best_epoch"]),
                "residual_alpha": float(profile_calibration["alpha"]),
                "calibration_feasible": bool(
                    profile_calibration["feasible"]
                ),
                "calibration_selection_rule": str(
                    profile_calibration["selection_rule"]
                ),
                **metrics,
            }
        )
        for model_part, result in (("mlp", mlp), ("residual", residual)):
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["profile"] = profile.name
            history["model_part"] = model_part
            history["stage"] = "inner_profile_selection"
            history_parts.append(history)
            runtime_rows.append(
                {
                    "outer_fold": fold,
                    "stage": "inner_profile_selection",
                    "profile": profile.name,
                    "model_part": model_part,
                    "training_seconds": result["training_seconds"],
                    "wall_seconds": result["training_seconds"],
                    "epochs": len(result["history"]),
                }
            )
        del residual, mlp
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    selected, candidate_frame = _select_profile(
        pd.DataFrame(candidate_rows),
        baseline_metrics,
    )
    candidate_frame.to_csv(
        fold_dir / "inner_profile_selection.csv",
        index=False,
    )
    if history_parts:
        pd.concat(history_parts, ignore_index=True, sort=False).to_csv(
            fold_dir / "inner_training_history.csv",
            index=False,
        )
    pd.DataFrame(runtime_rows).to_csv(
        fold_dir / "inner_runtime.csv",
        index=False,
    )
    profile = next(
        item
        for item in WEIGHT_FIRST_PROFILES
        if item.name == selected["profile"]
    )
    selection = {
        "outer_fold": fold,
        "selection_seed": 42,
        "baseline_selected_epochs": baseline_epochs,
        "calibration": calibration,
        "baseline_inner_metrics": baseline_metrics,
        "calibrated_inner_metrics": calibration_metrics,
        "selected_profile": profile.to_dict(),
        "selected_mlp_epochs": int(selected["mlp_epochs"]),
        "selected_residual_epochs": int(selected["residual_epochs"]),
        "selected_residual_alpha": float(selected["residual_alpha"]),
        "selected_profile_metrics": {
            metric: float(selected[metric])
            for metric in METRIC_NAMES
        },
        "selected_profile_feasible": bool(selected["feasible"]),
        "profile_selection_rule": str(selected["selection_rule"]),
        "constraints": {
            "rmse_tolerance_over_baseline": 0.005,
            "relative_neff_error_tolerance_over_baseline": 0.010,
            "js_tolerance_over_baseline": 0.001,
        },
        "test_was_used": False,
    }
    (fold_dir / "selection.json").write_text(
        json.dumps(selection, indent=2, default=json_default)
    )
    return selection


def _profile_from_selection(selection: dict) -> WeightFirstProfile:
    return WeightFirstProfile(**selection["selected_profile"])


def _run_outer_seed(
    fold: int,
    seed: int,
    outer_rows: pd.DataFrame,
    outer_stage: dict,
    target_ranks: np.ndarray,
    store: ProjectedResidueStore,
    device: torch.device,
    baseline_predictions: pd.DataFrame,
    selection: dict,
    seed_dir: Path,
    max_epochs: int,
    patience: int,
) -> None:
    seed_dir.mkdir(parents=True, exist_ok=True)
    baseline = baseline_predictions[
        baseline_predictions["outer_fold"].eq(fold)
        & baseline_predictions["seed"].eq(seed)
    ].copy()
    baseline["method_name"] = CURRENT_GRAPH
    expected_families = set(
        outer_rows.loc[outer_rows["split"].eq("outer_test"), "FAM"]
    )
    if set(baseline["FAM"]) != expected_families:
        raise AssertionError("Baseline prediction families do not match fold")
    calibrated = power_calibrate_predictions(
        baseline,
        float(selection["calibration"]["alpha"]),
        CALIBRATED_GRAPH,
    )

    profile = _profile_from_selection(selection)
    config = profile.training_config(seed, max_epochs, patience)
    residue_config = ResidueAwareConfig(
        static_dim=outer_stage["residue_features"].shape[1],
    )
    residual_config = ResidualGraphConfig()
    history_parts = []
    runtime_rows = []

    print(
        f"Fold {fold}, seed {seed}: outer weight-first MLP "
        f"({profile.name})"
    )
    set_reproducible_seed(seed)
    mlp = refit_residue_model(
        outer_rows,
        outer_stage["residue_features"],
        target_ranks,
        store,
        ResidueAwareMLP(residue_config),
        config,
        int(selection["selected_mlp_epochs"]),
        device,
    )
    print(f"Fold {fold}, seed {seed}: outer weight-first residual")
    set_reproducible_seed(seed)
    residual = refit_residue_model(
        outer_rows,
        outer_stage["residue_features"],
        target_ranks,
        store,
        ResidueResidualGraph(mlp["model"], residual_config),
        config,
        int(selection["selected_residual_epochs"]),
        device,
        outer_stage["graphs"],
    )
    weight_predictions, _ = predict_residue_model(
        residual["model"],
        outer_stage["residue_features"],
        outer_rows,
        store,
        "outer_test",
        device,
        WEIGHT_FIRST_RESIDUAL,
        outer_stage["graphs"],
    )
    weight_predictions = power_calibrate_predictions(
        weight_predictions,
        float(selection["selected_residual_alpha"]),
        WEIGHT_FIRST_RESIDUAL,
    )
    weight_evaluation = evaluate_prediction_frame(
        weight_predictions,
        weight_predictions["prediction_weight"].to_numpy(),
        WEIGHT_FIRST_RESIDUAL,
    )

    baseline_evaluation = evaluate_prediction_frame(
        baseline,
        baseline["prediction_weight"].to_numpy(),
        CURRENT_GRAPH,
    )
    calibrated_evaluation = evaluate_prediction_frame(
        calibrated,
        calibrated["prediction_weight"].to_numpy(),
        CALIBRATED_GRAPH,
    )
    for frame in (
        baseline,
        calibrated,
        weight_predictions,
        baseline_evaluation,
        calibrated_evaluation,
        weight_evaluation,
    ):
        frame["outer_fold"] = fold
        frame["seed"] = seed
    for model_part, result, epochs in (
        (
            "mlp",
            mlp,
            int(selection["selected_mlp_epochs"]),
        ),
        (
            "residual",
            residual,
            int(selection["selected_residual_epochs"]),
        ),
    ):
        history = result["history"].copy()
        history["outer_fold"] = fold
        history["seed"] = seed
        history["profile"] = profile.name
        history["model_part"] = model_part
        history["stage"] = "outer_refit"
        history_parts.append(history)
        runtime_rows.append(
            {
                "outer_fold": fold,
                "seed": seed,
                "method_name": WEIGHT_FIRST_RESIDUAL,
                "model_part": model_part,
                "training_seconds": result["training_seconds"],
                "epochs": epochs,
            }
        )
    predictions = pd.concat(
        [baseline, calibrated, weight_predictions],
        ignore_index=True,
    )
    evaluation = pd.concat(
        [
            baseline_evaluation,
            calibrated_evaluation,
            weight_evaluation,
        ],
        ignore_index=True,
    )
    predictions.to_csv(
        seed_dir / "outer_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    evaluation.to_csv(seed_dir / "outer_evaluation.csv", index=False)
    pd.concat(history_parts, ignore_index=True, sort=False).to_csv(
        seed_dir / "training_history.csv",
        index=False,
    )
    pd.DataFrame(runtime_rows).to_csv(seed_dir / "runtime.csv", index=False)
    (seed_dir / "configuration.json").write_text(
        json.dumps(
            {
                "outer_fold": fold,
                "seed": seed,
                "calibration_alpha": selection["calibration"]["alpha"],
                "residual_calibration_alpha": selection[
                    "selected_residual_alpha"
                ],
                "profile": profile.to_dict(),
                "listwise_training_config": asdict(config),
                "residue_config": asdict(residue_config),
                "residual_config": asdict(residual_config),
                "mlp_epochs": selection["selected_mlp_epochs"],
                "residual_epochs": selection["selected_residual_epochs"],
                "test_was_used": False,
            },
            indent=2,
        )
    )
    del residual, mlp
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def summarize_weight_first_cv(
    output_dir: Path,
    expected_seeds: tuple[int, ...],
) -> dict[str, pd.DataFrame]:
    seed_dirs = sorted(output_dir.glob("fold_*/seed_*"))
    complete = [path for path in seed_dirs if _seed_complete(path)]
    if not complete:
        raise RuntimeError("No completed weight-first folds")
    predictions = pd.concat(
        [
            pd.read_csv(path / "outer_predictions.csv.gz")
            for path in complete
        ],
        ignore_index=True,
    )
    evaluation = pd.concat(
        [pd.read_csv(path / "outer_evaluation.csv") for path in complete],
        ignore_index=True,
    )
    history = pd.concat(
        [pd.read_csv(path / "training_history.csv") for path in complete],
        ignore_index=True,
        sort=False,
    )
    runtime = pd.concat(
        [pd.read_csv(path / "runtime.csv") for path in complete],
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

    ensemble_prediction_parts = []
    ensemble_evaluation_parts = []
    diagnostic_parts = []
    available_seeds = tuple(sorted(map(int, predictions["seed"].unique())))
    for method_name in METHODS:
        method_predictions = predictions[
            predictions["method_name"].eq(method_name)
        ].copy()
        ensemble_name = f"{method_name}__seed_ensemble"
        ensemble_predictions, ensemble_evaluation = (
            ensemble_seed_predictions(method_predictions, ensemble_name)
        )
        ensemble_prediction_parts.append(ensemble_predictions)
        ensemble_evaluation_parts.append(ensemble_evaluation)
        diagnostic_parts.append(
            absolute_error_diagnostics(
                ensemble_predictions,
                ensemble_name,
            )
        )
    ensemble_predictions = pd.concat(
        ensemble_prediction_parts,
        ignore_index=True,
    )
    ensemble_evaluation = pd.concat(
        ensemble_evaluation_parts,
        ignore_index=True,
    )
    diagnostics = pd.concat(diagnostic_parts, ignore_index=True)
    ensemble_predictions.to_csv(
        output_dir / "ensemble_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    ensemble_evaluation.to_csv(
        output_dir / "ensemble_evaluation.csv",
        index=False,
    )
    diagnostics.to_csv(
        output_dir / "absolute_error_diagnostics.csv",
        index=False,
    )
    diagnostic_summary = (
        diagnostics.groupby("method_name", as_index=False)
        .agg(
            mae_low10=("mae_low10", "mean"),
            mae_mid80=("mae_mid80", "mean"),
            mae_high10=("mae_high10", "mean"),
            mae_zero=("mae_zero", "mean"),
            zero_brier=("zero_brier", "mean"),
            maximum_absolute_error=("maximum_absolute_error", "mean"),
        )
    )
    diagnostic_summary.to_csv(
        output_dir / "absolute_error_summary.csv",
        index=False,
    )
    summary = aggregate_evaluation(ensemble_evaluation)
    summary.to_csv(output_dir / "ensemble_summary.csv", index=False)

    comparisons = []
    for first, second in (
        (
            f"{CALIBRATED_GRAPH}__seed_ensemble",
            f"{CURRENT_GRAPH}__seed_ensemble",
        ),
        (
            f"{WEIGHT_FIRST_RESIDUAL}__seed_ensemble",
            f"{CURRENT_GRAPH}__seed_ensemble",
        ),
        (
            f"{WEIGHT_FIRST_RESIDUAL}__seed_ensemble",
            f"{CALIBRATED_GRAPH}__seed_ensemble",
        ),
    ):
        for metric in METRIC_NAMES:
            comparisons.append(
                paired_bootstrap(
                    ensemble_evaluation,
                    first,
                    second,
                    metric,
                    n_boot=8000,
                    seed=42,
                )
            )
    comparisons = pd.DataFrame(comparisons)
    comparisons.to_csv(
        output_dir / "paired_comparisons.csv",
        index=False,
    )
    seed_summary = (
        evaluation.groupby(["method_name", "seed"], as_index=False)
        [METRIC_NAMES]
        .mean()
    )
    seed_summary.to_csv(output_dir / "per_seed_summary.csv", index=False)
    metadata = {
        "available_outer_folds": sorted(
            map(int, predictions["outer_fold"].unique())
        ),
        "available_seeds": list(available_seeds),
        "expected_seeds": list(map(int, expected_seeds)),
        "complete_five_seed_ensemble": (
            available_seeds == tuple(sorted(expected_seeds))
        ),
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
        "comparisons": comparisons,
        "diagnostics": diagnostics,
        "runtime": runtime,
    }


def run_weight_first_cv(
    rows_path: str | Path,
    embedding_dir: str | Path,
    residue_store_dir: str | Path,
    pandit_path: str | Path,
    baseline_dir: str | Path,
    output_dir: str | Path,
    device_name: str = "mps",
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
    rows["split"] = "train"
    baseline_dir = Path(baseline_dir)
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
    previous_assignments = pd.read_csv(
        baseline_dir / "nested_cv_family_folds.csv"
    )
    columns = ["FAM", "outer_fold", "role"]
    pd.testing.assert_frame_equal(
        assignments[columns].sort_values(columns).reset_index(drop=True),
        previous_assignments[columns]
        .sort_values(columns)
        .reset_index(drop=True),
        check_dtype=False,
    )
    assignments.to_csv(
        output_dir / "nested_cv_family_folds.csv",
        index=False,
    )
    baseline_predictions = _load_baseline_predictions(baseline_dir)
    selected_folds = tuple(sorted(set(map(int, folds))))
    selected_seeds = tuple(sorted(set(map(int, seeds))))
    if not set(selected_folds).issubset(set(range(5))):
        raise ValueError("folds must lie between 0 and 4")
    if not selected_seeds:
        raise ValueError("At least one seed is required")

    print("Loading SaAMPLIFY and residue features")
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
        print(f"\n========== Weight-first outer fold {fold + 1}/5 ==========")
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if reuse and all(
            _seed_complete(fold_dir / f"seed_{seed}")
            for seed in selected_seeds
        ):
            print(f"Fold {fold}: all requested seeds reused")
            continue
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
        selection_path = fold_dir / "selection.json"
        if reuse and selection_path.exists():
            selection = json.loads(selection_path.read_text())
            print(
                f"Fold {fold}: reused profile "
                f"{selection['selected_profile']['name']}"
            )
        else:
            selection = _fit_inner_selection(
                fold,
                inner_rows,
                inner_stage,
                target_ranks,
                store,
                device,
                baseline_dir,
                fold_dir,
                max_epochs,
                patience,
            )
        for seed in selected_seeds:
            seed_dir = fold_dir / f"seed_{seed}"
            if reuse and _seed_complete(seed_dir):
                print(f"Fold {fold}, seed {seed}: reused")
                continue
            _run_outer_seed(
                fold,
                seed,
                outer_rows,
                outer_stage,
                target_ranks,
                store,
                device,
                baseline_predictions,
                selection,
                seed_dir,
                max_epochs,
                patience,
            )

    result = summarize_weight_first_cv(output_dir, selected_seeds)
    protocol = {
        "development_population": (
            "original train-180 plus validation-60; current test-60 excluded"
        ),
        "n_development_families": 240,
        "outer_folds": 5,
        "seeds": list(map(int, selected_seeds)),
        "methods": list(METHODS),
        "primary_metric": "macro family MAE",
        "secondary_constraints": [
            "macro family RMSE",
            "relative Neff error",
            "Jensen-Shannon divergence",
        ],
        "calibration": (
            "one monotone power alpha fitted by macro MAE on each fold's "
            "inner-validation using seed 42, then frozen for all five seeds"
        ),
        "profile_selection": (
            "three predefined weight-first losses evaluated with seed 42; "
            "each residue model receives a nested monotone power calibration; "
            "lowest inner macro MAE among RMSE/Neff/JS-feasible profiles"
        ),
        "loss_profiles": [
            profile.to_dict() for profile in WEIGHT_FIRST_PROFILES
        ],
        "seed_ensemble": "equal arithmetic mean of normalized weights",
        "target_definition": (
            "saved GSC94 weights, non-negative and normalized to family size"
        ),
        "residue_representation": (
            "last SaAMPLIFY layer, fixed Gaussian projection 640->128, "
            "static summaries and four learned attention queries"
        ),
        "baseline_source": str(baseline_dir),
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
    parser.add_argument("--baseline-dir", type=Path, required=True)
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
    result = run_weight_first_cv(
        rows_path=args.rows,
        embedding_dir=args.embedding_dir,
        residue_store_dir=args.residue_store_dir,
        pandit_path=args.pandit,
        baseline_dir=args.baseline_dir,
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
