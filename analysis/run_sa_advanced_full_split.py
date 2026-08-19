from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import (
    DeepSetsConfig,
    TrainingConfig,
    predict_families,
)
from analysis.distillation import (
    StudentPCAControl,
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
    prepare_fold_geometry,
)
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    json_default,
    paired_bootstrap,
    parse_pandit_families,
)
from analysis.run_sa_advanced_models import (
    COMPACT_FEATURES,
    LIBRARY_KINDS,
    _copy_method,
    _stage_features,
    _standardize,
)
from analysis.sa_advanced_models import (
    GRAPH_SPECS,
    LIBRARY_MODEL_SPECS,
    RANKING_OBJECTIVES,
    build_family_graphs,
    fit_library_model,
    predict_graph_model,
    predict_library_model,
    refit_graph_model,
    refit_ranking_model,
    train_graph_model,
    train_ranking_model,
)
from analysis.sa_feature_search import select_inner_candidate


EXPECTED_FAMILIES = {
    "train": 180,
    "validation": 60,
    "test": 60,
}
STANDARD_MLP_METHOD = "sa_full__standard_mlp"
LIBRARY_SELECTED_METHOD = "sa_full__library_inner_selected"
RANKING_SELECTED_METHOD = "sa_full__ranking_inner_selected"
GRAPH_SELECTED_METHOD = "sa_full__graph_inner_selected"
ESMC_BASELINE_METHOD = "ridge_a10_pca_density"


def _validate_full_rows(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.reset_index(drop=True).copy()
    observed = rows.groupby("split")["FAM"].nunique().to_dict()
    if observed != EXPECTED_FAMILIES:
        raise AssertionError(
            f"Expected family split {EXPECTED_FAMILIES}, observed {observed}"
        )
    family_splits = rows.groupby("FAM")["split"].nunique()
    if not family_splits.eq(1).all():
        raise AssertionError("Families cannot cross splits")
    if rows.duplicated(["FAM", "sequence"]).any():
        raise AssertionError("Sequences must be unique within family")
    return rows


def _final_rows(rows: pd.DataFrame) -> pd.DataFrame:
    result = rows.copy()
    result["split"] = np.where(
        result["split"].eq("test"),
        "test",
        "train",
    )
    return result


def _fit_stage_transforms(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    centered: np.ndarray,
    fixed_geometry: np.ndarray,
    fit_mask: np.ndarray,
    probe_rows: pd.DataFrame,
    pandit_path: Path,
    families: dict[str, dict],
    output_dir: Path,
    seed: int,
) -> tuple[
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    StudentPCAControl,
    np.ndarray,
]:
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_config = FeatureStudyConfig(seed=seed)
    probe = fit_evolutionary_distance_probe(
        probe_rows,
        embeddings,
        pandit_path,
        output_dir / "distance_probe",
        feature_config,
        families=families,
    )
    geometry, runtime = prepare_fold_geometry(
        rows,
        embeddings,
        fixed_geometry,
        probe["top_indices"],
        probe["raw_coefficient"],
        output_dir / "native_geometry.npz",
        NestedCVConfig(
            seed=seed,
            expected_families=300,
            cache_version=2,
        ),
    )
    runtime.to_csv(output_dir / "native_geometry_runtime.csv", index=False)
    projector = fit_student_pca_control(
        centered,
        fit_mask,
        256,
        seed,
    )
    projector.save(output_dir / "centered_pca256.npz")
    compact, augmented, latent, _ = _stage_features(
        rows,
        embeddings,
        centered,
        projector,
        geometry,
        probe["top_indices"],
    )
    return compact, augmented, latent, projector, geometry


def _selection_record(frame: pd.DataFrame) -> pd.Series:
    candidate = frame.copy()
    candidate["outer_fold"] = 0
    return select_inner_candidate(candidate)


def _save_neural_checkpoint(
    path: Path,
    result: dict,
    metadata: dict,
) -> None:
    torch.save(
        {
            "state_dict": result["model"].cpu().state_dict(),
            **metadata,
        },
        path,
    )


def run_full_split_study(
    rows: pd.DataFrame,
    embedding_dir: str | Path,
    pandit_path: str | Path,
    original_result_dir: str | Path,
    output_dir: str | Path,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
) -> dict:
    rows = _validate_full_rows(rows)
    embedding_dir = Path(embedding_dir)
    pandit_path = Path(pandit_path)
    original_result_dir = Path(original_result_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_config = training_config or TrainingConfig(
        max_epochs=100,
        patience=15,
    )
    device = torch.device(device_name)
    rows[["FAM", "split"]].drop_duplicates().to_csv(
        output_dir / "family_split.csv",
        index=False,
    )
    test_mask = rows["split"].eq("test").to_numpy()
    sealed_test_targets = rows.loc[
        test_mask,
        ["FAM", "sequence", "phylo_weight"],
    ].copy()
    rows.loc[test_mask, "phylo_weight"] = np.nan

    print("Loading aligned SaAMPLIFY layer-24 embeddings for 300 families")
    embeddings = load_ordered_embeddings(rows, embedding_dir)
    centered = center_embeddings_within_families(rows, embeddings)
    fixed_geometry, fixed_runtime = latent_geometry_features(rows, embeddings)
    np.savez_compressed(
        output_dir / "fixed_cosine_euclidean_geometry.npz",
        geometry=fixed_geometry,
    )
    fixed_runtime.to_csv(
        output_dir / "fixed_geometry_runtime.csv",
        index=False,
    )
    families = parse_pandit_families(pandit_path, rows["FAM"].unique())

    train_mask = rows["split"].eq("train").to_numpy()
    print("Preparing train-only transforms for validation selection")
    (
        validation_compact,
        validation_augmented,
        validation_latent,
        _,
        _,
    ) = _fit_stage_transforms(
        rows,
        embeddings,
        centered,
        fixed_geometry,
        train_mask,
        rows,
        pandit_path,
        families,
        output_dir / "validation_stage",
        training_config.seed,
    )

    print("Selecting library models on the 60 validation families")
    library_records = []
    for feature_name in COMPACT_FEATURES:
        features = validation_compact[feature_name]
        for spec in LIBRARY_MODEL_SPECS:
            result = fit_library_model(
                rows,
                features,
                train_mask,
                spec,
                training_config.seed,
            )
            method = f"sa_full_library_candidate__{spec.name}__{feature_name}"
            _, evaluation = predict_library_model(
                result["model"],
                rows,
                features,
                "validation",
                spec,
                method,
            )
            library_records.append(
                {
                    "method_name": method,
                    "model_name": spec.name,
                    "model_kind": spec.kind,
                    "target_transform": spec.target_transform,
                    "feature_name": feature_name,
                    "feature_dim": features.shape[1],
                    "validation_spearman": float(
                        evaluation["spearman"].mean()
                    ),
                    "fit_seconds": result["fit_seconds"],
                }
            )
            del result
            gc.collect()
    library_search = pd.DataFrame(library_records)
    library_search["inner_validation_spearman"] = library_search[
        "validation_spearman"
    ]
    selected_library_rows = []
    for model_kind in LIBRARY_KINDS:
        selected_library_rows.append(
            _selection_record(
                library_search[
                    library_search["model_kind"].eq(model_kind)
                ]
            ).to_dict()
        )
    selected_library = pd.DataFrame(selected_library_rows)
    selected_overall_library = _selection_record(selected_library)
    selected_library["selected_overall"] = selected_library[
        "method_name"
    ].eq(selected_overall_library["method_name"])

    print("Selecting ranking objectives on the 60 validation families")
    validation_standardized, _, _ = _standardize(
        validation_augmented,
        train_mask,
    )
    ranking_records = []
    validation_histories = []
    for architecture_kind, contextual in (
        ("independent_mlp", False),
        ("contextual_deepsets", True),
    ):
        model_config = DeepSetsConfig(
            input_dim=validation_augmented.shape[1],
            contextual=contextual,
        )
        for objective in RANKING_OBJECTIVES:
            method = (
                f"sa_full_ranking_candidate__{architecture_kind}"
                f"__{objective.name}"
            )
            result = train_ranking_model(
                rows,
                validation_standardized,
                model_config,
                training_config,
                objective,
                device,
                method,
            )
            ranking_records.append(
                {
                    "method_name": method,
                    "architecture_kind": architecture_kind,
                    "objective_name": objective.name,
                    "selected_epochs": int(result["best_epoch"]),
                    "training_seconds": float(result["training_seconds"]),
                    "validation_spearman": float(
                        result["best_validation_spearman"]
                    ),
                    "inner_validation_spearman": float(
                        result["best_validation_spearman"]
                    ),
                }
            )
            history = result["history"].copy()
            history["method_name"] = method
            history["stage"] = "validation_selection"
            validation_histories.append(history)
            del result
            gc.collect()
    ranking_search = pd.DataFrame(ranking_records)
    selected_ranking_rows = []
    for architecture_kind in ("independent_mlp", "contextual_deepsets"):
        selected_ranking_rows.append(
            _selection_record(
                ranking_search[
                    ranking_search["architecture_kind"].eq(
                        architecture_kind
                    )
                ]
            ).to_dict()
        )
    selected_ranking = pd.DataFrame(selected_ranking_rows)
    selected_overall_ranking = _selection_record(selected_ranking)
    selected_ranking["selected_overall"] = selected_ranking[
        "method_name"
    ].eq(selected_overall_ranking["method_name"])
    standard_mlp_selection = ranking_search[
        ranking_search["architecture_kind"].eq("independent_mlp")
        & ranking_search["objective_name"].eq("standard_multitask")
    ].iloc[0]

    print("Selecting graph configuration on the 60 validation families")
    validation_graphs = build_family_graphs(rows, validation_latent)
    graph_records = []
    graph_objective = RANKING_OBJECTIVES[0]
    for spec in GRAPH_SPECS:
        method = f"sa_full_graph_candidate__{spec.name}"
        result = train_graph_model(
            rows,
            validation_standardized,
            validation_graphs[spec.k],
            spec,
            training_config,
            graph_objective,
            device,
            method,
        )
        graph_records.append(
            {
                "method_name": method,
                "graph_name": spec.name,
                "k": spec.k,
                "message_layers": spec.message_layers,
                "selected_epochs": int(result["best_epoch"]),
                "training_seconds": float(result["training_seconds"]),
                "validation_spearman": float(
                    result["best_validation_spearman"]
                ),
                "inner_validation_spearman": float(
                    result["best_validation_spearman"]
                ),
            }
        )
        history = result["history"].copy()
        history["method_name"] = method
        history["stage"] = "validation_selection"
        validation_histories.append(history)
        del result
        gc.collect()
    graph_search = pd.DataFrame(graph_records)
    selected_graph = _selection_record(graph_search)

    frozen_selection = {
        "selection_split": "validation only",
        "test_targets_present_during_selection": False,
        "test_metrics_read_before_selection": False,
        "library_by_kind": selected_library.to_dict("records"),
        "library_overall": selected_overall_library.to_dict(),
        "ranking_by_architecture": selected_ranking.to_dict("records"),
        "ranking_overall": selected_overall_ranking.to_dict(),
        "standard_mlp": standard_mlp_selection.to_dict(),
        "graph": selected_graph.to_dict(),
    }
    (output_dir / "selection_frozen_before_test.json").write_text(
        json.dumps(
            frozen_selection,
            indent=2,
            default=json_default,
        )
    )
    library_search.to_csv(
        output_dir / "validation_library_search.csv",
        index=False,
    )
    selected_library.to_csv(
        output_dir / "validation_library_selected.csv",
        index=False,
    )
    ranking_search.to_csv(
        output_dir / "validation_ranking_search.csv",
        index=False,
    )
    selected_ranking.to_csv(
        output_dir / "validation_ranking_selected.csv",
        index=False,
    )
    graph_search.to_csv(
        output_dir / "validation_graph_search.csv",
        index=False,
    )
    pd.DataFrame([selected_graph.to_dict()]).to_csv(
        output_dir / "validation_graph_selected.csv",
        index=False,
    )
    del (
        validation_compact,
        validation_augmented,
        validation_standardized,
        validation_latent,
        validation_graphs,
    )
    gc.collect()

    print("Refitting frozen configurations on train+validation")
    restored_rows = rows.merge(
        sealed_test_targets,
        on=["FAM", "sequence"],
        how="left",
        suffixes=("", "_sealed"),
        validate="one_to_one",
    )
    restored_rows.loc[test_mask, "phylo_weight"] = restored_rows.loc[
        test_mask,
        "phylo_weight_sealed",
    ]
    restored_rows = restored_rows.drop(columns="phylo_weight_sealed")
    if restored_rows.loc[test_mask, "phylo_weight"].isna().any():
        raise AssertionError("Every test target must be restored after selection")
    final_rows = _final_rows(restored_rows)
    final_train_mask = final_rows["split"].eq("train").to_numpy()
    final_probe_rows = final_rows.copy()
    (
        final_compact,
        final_augmented,
        final_latent,
        _,
        _,
    ) = _fit_stage_transforms(
        final_rows,
        embeddings,
        centered,
        fixed_geometry,
        final_train_mask,
        final_probe_rows,
        pandit_path,
        families,
        output_dir / "final_stage",
        training_config.seed + 1000,
    )
    prediction_parts = []
    evaluation_parts = []
    final_histories = []
    final_fit_records = []

    library_methods = {}
    for selection in selected_library.itertuples(index=False):
        spec = next(
            value
            for value in LIBRARY_MODEL_SPECS
            if value.name == selection.model_name
        )
        features = final_compact[selection.feature_name]
        result = fit_library_model(
            final_rows,
            features,
            final_train_mask,
            spec,
            training_config.seed + 1000,
        )
        method = f"sa_full__library_{selection.model_kind}"
        predictions, evaluation = predict_library_model(
            result["model"],
            final_rows,
            features,
            "test",
            spec,
            method,
        )
        evaluation["selected_feature"] = selection.feature_name
        evaluation["selected_model"] = selection.model_name
        prediction_parts.append(predictions)
        evaluation_parts.append(evaluation)
        final_fit_records.append(
            {
                "method_name": method,
                "fit_seconds": float(result["fit_seconds"]),
                "selected_epochs": np.nan,
            }
        )
        library_methods[selection.model_kind] = method
        joblib.dump(
            {
                "model": result["model"],
                "spec": asdict(spec),
                "feature_name": selection.feature_name,
            },
            output_dir / f"{method}.joblib",
            compress=3,
        )
        del result
    library_source = library_methods[
        selected_overall_library["model_kind"]
    ]

    final_standardized, feature_mean, feature_scale = _standardize(
        final_augmented,
        final_train_mask,
    )
    ranking_methods = {}
    for selection in selected_ranking.itertuples(index=False):
        objective = next(
            value
            for value in RANKING_OBJECTIVES
            if value.name == selection.objective_name
        )
        contextual = selection.architecture_kind == "contextual_deepsets"
        model_config = DeepSetsConfig(
            input_dim=final_augmented.shape[1],
            contextual=contextual,
        )
        result = refit_ranking_model(
            final_rows,
            final_standardized,
            model_config,
            replace(training_config, seed=training_config.seed + 1000),
            objective,
            int(selection.selected_epochs),
            device,
        )
        method = f"sa_full__ranking_{selection.architecture_kind}"
        predictions, evaluation = predict_families(
            result["model"],
            final_standardized,
            final_rows,
            "test",
            device,
            method,
        )
        evaluation["selected_objective"] = selection.objective_name
        evaluation["selected_epochs"] = int(selection.selected_epochs)
        prediction_parts.append(predictions)
        evaluation_parts.append(evaluation)
        ranking_methods[selection.architecture_kind] = method
        history = result["history"].copy()
        history["method_name"] = method
        history["stage"] = "final_refit"
        final_histories.append(history)
        final_fit_records.append(
            {
                "method_name": method,
                "fit_seconds": float(result["training_seconds"]),
                "selected_epochs": int(selection.selected_epochs),
            }
        )
        _save_neural_checkpoint(
            output_dir / f"{method}.pt",
            result,
            {
                "model_config": asdict(model_config),
                "training_config": asdict(training_config),
                "ranking_objective": asdict(objective),
                "feature_mean": feature_mean,
                "feature_scale": feature_scale,
                "selected_epochs": int(selection.selected_epochs),
                "fit_families": 240,
                "test_families": 60,
            },
        )
        del result
        gc.collect()
    ranking_source = ranking_methods[
        selected_overall_ranking["architecture_kind"]
    ]

    standard_objective = next(
        value
        for value in RANKING_OBJECTIVES
        if value.name == "standard_multitask"
    )
    standard_config = DeepSetsConfig(
        input_dim=final_augmented.shape[1],
        contextual=False,
    )
    standard_result = refit_ranking_model(
        final_rows,
        final_standardized,
        standard_config,
        replace(training_config, seed=training_config.seed + 2000),
        standard_objective,
        int(standard_mlp_selection["selected_epochs"]),
        device,
    )
    standard_predictions, standard_evaluation = predict_families(
        standard_result["model"],
        final_standardized,
        final_rows,
        "test",
        device,
        STANDARD_MLP_METHOD,
    )
    standard_evaluation["selected_objective"] = "standard_multitask"
    standard_evaluation["selected_epochs"] = int(
        standard_mlp_selection["selected_epochs"]
    )
    prediction_parts.append(standard_predictions)
    evaluation_parts.append(standard_evaluation)
    history = standard_result["history"].copy()
    history["method_name"] = STANDARD_MLP_METHOD
    history["stage"] = "final_refit"
    final_histories.append(history)
    final_fit_records.append(
        {
            "method_name": STANDARD_MLP_METHOD,
            "fit_seconds": float(standard_result["training_seconds"]),
            "selected_epochs": int(
                standard_mlp_selection["selected_epochs"]
            ),
        }
    )
    _save_neural_checkpoint(
        output_dir / f"{STANDARD_MLP_METHOD}.pt",
        standard_result,
        {
            "model_config": asdict(standard_config),
            "training_config": asdict(training_config),
            "ranking_objective": asdict(standard_objective),
            "feature_mean": feature_mean,
            "feature_scale": feature_scale,
            "selected_epochs": int(
                standard_mlp_selection["selected_epochs"]
            ),
            "fit_families": 240,
            "test_families": 60,
        },
    )

    graph_spec = next(
        value
        for value in GRAPH_SPECS
        if value.name == selected_graph["graph_name"]
    )
    final_graphs = build_family_graphs(
        final_rows,
        final_latent,
        k_values=(graph_spec.k,),
    )[graph_spec.k]
    graph_result = refit_graph_model(
        final_rows,
        final_standardized,
        final_graphs,
        graph_spec,
        replace(training_config, seed=training_config.seed + 1000),
        graph_objective,
        int(selected_graph["selected_epochs"]),
        device,
    )
    graph_predictions, graph_evaluation = predict_graph_model(
        graph_result["model"],
        final_standardized,
        final_rows,
        final_graphs,
        "test",
        device,
        GRAPH_SELECTED_METHOD,
    )
    graph_evaluation["selected_graph"] = graph_spec.name
    graph_evaluation["selected_epochs"] = int(
        selected_graph["selected_epochs"]
    )
    prediction_parts.append(graph_predictions)
    evaluation_parts.append(graph_evaluation)
    history = graph_result["history"].copy()
    history["method_name"] = GRAPH_SELECTED_METHOD
    history["stage"] = "final_refit"
    final_histories.append(history)
    final_fit_records.append(
        {
            "method_name": GRAPH_SELECTED_METHOD,
            "fit_seconds": float(graph_result["training_seconds"]),
            "selected_epochs": int(selected_graph["selected_epochs"]),
        }
    )
    _save_neural_checkpoint(
        output_dir / f"{GRAPH_SELECTED_METHOD}.pt",
        graph_result,
        {
            "graph_spec": asdict(graph_spec),
            "training_config": asdict(training_config),
            "ranking_objective": asdict(graph_objective),
            "feature_mean": feature_mean,
            "feature_scale": feature_scale,
            "selected_epochs": int(selected_graph["selected_epochs"]),
            "fit_families": 240,
            "test_families": 60,
        },
    )

    candidate_predictions = pd.concat(
        prediction_parts,
        ignore_index=True,
        sort=False,
    )
    candidate_evaluation = pd.concat(
        evaluation_parts,
        ignore_index=True,
        sort=False,
    )
    selected_predictions = [
        _copy_method(
            candidate_predictions,
            library_source,
            LIBRARY_SELECTED_METHOD,
        ),
        _copy_method(
            candidate_predictions,
            ranking_source,
            RANKING_SELECTED_METHOD,
        ),
    ]
    selected_evaluations = [
        _copy_method(
            candidate_evaluation,
            library_source,
            LIBRARY_SELECTED_METHOD,
        ),
        _copy_method(
            candidate_evaluation,
            ranking_source,
            RANKING_SELECTED_METHOD,
        ),
    ]
    predictions = pd.concat(
        [candidate_predictions, *selected_predictions],
        ignore_index=True,
        sort=False,
    )
    new_evaluation = pd.concat(
        [candidate_evaluation, *selected_evaluations],
        ignore_index=True,
        sort=False,
    )
    if new_evaluation.groupby(["method_name", "FAM"]).size().ne(1).any():
        raise AssertionError("Every new method/test family must be unique")
    if not new_evaluation.groupby("method_name")["FAM"].nunique().eq(60).all():
        raise AssertionError("Every new method must cover 60 test families")

    baseline_evaluation = pd.read_csv(
        original_result_dir / "test_per_family_eval.csv"
    )
    evaluation = pd.concat(
        [new_evaluation, baseline_evaluation],
        ignore_index=True,
        sort=False,
    )
    summary = aggregate_evaluation(evaluation)
    comparison_pairs = [
        (STANDARD_MLP_METHOD, ESMC_BASELINE_METHOD),
        (RANKING_SELECTED_METHOD, STANDARD_MLP_METHOD),
        (GRAPH_SELECTED_METHOD, STANDARD_MLP_METHOD),
        (LIBRARY_SELECTED_METHOD, STANDARD_MLP_METHOD),
    ]
    comparisons = pd.DataFrame(
        [
            paired_bootstrap(
                evaluation,
                first,
                second,
                metric=metric,
            )
            for first, second in comparison_pairs
            for metric in METRIC_NAMES
        ]
    )
    history = pd.concat(
        [*validation_histories, *final_histories],
        ignore_index=True,
        sort=False,
    )
    predictions.to_csv(
        output_dir / "test_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    new_evaluation.to_csv(
        output_dir / "test_new_methods_per_family.csv",
        index=False,
    )
    evaluation.to_csv(
        output_dir / "test_all_methods_per_family.csv",
        index=False,
    )
    summary.to_csv(output_dir / "test_quality_summary.csv", index=False)
    comparisons.to_csv(
        output_dir / "test_paired_comparisons.csv",
        index=False,
    )
    inference_runtime = (
        new_evaluation.groupby("method_name")["forward_seconds_single"]
        .agg(["mean", "median", "sum"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_seconds_per_family",
                "median": "median_seconds_per_family",
                "sum": "seconds_for_60_families",
            }
        )
    )
    inference_runtime.to_csv(
        output_dir / "test_inference_runtime.csv",
        index=False,
    )
    pd.DataFrame(final_fit_records).to_csv(
        output_dir / "final_fit_runtime.csv",
        index=False,
    )
    history.to_csv(output_dir / "training_history.csv", index=False)
    interpretation = {
        "split": EXPECTED_FAMILIES,
        "selection": "all choices and epoch counts use validation only",
        "refit": "train plus validation, 240 families",
        "final_evaluation": "test, 60 families, once after selection freeze",
        "test_targets_present_during_selection": False,
        "test_metrics_read_before_selection": False,
        "teacher_required": False,
        "selected_library": selected_overall_library.to_dict(),
        "selected_ranking": selected_overall_ranking.to_dict(),
        "selected_graph": selected_graph.to_dict(),
        "standard_mlp": standard_mlp_selection.to_dict(),
    }
    (output_dir / "interpretation.json").write_text(
        json.dumps(
            interpretation,
            indent=2,
            default=json_default,
        )
    )
    print(summary.to_string(index=False))
    return {
        "predictions": predictions,
        "new_evaluation": new_evaluation,
        "evaluation": evaluation,
        "summary": summary,
        "comparisons": comparisons,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--pandit", type=Path, required=True)
    parser.add_argument("--original-result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    args = parser.parse_args()
    rows = pd.read_csv(args.rows)
    run_full_split_study(
        rows,
        args.embedding_dir,
        args.pandit,
        args.original_result_dir,
        args.output,
        TrainingConfig(
            seed=42,
            max_epochs=args.max_epochs,
            patience=args.patience,
            learning_rate=8e-4,
            weight_decay=2e-4,
            family_batch_size=8,
            pairs_per_family=768,
        ),
        args.device,
    )


if __name__ == "__main__":
    main()
