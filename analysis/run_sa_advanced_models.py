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
    DeepSetsConfig,
    TrainingConfig,
    fit_feature_standardizer,
    predict_families,
)
from analysis.distillation import (
    StudentPCAControl,
    build_augmented_features,
    center_embeddings_within_families,
    latent_geometry_features,
)
from analysis.embedding_feature_study import (
    GEOMETRY_BASE_NAMES,
    load_ordered_embeddings,
)
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    json_default,
    paired_bootstrap,
)
from analysis.sa_advanced_models import (
    GRAPH_SPECS,
    LIBRARY_MODEL_SPECS,
    RANKING_OBJECTIVES,
    GraphSpec,
    RankingObjective,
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


LIBRARY_SELECTED_METHOD = "sa_library__inner_selected"
RANKING_SELECTED_METHOD = "sa_ranking__inner_selected"
GRAPH_SELECTED_METHOD = "sa_graph__inner_selected"
LIBRARY_KINDS = (
    "hist_gradient_boosting",
    "gradient_boosting",
    "extra_trees",
)
COMPACT_FEATURES = (
    "native_geometry",
    "saliency_geometry",
    "pca32_geometry",
    "pca64_geometry",
    "pca128_geometry",
    "pca256_geometry",
)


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
    return result


def _load_geometry(
    path: Path,
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    state = np.load(path)
    geometry = state["geometry"].astype(np.float32)
    top_indices = state["top_indices"].astype(np.int64)
    if geometry.shape != (n_rows, 3 * len(GEOMETRY_BASE_NAMES)):
        raise ValueError(f"Unexpected geometry shape: {path}")
    return geometry, top_indices


def _compact_feature_sets(
    embeddings: np.ndarray,
    centered: np.ndarray,
    native_geometry: np.ndarray,
    top_indices: np.ndarray,
    latent: np.ndarray,
    latent_geometries: dict[int, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        "native_geometry": native_geometry,
        "saliency_geometry": np.hstack(
            [
                embeddings[:, top_indices],
                centered[:, top_indices],
                native_geometry,
            ]
        ).astype(np.float32),
        **{
            f"pca{components}_geometry": np.hstack(
                [
                    latent[:, :components],
                    latent_geometries[components],
                ]
            ).astype(np.float32)
            for components in (32, 64, 128, 256)
        },
    }


def _stage_features(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    centered: np.ndarray,
    projector: StudentPCAControl,
    native_geometry: np.ndarray,
    top_indices: np.ndarray,
) -> tuple[
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    dict[int, np.ndarray],
]:
    latent = projector.transform(centered)
    latent_geometries = {}
    for components in (32, 64, 128, 256):
        geometry, _ = latent_geometry_features(
            rows,
            latent[:, :components],
        )
        latent_geometries[components] = geometry
    compact = _compact_feature_sets(
        embeddings,
        centered,
        native_geometry,
        top_indices,
        latent,
        latent_geometries,
    )
    augmented = build_augmented_features(
        embeddings,
        native_geometry,
        latent[:, :128],
        latent_geometries[128],
    )
    return compact, augmented, latent[:, :128], latent_geometries


def _standardize(
    features: np.ndarray,
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, scale = fit_feature_standardizer(features, fit_mask)
    return (
        ((features - mean) / scale).astype(np.float32),
        mean,
        scale,
    )


def _copy_method(
    frame: pd.DataFrame,
    source_method: str,
    selected_method: str,
) -> pd.DataFrame:
    result = frame[frame["method_name"].eq(source_method)].copy()
    if result.empty:
        raise KeyError(source_method)
    result["source_method_name"] = result["method_name"]
    result["method_name"] = selected_method
    return result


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


def _fold_complete(fold_dir: Path) -> bool:
    return all(
        (fold_dir / name).exists()
        for name in (
            "outer_predictions.csv.gz",
            "outer_evaluation.csv",
            "library_search.csv",
            "library_selected.csv",
            "ranking_search.csv",
            "ranking_selected.csv",
            "graph_search.csv",
            "graph_selected.csv",
            "training_history.csv",
        )
    )


def _load_completed_fold(fold_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "predictions": pd.read_csv(fold_dir / "outer_predictions.csv.gz"),
        "evaluation": pd.read_csv(fold_dir / "outer_evaluation.csv"),
        "library_search": pd.read_csv(fold_dir / "library_search.csv"),
        "library_selected": pd.read_csv(
            fold_dir / "library_selected.csv"
        ),
        "ranking_search": pd.read_csv(fold_dir / "ranking_search.csv"),
        "ranking_selected": pd.read_csv(
            fold_dir / "ranking_selected.csv"
        ),
        "graph_search": pd.read_csv(fold_dir / "graph_search.csv"),
        "graph_selected": pd.read_csv(fold_dir / "graph_selected.csv"),
        "history": pd.read_csv(fold_dir / "training_history.csv"),
    }


def run_advanced_models(
    rows: pd.DataFrame,
    embedding_dir: str | Path,
    sa_nested_root: str | Path,
    feature_search_root: str | Path,
    output_dir: str | Path,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
    folds_to_run: tuple[int, ...] | None = None,
    reuse: bool = False,
) -> dict:
    training_config = training_config or TrainingConfig()
    sa_nested_root = Path(sa_nested_root)
    feature_search_root = Path(feature_search_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = rows.reset_index(drop=True).copy()
    if set(rows["split"]) != {"train"} or rows["FAM"].nunique() != 80:
        raise AssertionError("Advanced search requires the fixed 80 families")
    assignments = pd.read_csv(
        feature_search_root / "nested_cv_family_folds.csv"
    )
    if set(assignments["FAM"]) != set(rows["FAM"]):
        raise AssertionError("Rows and fold assignments differ")
    assignments.to_csv(
        output_dir / "nested_cv_family_folds.csv",
        index=False,
    )
    selected_folds = (
        tuple(
            int(value)
            for value in sorted(
                assignments["outer_fold"].unique().astype(int)
            )
        )
        if folds_to_run is None
        else tuple(int(value) for value in folds_to_run)
    )

    print("Loading aligned SaAMPLIFY embeddings")
    embeddings = load_ordered_embeddings(rows, embedding_dir)
    centered = center_embeddings_within_families(rows, embeddings)
    device = torch.device(device_name)
    all_parts: dict[str, list[pd.DataFrame]] = {
        name: []
        for name in (
            "predictions",
            "evaluation",
            "library_search",
            "library_selected",
            "ranking_search",
            "ranking_selected",
            "graph_search",
            "graph_selected",
            "history",
        )
    }

    for fold in selected_folds:
        print(f"\n========== Advanced models outer fold {fold + 1}/5 ==========")
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if reuse and _fold_complete(fold_dir):
            completed = _load_completed_fold(fold_dir)
            for name, value in completed.items():
                all_parts[name].append(value)
            continue
        fold_training = replace(
            training_config,
            seed=training_config.seed + fold,
        )
        fold_histories = []

        inner_rows = _fold_rows(rows, assignments, fold, False)
        inner_train_mask = inner_rows["split"].eq("train").to_numpy()
        inner_validation_mask = inner_rows["split"].eq(
            "validation"
        ).to_numpy()
        inner_geometry, inner_top = _load_geometry(
            sa_nested_root / f"fold_{fold}" / "inner_geometry.npz",
            len(rows),
        )
        inner_projector = StudentPCAControl.load(
            feature_search_root
            / f"fold_{fold}"
            / "inner_centered_pca.npz"
        )
        (
            inner_compact,
            inner_augmented,
            inner_latent,
            _,
        ) = _stage_features(
            rows,
            embeddings,
            centered,
            inner_projector,
            inner_geometry,
            inner_top,
        )

        print("Searching library models on compact features")
        library_records = []
        for feature_name in COMPACT_FEATURES:
            features = inner_compact[feature_name]
            for spec in LIBRARY_MODEL_SPECS:
                result = fit_library_model(
                    inner_rows,
                    features,
                    inner_train_mask,
                    spec,
                    fold_training.seed,
                )
                method = f"sa_library_candidate__{spec.name}__{feature_name}"
                _, evaluation = predict_library_model(
                    result["model"],
                    inner_rows,
                    features,
                    "validation",
                    spec,
                    method,
                )
                library_records.append(
                    {
                        "outer_fold": fold,
                        "method_name": method,
                        "model_name": spec.name,
                        "model_kind": spec.kind,
                        "target_transform": spec.target_transform,
                        "feature_name": feature_name,
                        "feature_dim": features.shape[1],
                        "inner_validation_spearman": float(
                            evaluation["spearman"].mean()
                        ),
                        "fit_seconds": result["fit_seconds"],
                    }
                )
                del result
                gc.collect()
        library_search = pd.DataFrame(library_records)
        selected_library_rows = []
        for model_kind in LIBRARY_KINDS:
            best = select_inner_candidate(
                library_search[library_search["model_kind"].eq(model_kind)]
            )
            selected_library_rows.append(best.to_dict())
        selected_library = pd.DataFrame(selected_library_rows)
        selected_library["selected_for_kind"] = True
        selected_overall_library = select_inner_candidate(selected_library)
        selected_library["selected_overall"] = (
            selected_library["method_name"]
            == selected_overall_library["method_name"]
        )

        print("Searching ranking objectives for MLP and DeepSets")
        inner_standardized, _, _ = _standardize(
            inner_augmented,
            inner_train_mask,
        )
        ranking_records = []
        for architecture_kind, contextual in (
            ("independent_mlp", False),
            ("contextual_deepsets", True),
        ):
            model_config = DeepSetsConfig(
                input_dim=inner_augmented.shape[1],
                contextual=contextual,
            )
            for objective in RANKING_OBJECTIVES:
                method = (
                    f"sa_ranking_candidate__{architecture_kind}"
                    f"__{objective.name}"
                )
                result = train_ranking_model(
                    inner_rows,
                    inner_standardized,
                    model_config,
                    fold_training,
                    objective,
                    device,
                    method,
                )
                ranking_records.append(
                    {
                        "outer_fold": fold,
                        "method_name": method,
                        "architecture_kind": architecture_kind,
                        "objective_name": objective.name,
                        "selected_epochs": int(result["best_epoch"]),
                        "inner_validation_spearman": float(
                            result["best_validation_spearman"]
                        ),
                    }
                )
                history = result["history"].copy()
                history["outer_fold"] = fold
                history["method_name"] = method
                history["stage"] = "inner"
                fold_histories.append(history)
                del result
                gc.collect()
        ranking_search = pd.DataFrame(ranking_records)
        selected_ranking_rows = []
        for architecture_kind in ("independent_mlp", "contextual_deepsets"):
            best = select_inner_candidate(
                ranking_search[
                    ranking_search["architecture_kind"].eq(
                        architecture_kind
                    )
                ]
            )
            selected_ranking_rows.append(best.to_dict())
        selected_ranking = pd.DataFrame(selected_ranking_rows)
        selected_ranking["selected_for_architecture"] = True
        selected_overall_ranking = select_inner_candidate(selected_ranking)
        selected_ranking["selected_overall"] = (
            selected_ranking["method_name"]
            == selected_overall_ranking["method_name"]
        )

        print("Searching local kNN graph configurations")
        inner_graphs = build_family_graphs(rows, inner_latent)
        graph_records = []
        graph_objective = RANKING_OBJECTIVES[0]
        for spec in GRAPH_SPECS:
            method = f"sa_graph_candidate__{spec.name}"
            result = train_graph_model(
                inner_rows,
                inner_standardized,
                inner_graphs[spec.k],
                spec,
                fold_training,
                graph_objective,
                device,
                method,
            )
            graph_records.append(
                {
                    "outer_fold": fold,
                    "method_name": method,
                    "graph_name": spec.name,
                    "k": spec.k,
                    "message_layers": spec.message_layers,
                    "selected_epochs": int(result["best_epoch"]),
                    "inner_validation_spearman": float(
                        result["best_validation_spearman"]
                    ),
                }
            )
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["method_name"] = method
            history["stage"] = "inner"
            fold_histories.append(history)
            del result
            gc.collect()
        graph_search = pd.DataFrame(graph_records)
        selected_graph_row = select_inner_candidate(graph_search)
        selected_graph = pd.DataFrame([selected_graph_row.to_dict()])
        del (
            inner_compact,
            inner_augmented,
            inner_standardized,
            inner_geometry,
            inner_latent,
            inner_graphs,
        )
        gc.collect()

        print("Refitting selected configurations on outer-train families")
        outer_rows = _fold_rows(rows, assignments, fold, True)
        outer_train_mask = outer_rows["split"].eq("train").to_numpy()
        outer_geometry, outer_top = _load_geometry(
            sa_nested_root / f"fold_{fold}" / "outer_geometry.npz",
            len(rows),
        )
        outer_projector = StudentPCAControl.load(
            feature_search_root
            / f"fold_{fold}"
            / "outer_centered_pca.npz"
        )
        (
            outer_compact,
            outer_augmented,
            outer_latent,
            _,
        ) = _stage_features(
            rows,
            embeddings,
            centered,
            outer_projector,
            outer_geometry,
            outer_top,
        )
        fold_predictions = []
        fold_evaluations = []

        library_outer_methods = {}
        for selection in selected_library.itertuples(index=False):
            spec = next(
                value
                for value in LIBRARY_MODEL_SPECS
                if value.name == selection.model_name
            )
            features = outer_compact[selection.feature_name]
            result = fit_library_model(
                outer_rows,
                features,
                outer_train_mask,
                spec,
                fold_training.seed + 100,
            )
            method = f"sa_library__{selection.model_kind}"
            predictions, evaluation = predict_library_model(
                result["model"],
                outer_rows,
                features,
                "outer_test",
                spec,
                method,
            )
            predictions["outer_fold"] = fold
            evaluation["outer_fold"] = fold
            evaluation["selected_feature"] = selection.feature_name
            evaluation["selected_model"] = selection.model_name
            fold_predictions.append(predictions)
            fold_evaluations.append(evaluation)
            library_outer_methods[selection.model_kind] = method
            del result
        overall_library_source = library_outer_methods[
            selected_overall_library["model_kind"]
        ]

        outer_standardized, feature_mean, feature_scale = _standardize(
            outer_augmented,
            outer_train_mask,
        )
        ranking_outer_methods = {}
        for selection in selected_ranking.itertuples(index=False):
            objective = next(
                value
                for value in RANKING_OBJECTIVES
                if value.name == selection.objective_name
            )
            contextual = (
                selection.architecture_kind == "contextual_deepsets"
            )
            model_config = DeepSetsConfig(
                input_dim=outer_augmented.shape[1],
                contextual=contextual,
            )
            result = refit_ranking_model(
                outer_rows,
                outer_standardized,
                model_config,
                fold_training,
                objective,
                int(selection.selected_epochs),
                device,
            )
            method = f"sa_ranking__{selection.architecture_kind}"
            predictions, evaluation = predict_families(
                result["model"],
                outer_standardized,
                outer_rows,
                "outer_test",
                device,
                method,
            )
            predictions["outer_fold"] = fold
            evaluation["outer_fold"] = fold
            evaluation["selected_objective"] = selection.objective_name
            evaluation["selected_epochs"] = selection.selected_epochs
            fold_predictions.append(predictions)
            fold_evaluations.append(evaluation)
            ranking_outer_methods[selection.architecture_kind] = method
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["method_name"] = method
            history["stage"] = "outer_refit"
            fold_histories.append(history)
            if bool(selection.selected_overall):
                _save_neural_checkpoint(
                    fold_dir / f"{RANKING_SELECTED_METHOD}.pt",
                    result,
                    {
                        "method_name": RANKING_SELECTED_METHOD,
                        "model_config": asdict(model_config),
                        "training_config": asdict(fold_training),
                        "ranking_objective": asdict(objective),
                        "feature_mean": feature_mean,
                        "feature_scale": feature_scale,
                        "selected_epochs": int(
                            selection.selected_epochs
                        ),
                        "outer_fold": fold,
                    },
                )
            del result
            gc.collect()
        overall_ranking_source = ranking_outer_methods[
            selected_overall_ranking["architecture_kind"]
        ]

        graph_spec = next(
            value
            for value in GRAPH_SPECS
            if value.name == selected_graph_row["graph_name"]
        )
        outer_graphs = build_family_graphs(
            rows,
            outer_latent,
            k_values=(graph_spec.k,),
        )[graph_spec.k]
        graph_result = refit_graph_model(
            outer_rows,
            outer_standardized,
            outer_graphs,
            graph_spec,
            fold_training,
            graph_objective,
            int(selected_graph_row["selected_epochs"]),
            device,
        )
        graph_predictions, graph_evaluation = predict_graph_model(
            graph_result["model"],
            outer_standardized,
            outer_rows,
            outer_graphs,
            "outer_test",
            device,
            GRAPH_SELECTED_METHOD,
        )
        graph_predictions["outer_fold"] = fold
        graph_evaluation["outer_fold"] = fold
        graph_evaluation["selected_graph"] = graph_spec.name
        graph_evaluation["selected_epochs"] = selected_graph_row[
            "selected_epochs"
        ]
        fold_predictions.append(graph_predictions)
        fold_evaluations.append(graph_evaluation)
        history = graph_result["history"].copy()
        history["outer_fold"] = fold
        history["method_name"] = GRAPH_SELECTED_METHOD
        history["stage"] = "outer_refit"
        fold_histories.append(history)
        _save_neural_checkpoint(
            fold_dir / f"{GRAPH_SELECTED_METHOD}.pt",
            graph_result,
            {
                "method_name": GRAPH_SELECTED_METHOD,
                "graph_spec": asdict(graph_spec),
                "training_config": asdict(fold_training),
                "ranking_objective": asdict(graph_objective),
                "feature_mean": feature_mean,
                "feature_scale": feature_scale,
                "selected_epochs": int(
                    selected_graph_row["selected_epochs"]
                ),
                "outer_fold": fold,
            },
        )

        candidate_predictions = pd.concat(
            fold_predictions,
            ignore_index=True,
            sort=False,
        )
        candidate_evaluations = pd.concat(
            fold_evaluations,
            ignore_index=True,
            sort=False,
        )
        library_selected_predictions = _copy_method(
            candidate_predictions,
            overall_library_source,
            LIBRARY_SELECTED_METHOD,
        )
        library_selected_evaluations = _copy_method(
            candidate_evaluations,
            overall_library_source,
            LIBRARY_SELECTED_METHOD,
        )
        ranking_selected_predictions = _copy_method(
            candidate_predictions,
            overall_ranking_source,
            RANKING_SELECTED_METHOD,
        )
        ranking_selected_evaluations = _copy_method(
            candidate_evaluations,
            overall_ranking_source,
            RANKING_SELECTED_METHOD,
        )
        fold_predictions_frame = pd.concat(
            [
                candidate_predictions,
                library_selected_predictions,
                ranking_selected_predictions,
            ],
            ignore_index=True,
            sort=False,
        )
        fold_evaluation_frame = pd.concat(
            [
                candidate_evaluations,
                library_selected_evaluations,
                ranking_selected_evaluations,
            ],
            ignore_index=True,
            sort=False,
        )
        fold_history = pd.concat(
            fold_histories,
            ignore_index=True,
            sort=False,
        )
        selected_library.to_csv(
            fold_dir / "library_selected.csv",
            index=False,
        )
        selected_ranking.to_csv(
            fold_dir / "ranking_selected.csv",
            index=False,
        )
        selected_graph.to_csv(
            fold_dir / "graph_selected.csv",
            index=False,
        )
        library_search.to_csv(
            fold_dir / "library_search.csv",
            index=False,
        )
        ranking_search.to_csv(
            fold_dir / "ranking_search.csv",
            index=False,
        )
        graph_search.to_csv(
            fold_dir / "graph_search.csv",
            index=False,
        )
        fold_predictions_frame.to_csv(
            fold_dir / "outer_predictions.csv.gz",
            index=False,
            compression="gzip",
        )
        fold_evaluation_frame.to_csv(
            fold_dir / "outer_evaluation.csv",
            index=False,
        )
        fold_history.to_csv(
            fold_dir / "training_history.csv",
            index=False,
        )
        for name, value in (
            ("predictions", fold_predictions_frame),
            ("evaluation", fold_evaluation_frame),
            ("library_search", library_search),
            ("library_selected", selected_library),
            ("ranking_search", ranking_search),
            ("ranking_selected", selected_ranking),
            ("graph_search", graph_search),
            ("graph_selected", selected_graph),
            ("history", fold_history),
        ):
            all_parts[name].append(value)
        del (
            outer_compact,
            outer_augmented,
            outer_standardized,
            outer_latent,
            outer_graphs,
            graph_result,
        )
        gc.collect()

    combined = {
        name: pd.concat(parts, ignore_index=True, sort=False)
        for name, parts in all_parts.items()
    }
    evaluation = combined["evaluation"]
    if evaluation.groupby(["method_name", "FAM"]).size().ne(1).any():
        raise AssertionError("Every advanced method/family must be unique")
    summary = aggregate_evaluation(evaluation)
    methods = sorted(evaluation["method_name"].unique())
    comparisons = pd.DataFrame(
        [
            paired_bootstrap(
                evaluation,
                first,
                second,
                metric=metric,
            )
            for first, second in (
                (LIBRARY_SELECTED_METHOD, RANKING_SELECTED_METHOD),
                (RANKING_SELECTED_METHOD, GRAPH_SELECTED_METHOD),
                (GRAPH_SELECTED_METHOD, LIBRARY_SELECTED_METHOD),
            )
            for metric in METRIC_NAMES
            if first in methods and second in methods
        ]
    )
    interpretation = {
        "population": "80 fixed original-train families",
        "completed_outer_folds": list(selected_folds),
        "library_models": [
            asdict(spec) for spec in LIBRARY_MODEL_SPECS
        ],
        "compact_features": list(COMPACT_FEATURES),
        "ranking_objectives": [
            asdict(objective) for objective in RANKING_OBJECTIVES
        ],
        "graph_specs": [asdict(spec) for spec in GRAPH_SPECS],
        "all_selection_uses_inner_validation_only": True,
        "outer_test_used_for_selection": False,
        "old_validation_or_test_used": False,
    }
    for name, frame in combined.items():
        suffix = "csv.gz" if name == "predictions" else "csv"
        frame.to_csv(
            output_dir / f"nested_cv_{name}.{suffix}",
            index=False,
            compression="gzip" if suffix.endswith(".gz") else None,
        )
    summary.to_csv(
        output_dir / "nested_cv_overall_summary.csv",
        index=False,
    )
    comparisons.to_csv(
        output_dir / "nested_cv_paired_comparisons.csv",
        index=False,
    )
    (output_dir / "nested_cv_interpretation.json").write_text(
        json.dumps(
            interpretation,
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )
    )
    return {**combined, "summary": summary, "interpretation": interpretation}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--sa-nested-root", type=Path, required=True)
    parser.add_argument("--feature-search-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit-families", type=int, default=80)
    parser.add_argument("--folds", nargs="*", type=int)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    rows = pd.read_csv(args.rows)
    rows = rows[rows["split"].eq("train")].reset_index(drop=True)
    families = rows["FAM"].drop_duplicates().iloc[: args.limit_families]
    rows = rows[rows["FAM"].isin(families)].reset_index(drop=True)
    result = run_advanced_models(
        rows,
        args.embedding_dir,
        args.sa_nested_root,
        args.feature_search_root,
        args.output,
        training_config=TrainingConfig(
            seed=42,
            max_epochs=args.max_epochs,
            patience=args.patience,
            learning_rate=8e-4,
            weight_decay=2e-4,
            family_batch_size=8,
            pairs_per_family=768,
        ),
        device_name=args.device,
        folds_to_run=tuple(args.folds) if args.folds else None,
        reuse=args.reuse,
    )
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
