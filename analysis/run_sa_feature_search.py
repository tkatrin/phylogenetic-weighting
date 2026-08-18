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
    model_parameter_count as independent_parameter_count,
    predict_families,
    train_family_model,
)
from analysis.distillation import (
    center_embeddings_within_families,
    fit_student_pca_control,
)
from analysis.embedding_feature_study import load_ordered_embeddings
from analysis.nested_grouped_cv import (
    standardize_for_mask,
    train_fixed_epoch_model,
)
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    json_default,
    paired_bootstrap,
)
from analysis.sa_feature_search import (
    FEATURE_SELECTED_METHOD,
    FEATURE_VARIANTS,
    JOINT_SELECTED_METHOD,
    FeatureSearchConfig,
    build_sa_feature_variant,
    copy_selected_outer_rows,
    feature_method_name,
    prepare_pca_representations,
    select_inner_candidate,
)
from analysis.set_architectures import (
    ARCHITECTURE_SPECS,
    model_parameter_count,
    predict_architecture,
    refit_architecture,
    save_architecture_checkpoint,
    train_architecture,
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


def _load_fold_geometry(
    path: Path,
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    state = np.load(path)
    geometry = state["geometry"].astype(np.float32)
    top_indices = state["top_indices"].astype(np.int64)
    if geometry.shape[0] != n_rows:
        raise ValueError(f"Geometry rows do not align: {path}")
    return geometry, top_indices


def _load_density(path: Path, n_rows: int) -> np.ndarray:
    state = np.load(path, allow_pickle=True)
    density = state["density"].astype(np.float32)
    if density.shape != (n_rows, 16):
        raise ValueError("Legacy density features do not align")
    return density


def _save_independent_checkpoint(
    path: Path,
    result: dict,
    model_config: DeepSetsConfig,
    training_config: TrainingConfig,
    mean: np.ndarray,
    scale: np.ndarray,
    selected_epochs: int,
    feature_variant: str,
    fold: int,
) -> None:
    torch.save(
        {
            "state_dict": result["model"].cpu().state_dict(),
            "model_config": asdict(model_config),
            "training_config": asdict(training_config),
            "feature_mean": mean,
            "feature_scale": scale,
            "best_epoch": selected_epochs,
            "feature_variant": feature_variant,
            "outer_fold": fold,
            "nested_cv_checkpoint": True,
            "selection": "inner feature and architecture search",
            "backbone": "chandar-lab/SaAMPLIFY_120M",
            "teacher_required_at_inference": False,
        },
        path,
    )


def _fold_complete(fold_dir: Path) -> bool:
    return all(
        (fold_dir / name).exists()
        for name in (
            "outer_predictions.csv.gz",
            "outer_evaluation.csv",
            "feature_search.csv",
            "joint_architecture_search.csv",
            "selected_feature.csv",
            "selected_joint_configuration.csv",
            "training_history.csv",
            "pca_geometry_runtime.csv",
        )
    )


def _load_fold(fold_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "predictions": pd.read_csv(fold_dir / "outer_predictions.csv.gz"),
        "evaluation": pd.read_csv(fold_dir / "outer_evaluation.csv"),
        "feature_search": pd.read_csv(fold_dir / "feature_search.csv"),
        "joint_search": pd.read_csv(
            fold_dir / "joint_architecture_search.csv"
        ),
        "selected_feature": pd.read_csv(fold_dir / "selected_feature.csv"),
        "selected_joint": pd.read_csv(
            fold_dir / "selected_joint_configuration.csv"
        ),
        "history": pd.read_csv(fold_dir / "training_history.csv"),
        "runtime": pd.read_csv(fold_dir / "pca_geometry_runtime.csv"),
    }


def _build_variant(
    variant: str,
    embeddings: np.ndarray,
    centered: np.ndarray,
    density: np.ndarray,
    geometry: np.ndarray,
    top_indices: np.ndarray,
    latents: dict[int, np.ndarray],
    latent_geometries: dict[int, np.ndarray],
) -> np.ndarray:
    return build_sa_feature_variant(
        variant,
        embeddings,
        centered,
        density,
        geometry,
        top_indices,
        latents,
        latent_geometries,
    )


def run_sa_feature_search(
    rows: pd.DataFrame,
    embedding_dir: str | Path,
    density_path: str | Path,
    sa_nested_root: str | Path,
    output_dir: str | Path,
    search_config: FeatureSearchConfig | None = None,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
    folds_to_run: tuple[int, ...] | None = None,
    reuse: bool = False,
) -> dict:
    search_config = search_config or FeatureSearchConfig()
    training_config = training_config or TrainingConfig()
    sa_nested_root = Path(sa_nested_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = rows.reset_index(drop=True).copy()
    if set(rows["split"]) != {"train"}:
        raise AssertionError("Feature search accepts original-train rows only")
    if rows["FAM"].nunique() != search_config.expected_families:
        raise AssertionError(
            f"Expected {search_config.expected_families} families"
        )
    if rows.duplicated(["FAM", "sequence"]).any():
        raise AssertionError("Sequences must be unique within families")

    assignments = pd.read_csv(
        sa_nested_root / "nested_cv_family_folds.csv"
    )
    if set(assignments["FAM"]) != set(rows["FAM"]):
        raise AssertionError("Rows and fold assignments differ")
    assignments.to_csv(
        output_dir / "nested_cv_family_folds.csv",
        index=False,
    )
    selected_folds = (
        tuple(
            int(fold)
            for fold in sorted(assignments["outer_fold"].unique())
        )
        if folds_to_run is None
        else tuple(int(fold) for fold in folds_to_run)
    )

    print("Loading aligned SaAMPLIFY embeddings")
    embeddings = load_ordered_embeddings(rows, embedding_dir)
    centered = center_embeddings_within_families(rows, embeddings)
    density = _load_density(Path(density_path), len(rows))
    device = torch.device(device_name)

    all_predictions = []
    all_evaluations = []
    all_feature_search = []
    all_joint_search = []
    all_selected_features = []
    all_selected_joint = []
    all_histories = []
    all_runtimes = []

    for fold in selected_folds:
        print(f"\n========== Feature search outer fold {fold + 1}/5 ==========")
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if reuse and _fold_complete(fold_dir):
            print(f"fold {fold}: reusing completed artifacts")
            completed = _load_fold(fold_dir)
            all_predictions.append(completed["predictions"])
            all_evaluations.append(completed["evaluation"])
            all_feature_search.append(completed["feature_search"])
            all_joint_search.append(completed["joint_search"])
            all_selected_features.append(completed["selected_feature"])
            all_selected_joint.append(completed["selected_joint"])
            all_histories.append(completed["history"])
            all_runtimes.append(completed["runtime"])
            continue

        fold_training = replace(
            training_config,
            seed=int(training_config.seed + fold),
        )
        fold_histories = []

        inner_rows = _fold_rows(rows, assignments, fold, outer_stage=False)
        inner_train_mask = inner_rows["split"].eq("train").to_numpy()
        inner_geometry, inner_top_indices = _load_fold_geometry(
            sa_nested_root / f"fold_{fold}" / "inner_geometry.npz",
            len(rows),
        )
        inner_projector = fit_student_pca_control(
            centered,
            inner_train_mask,
            max(search_config.pca_components),
            search_config.seed + fold,
        )
        inner_projector.save(fold_dir / "inner_centered_pca.npz")
        (
            inner_latents,
            inner_latent_geometries,
            inner_runtime,
        ) = prepare_pca_representations(
            rows,
            inner_projector,
            centered,
            search_config.pca_components,
        )
        inner_runtime["outer_fold"] = fold
        inner_runtime["stage"] = "inner"

        feature_records = []
        selected_epochs: dict[str, int] = {}
        print(f"Screening {len(FEATURE_VARIANTS)} feature variants")
        for variant in FEATURE_VARIANTS:
            method_name = feature_method_name(variant)
            features = _build_variant(
                variant,
                embeddings,
                centered,
                density,
                inner_geometry,
                inner_top_indices,
                inner_latents,
                inner_latent_geometries,
            )
            standardized, _, _ = standardize_for_mask(
                features,
                inner_train_mask,
            )
            model_config = DeepSetsConfig(
                input_dim=features.shape[1],
                contextual=False,
            )
            result = train_family_model(
                inner_rows,
                standardized,
                model_config,
                fold_training,
                device,
                f"{method_name}__inner_fold_{fold}",
            )
            epochs = max(1, int(result["best_epoch"]))
            selected_epochs[variant] = epochs
            feature_records.append(
                {
                    "outer_fold": fold,
                    "feature_variant": variant,
                    "method_name": method_name,
                    "feature_dim": features.shape[1],
                    "selected_epochs": epochs,
                    "inner_validation_spearman": float(
                        result["best_validation_spearman"]
                    ),
                    "parameter_count": independent_parameter_count(
                        result["model"]
                    ),
                }
            )
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["feature_variant"] = variant
            history["method_name"] = method_name
            history["architecture_kind"] = "independent_mlp"
            history["stage"] = "inner"
            fold_histories.append(history)
            del features, standardized, result
            gc.collect()

        feature_search = pd.DataFrame(feature_records)
        selected_feature_row = select_inner_candidate(feature_search)
        selected_variant = str(selected_feature_row["feature_variant"])
        selected_source_method = str(selected_feature_row["method_name"])
        selected_feature = pd.DataFrame(
            [
                {
                    "outer_fold": fold,
                    "selected_feature_variant": selected_variant,
                    "selected_source_method": selected_source_method,
                    "inner_validation_spearman": float(
                        selected_feature_row[
                            "inner_validation_spearman"
                        ]
                    ),
                    "selected_epochs": int(
                        selected_feature_row["selected_epochs"]
                    ),
                }
            ]
        )
        print(f"Inner-selected feature: {selected_variant}")

        selected_inner_features = _build_variant(
            selected_variant,
            embeddings,
            centered,
            density,
            inner_geometry,
            inner_top_indices,
            inner_latents,
            inner_latent_geometries,
        )
        selected_inner_standardized, _, _ = standardize_for_mask(
            selected_inner_features,
            inner_train_mask,
        )
        joint_records = [
            {
                "outer_fold": fold,
                "feature_variant": selected_variant,
                "architecture_kind": "independent_mlp",
                "candidate_method_name": selected_source_method,
                "selected_epochs": int(
                    selected_feature_row["selected_epochs"]
                ),
                "inner_validation_spearman": float(
                    selected_feature_row["inner_validation_spearman"]
                ),
                "parameter_count": int(
                    selected_feature_row["parameter_count"]
                ),
            }
        ]
        architecture_specs = {}
        for base_spec in ARCHITECTURE_SPECS:
            spec = replace(
                base_spec,
                method_name=f"sa_joint_candidate__{base_spec.kind}",
            )
            architecture_specs[spec.kind] = spec
            result = train_architecture(
                inner_rows,
                selected_inner_standardized,
                spec,
                fold_training,
                device,
            )
            epochs = max(1, int(result["best_epoch"]))
            joint_records.append(
                {
                    "outer_fold": fold,
                    "feature_variant": selected_variant,
                    "architecture_kind": spec.kind,
                    "candidate_method_name": spec.method_name,
                    "selected_epochs": epochs,
                    "inner_validation_spearman": float(
                        result["best_validation_spearman"]
                    ),
                    "parameter_count": model_parameter_count(
                        result["model"]
                    ),
                }
            )
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["feature_variant"] = selected_variant
            history["method_name"] = spec.method_name
            history["architecture_kind"] = spec.kind
            history["stage"] = "inner"
            fold_histories.append(history)
            del result
            gc.collect()
        joint_search = pd.DataFrame(joint_records)
        selected_joint_row = select_inner_candidate(joint_search)
        selected_architecture = str(
            selected_joint_row["architecture_kind"]
        )
        selected_joint_epochs = int(
            selected_joint_row["selected_epochs"]
        )
        selected_joint = pd.DataFrame(
            [
                {
                    "outer_fold": fold,
                    "selected_feature_variant": selected_variant,
                    "selected_architecture_kind": selected_architecture,
                    "selected_source_method": str(
                        selected_joint_row["candidate_method_name"]
                    ),
                    "inner_validation_spearman": float(
                        selected_joint_row[
                            "inner_validation_spearman"
                        ]
                    ),
                    "selected_epochs": selected_joint_epochs,
                }
            ]
        )
        print(
            "Inner-selected joint configuration: "
            f"{selected_variant} + {selected_architecture}"
        )
        del (
            selected_inner_features,
            selected_inner_standardized,
            inner_geometry,
            inner_latents,
            inner_latent_geometries,
        )
        gc.collect()

        outer_rows = _fold_rows(rows, assignments, fold, outer_stage=True)
        outer_train_mask = outer_rows["split"].eq("train").to_numpy()
        outer_geometry, outer_top_indices = _load_fold_geometry(
            sa_nested_root / f"fold_{fold}" / "outer_geometry.npz",
            len(rows),
        )
        outer_projector = fit_student_pca_control(
            centered,
            outer_train_mask,
            max(search_config.pca_components),
            search_config.seed + 100 + fold,
        )
        outer_projector.save(fold_dir / "outer_centered_pca.npz")
        (
            outer_latents,
            outer_latent_geometries,
            outer_runtime,
        ) = prepare_pca_representations(
            rows,
            outer_projector,
            centered,
            search_config.pca_components,
        )
        outer_runtime["outer_fold"] = fold
        outer_runtime["stage"] = "outer"

        fold_predictions = []
        fold_evaluations = []
        print("Refitting every feature candidate on outer-train families")
        for variant in FEATURE_VARIANTS:
            method_name = feature_method_name(variant)
            features = _build_variant(
                variant,
                embeddings,
                centered,
                density,
                outer_geometry,
                outer_top_indices,
                outer_latents,
                outer_latent_geometries,
            )
            standardized, mean, scale = standardize_for_mask(
                features,
                outer_train_mask,
            )
            model_config = DeepSetsConfig(
                input_dim=features.shape[1],
                contextual=False,
            )
            result = train_fixed_epoch_model(
                outer_rows,
                standardized,
                model_config,
                fold_training,
                selected_epochs[variant],
                device,
                f"{method_name}__outer_fold_{fold}",
            )
            predictions, evaluation = predict_families(
                result["model"],
                standardized,
                outer_rows,
                "outer_test",
                device,
                method_name,
            )
            predictions["outer_fold"] = fold
            evaluation["outer_fold"] = fold
            evaluation["selected_epochs"] = selected_epochs[variant]
            evaluation["feature_variant"] = variant
            fold_predictions.append(predictions)
            fold_evaluations.append(evaluation)
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["feature_variant"] = variant
            history["method_name"] = method_name
            history["architecture_kind"] = "independent_mlp"
            history["stage"] = "outer_refit"
            fold_histories.append(history)
            if (
                variant == selected_variant
                and selected_architecture == "independent_mlp"
            ):
                _save_independent_checkpoint(
                    fold_dir / f"{JOINT_SELECTED_METHOD}.pt",
                    result,
                    model_config,
                    fold_training,
                    mean,
                    scale,
                    selected_joint_epochs,
                    variant,
                    fold,
                )
            del features, standardized, result
            gc.collect()

        candidate_predictions = pd.concat(
            fold_predictions,
            ignore_index=True,
        )
        candidate_evaluations = pd.concat(
            fold_evaluations,
            ignore_index=True,
        )
        selected_feature_predictions = copy_selected_outer_rows(
            candidate_predictions,
            selected_feature,
            FEATURE_SELECTED_METHOD,
        )
        selected_feature_evaluations = copy_selected_outer_rows(
            candidate_evaluations,
            selected_feature,
            FEATURE_SELECTED_METHOD,
        )

        if selected_architecture == "independent_mlp":
            joint_predictions = selected_feature_predictions.copy()
            joint_predictions["source_method_name"] = (
                selected_source_method
            )
            joint_predictions["method_name"] = JOINT_SELECTED_METHOD
            joint_evaluations = selected_feature_evaluations.copy()
            joint_evaluations["source_method_name"] = (
                selected_source_method
            )
            joint_evaluations["method_name"] = JOINT_SELECTED_METHOD
        else:
            selected_outer_features = _build_variant(
                selected_variant,
                embeddings,
                centered,
                density,
                outer_geometry,
                outer_top_indices,
                outer_latents,
                outer_latent_geometries,
            )
            (
                selected_outer_standardized,
                selected_mean,
                selected_scale,
            ) = standardize_for_mask(
                selected_outer_features,
                outer_train_mask,
            )
            selected_spec = replace(
                architecture_specs[selected_architecture],
                method_name=JOINT_SELECTED_METHOD,
            )
            result = refit_architecture(
                outer_rows,
                selected_outer_standardized,
                selected_spec,
                fold_training,
                selected_joint_epochs,
                device,
            )
            joint_predictions, joint_evaluations = predict_architecture(
                result["model"],
                selected_outer_standardized,
                outer_rows,
                "outer_test",
                device,
                JOINT_SELECTED_METHOD,
            )
            joint_predictions["outer_fold"] = fold
            joint_predictions["source_method_name"] = (
                selected_joint_row["candidate_method_name"]
            )
            joint_evaluations["outer_fold"] = fold
            joint_evaluations["source_method_name"] = (
                selected_joint_row["candidate_method_name"]
            )
            joint_evaluations["selected_epochs"] = selected_joint_epochs
            joint_evaluations["feature_variant"] = selected_variant
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["feature_variant"] = selected_variant
            history["method_name"] = JOINT_SELECTED_METHOD
            history["architecture_kind"] = selected_architecture
            history["stage"] = "outer_refit"
            fold_histories.append(history)
            save_architecture_checkpoint(
                fold_dir / f"{JOINT_SELECTED_METHOD}.pt",
                result,
                selected_spec,
                fold_training,
                selected_mean,
                selected_scale,
                selected_joint_epochs,
                fold,
            )
            del (
                selected_outer_features,
                selected_outer_standardized,
                result,
            )
            gc.collect()

        fold_predictions_frame = pd.concat(
            [
                candidate_predictions,
                selected_feature_predictions,
                joint_predictions,
            ],
            ignore_index=True,
            sort=False,
        )
        fold_evaluation_frame = pd.concat(
            [
                candidate_evaluations,
                selected_feature_evaluations,
                joint_evaluations,
            ],
            ignore_index=True,
            sort=False,
        )
        fold_history_frame = pd.concat(
            fold_histories,
            ignore_index=True,
            sort=False,
        )
        fold_runtime = pd.concat(
            [inner_runtime, outer_runtime],
            ignore_index=True,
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
        feature_search.to_csv(fold_dir / "feature_search.csv", index=False)
        joint_search.to_csv(
            fold_dir / "joint_architecture_search.csv",
            index=False,
        )
        selected_feature.to_csv(
            fold_dir / "selected_feature.csv",
            index=False,
        )
        selected_joint.to_csv(
            fold_dir / "selected_joint_configuration.csv",
            index=False,
        )
        fold_history_frame.to_csv(
            fold_dir / "training_history.csv",
            index=False,
        )
        fold_runtime.to_csv(
            fold_dir / "pca_geometry_runtime.csv",
            index=False,
        )

        all_predictions.append(fold_predictions_frame)
        all_evaluations.append(fold_evaluation_frame)
        all_feature_search.append(feature_search)
        all_joint_search.append(joint_search)
        all_selected_features.append(selected_feature)
        all_selected_joint.append(selected_joint)
        all_histories.append(fold_history_frame)
        all_runtimes.append(fold_runtime)
        del (
            outer_geometry,
            outer_latents,
            outer_latent_geometries,
            candidate_predictions,
            candidate_evaluations,
        )
        gc.collect()

    predictions = pd.concat(all_predictions, ignore_index=True, sort=False)
    evaluation = pd.concat(all_evaluations, ignore_index=True, sort=False)
    feature_search = pd.concat(all_feature_search, ignore_index=True)
    joint_search = pd.concat(all_joint_search, ignore_index=True)
    selected_features = pd.concat(all_selected_features, ignore_index=True)
    selected_joint = pd.concat(all_selected_joint, ignore_index=True)
    history = pd.concat(all_histories, ignore_index=True, sort=False)
    runtime = pd.concat(all_runtimes, ignore_index=True)

    expected_methods = {
        *(feature_method_name(variant) for variant in FEATURE_VARIANTS),
        FEATURE_SELECTED_METHOD,
        JOINT_SELECTED_METHOD,
    }
    if set(evaluation["method_name"]) != expected_methods:
        raise AssertionError("Not every search method was evaluated")
    if evaluation.groupby(["method_name", "FAM"]).size().ne(1).any():
        raise AssertionError("Every method/family pair must be unique")
    if predictions.groupby(["method_name", "FAM"]).size().eq(0).any():
        raise AssertionError("Every method needs outer predictions")

    summary = aggregate_evaluation(evaluation)
    comparisons = []
    for variant in FEATURE_VARIANTS:
        for metric in METRIC_NAMES:
            comparisons.append(
                paired_bootstrap(
                    evaluation,
                    FEATURE_SELECTED_METHOD,
                    feature_method_name(variant),
                    metric=metric,
                )
            )
    for metric in METRIC_NAMES:
        comparisons.append(
            paired_bootstrap(
                evaluation,
                JOINT_SELECTED_METHOD,
                FEATURE_SELECTED_METHOD,
                metric=metric,
            )
        )
    interpretation = {
        "population": (
            f"{rows['FAM'].nunique()} selected original-train families"
        ),
        "completed_outer_folds": list(selected_folds),
        "backbone": "chandar-lab/SaAMPLIFY_120M",
        "feature_variants": list(FEATURE_VARIANTS),
        "pca_components": list(search_config.pca_components),
        "feature_selection": (
            "independent MLP feature candidate selected on inner-validation "
            "Spearman separately in each outer fold"
        ),
        "joint_selection": (
            "architecture selected on inner validation after selecting the "
            "feature candidate; outer test is used only for evaluation"
        ),
        "learned_again_per_outer_fold": [
            "fold-local saliency geometry from existing train-only probe",
            "centered SaAMPLIFY scaler and PCA",
            "feature standardizer",
            "MLP or set-architecture weights",
        ],
        "external_test_was_used": False,
        "old_validation_was_used": False,
        "teacher_was_used": False,
        "warning": (
            "The same 80-family development collection has been inspected in "
            "earlier experiments, so this is a nested post-development search "
            "rather than external confirmation."
        ),
    }

    predictions.to_csv(
        output_dir / "nested_cv_outer_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    evaluation.to_csv(
        output_dir / "nested_cv_outer_per_family.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "nested_cv_overall_summary.csv",
        index=False,
    )
    feature_search.to_csv(
        output_dir / "nested_cv_feature_search.csv",
        index=False,
    )
    joint_search.to_csv(
        output_dir / "nested_cv_joint_architecture_search.csv",
        index=False,
    )
    selected_features.to_csv(
        output_dir / "nested_cv_selected_features.csv",
        index=False,
    )
    selected_joint.to_csv(
        output_dir / "nested_cv_selected_joint_configuration.csv",
        index=False,
    )
    history.to_csv(
        output_dir / "nested_cv_training_history.csv",
        index=False,
    )
    runtime.to_csv(
        output_dir / "nested_cv_pca_geometry_runtime.csv",
        index=False,
    )
    pd.DataFrame(comparisons).to_csv(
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
    return {
        "predictions": predictions,
        "evaluation": evaluation,
        "summary": summary,
        "feature_search": feature_search,
        "joint_search": joint_search,
        "selected_features": selected_features,
        "selected_joint": selected_joint,
        "history": history,
        "runtime": runtime,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--density", type=Path, required=True)
    parser.add_argument("--sa-nested-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit-families", type=int, default=80)
    parser.add_argument("--folds", nargs="*", type=int)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    rows = pd.read_csv(args.rows)
    rows = rows[rows["split"].eq("train")].reset_index(drop=True)
    family_order = (
        rows["FAM"].drop_duplicates().iloc[: args.limit_families]
    )
    rows = rows[rows["FAM"].isin(family_order)].reset_index(drop=True)
    result = run_sa_feature_search(
        rows,
        args.embedding_dir,
        args.density,
        args.sa_nested_root,
        args.output,
        search_config=FeatureSearchConfig(seed=42),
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
