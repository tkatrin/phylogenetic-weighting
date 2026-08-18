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

from analysis.deepsets_model import (
    DeepSetsConfig,
    TrainingConfig,
    predict_families,
    train_family_model,
)
from analysis.distillation import (
    DISTILLED_METHOD,
    PCA_CONTROL_METHOD,
    DistillationConfig,
    build_augmented_features,
    center_embeddings_within_families,
    fit_distillation_adapter,
    fit_student_pca_control,
    geometry_fidelity,
    latent_geometry_features,
    select_distillation_adapter,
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


def _load_native_geometry(path: Path, n_rows: int) -> np.ndarray:
    state = np.load(path)
    geometry = state["geometry"].astype(np.float32)
    if geometry.shape[0] != n_rows:
        raise ValueError(f"Geometry rows do not align: {path}")
    return geometry


def _save_checkpoint(
    path: Path,
    result: dict,
    model_config: DeepSetsConfig,
    training_config: TrainingConfig,
    mean: np.ndarray,
    scale: np.ndarray,
    selected_epochs: int,
    method_name: str,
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
            "feature_variant": method_name,
            "outer_fold": fold,
            "nested_cv_checkpoint": True,
            "backbone": "chandar-lab/SaAMPLIFY_120M",
            "teacher": "esmc_300m",
            "teacher_required_at_inference": False,
        },
        path,
    )


def _fold_is_complete(fold_dir: Path) -> bool:
    required = [
        "outer_predictions.csv.gz",
        "outer_evaluation.csv",
        "training_history.csv",
        "selected_configuration.csv",
        "adapter_search.csv",
        "geometry_runtime.csv",
        "adapter_diagnostics.csv",
    ]
    return all((fold_dir / name).exists() for name in required)


def _load_completed_fold(fold_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "predictions": pd.read_csv(fold_dir / "outer_predictions.csv.gz"),
        "evaluation": pd.read_csv(fold_dir / "outer_evaluation.csv"),
        "history": pd.read_csv(fold_dir / "training_history.csv"),
        "selected": pd.read_csv(fold_dir / "selected_configuration.csv"),
        "search": pd.read_csv(fold_dir / "adapter_search.csv"),
        "geometry_runtime": pd.read_csv(
            fold_dir / "geometry_runtime.csv"
        ),
        "adapter_diagnostics": pd.read_csv(
            fold_dir / "adapter_diagnostics.csv"
        ),
    }


def run_nested_distillation(
    rows: pd.DataFrame,
    student_embedding_dir: str | Path,
    teacher_embedding_dir: str | Path,
    sa_nested_root: str | Path,
    output_dir: str | Path,
    distillation_config: DistillationConfig | None = None,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
    folds_to_run: tuple[int, ...] | None = None,
    reuse: bool = False,
) -> dict:
    distillation_config = distillation_config or DistillationConfig()
    training_config = training_config or TrainingConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sa_nested_root = Path(sa_nested_root)
    rows = rows.reset_index(drop=True).copy()
    if set(rows["split"]) != {"train"}:
        raise AssertionError(
            "Distillation accepts selected original-train rows only"
        )
    if rows.duplicated(["FAM", "sequence"]).any():
        raise AssertionError("Sequences must be unique within each family")

    assignments = pd.read_csv(
        sa_nested_root / "nested_cv_family_folds.csv"
    )
    if set(assignments["FAM"]) != set(rows["FAM"]):
        raise AssertionError("Fold assignments and selected rows differ")
    if assignments["outer_fold"].nunique() != 5:
        raise AssertionError("Expected the same five outer folds as baselines")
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

    print("Loading aligned SaAMPLIFY student embeddings")
    student = load_ordered_embeddings(rows, student_embedding_dir)
    print("Loading aligned ESM-C teacher embeddings")
    teacher = load_ordered_embeddings(rows, teacher_embedding_dir)
    centered_student = center_embeddings_within_families(rows, student)
    centered_teacher = center_embeddings_within_families(rows, teacher)
    device = torch.device(device_name)

    all_predictions = []
    all_evaluations = []
    all_histories = []
    all_selected = []
    all_search = []
    all_geometry_runtime = []
    all_adapter_diagnostics = []

    for fold in selected_folds:
        print(f"\n========== Distillation outer fold {fold + 1}/5 ==========")
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if reuse and _fold_is_complete(fold_dir):
            print(f"fold {fold}: reusing completed artifacts")
            completed = _load_completed_fold(fold_dir)
            all_predictions.append(completed["predictions"])
            all_evaluations.append(completed["evaluation"])
            all_histories.append(completed["history"])
            all_selected.append(completed["selected"])
            all_search.append(completed["search"])
            all_geometry_runtime.append(completed["geometry_runtime"])
            all_adapter_diagnostics.append(
                completed["adapter_diagnostics"]
            )
            continue

        fold_distillation_config = replace(
            distillation_config,
            seed=distillation_config.seed + fold,
        )
        fold_training_config = replace(
            training_config,
            seed=training_config.seed + fold,
        )

        inner_rows = _fold_rows(
            rows,
            assignments,
            fold,
            outer_stage=False,
        )
        inner_train_mask = inner_rows["split"].eq("train").to_numpy()
        inner_validation_mask = inner_rows["split"].eq(
            "validation"
        ).to_numpy()
        print("Selecting adapter only on inner-train/validation families")
        inner_adapter, adapter_search = select_distillation_adapter(
            rows,
            centered_student,
            centered_teacher,
            inner_train_mask,
            inner_validation_mask,
            fold_distillation_config,
        )
        adapter_search["outer_fold"] = fold
        adapter_search["selected"] = False
        adapter_search.loc[0, "selected"] = True
        inner_adapter.save(fold_dir / "inner_adapter.npz")
        selected_components = inner_adapter.output_dim
        selected_alpha = inner_adapter.ridge_alpha

        inner_control = fit_student_pca_control(
            centered_student,
            inner_train_mask,
            selected_components,
            fold_distillation_config.seed,
        )
        inner_control.save(fold_dir / "inner_student_pca_control.npz")
        inner_native_geometry = _load_native_geometry(
            sa_nested_root / f"fold_{fold}" / "inner_geometry.npz",
            len(rows),
        )
        inner_distilled_latent = inner_adapter.transform(centered_student)
        inner_control_latent = inner_control.transform(centered_student)
        inner_distilled_geometry, inner_distilled_runtime = (
            latent_geometry_features(rows, inner_distilled_latent)
        )
        inner_control_geometry, inner_control_runtime = (
            latent_geometry_features(rows, inner_control_latent)
        )
        inner_distilled_runtime["outer_fold"] = fold
        inner_distilled_runtime["stage"] = "inner"
        inner_distilled_runtime["method_name"] = DISTILLED_METHOD
        inner_control_runtime["outer_fold"] = fold
        inner_control_runtime["stage"] = "inner"
        inner_control_runtime["method_name"] = PCA_CONTROL_METHOD
        fold_geometry_runtime = [
            inner_distilled_runtime,
            inner_control_runtime,
        ]
        inner_features = {
            DISTILLED_METHOD: build_augmented_features(
                student,
                inner_native_geometry,
                inner_distilled_latent,
                inner_distilled_geometry,
            ),
            PCA_CONTROL_METHOD: build_augmented_features(
                student,
                inner_native_geometry,
                inner_control_latent,
                inner_control_geometry,
            ),
        }
        selected_epochs: dict[str, int] = {}
        fold_histories = []
        selected_records = []
        for method_name, features in inner_features.items():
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
                fold_training_config,
                device,
                f"{method_name}__inner_fold_{fold}",
            )
            selected_epochs[method_name] = max(
                1,
                int(result["best_epoch"]),
            )
            selected_records.append(
                {
                    "outer_fold": fold,
                    "method_name": method_name,
                    "components": selected_components,
                    "ridge_alpha": (
                        selected_alpha
                        if method_name == DISTILLED_METHOD
                        else np.nan
                    ),
                    "selected_epochs": selected_epochs[method_name],
                    "inner_validation_spearman": float(
                        result["best_validation_spearman"]
                    ),
                }
            )
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["method_name"] = method_name
            history["stage"] = "inner"
            fold_histories.append(history)
            del standardized, result
            gc.collect()
        del (
            inner_features,
            inner_native_geometry,
            inner_distilled_geometry,
            inner_control_geometry,
            inner_distilled_latent,
            inner_control_latent,
        )
        gc.collect()

        print("Refitting adapter and predictors on every outer-train family")
        outer_rows = _fold_rows(
            rows,
            assignments,
            fold,
            outer_stage=True,
        )
        outer_train_mask = outer_rows["split"].eq("train").to_numpy()
        outer_test_mask = outer_rows["split"].eq("outer_test").to_numpy()
        adapter_started = time.perf_counter()
        outer_adapter = fit_distillation_adapter(
            centered_student,
            centered_teacher,
            outer_train_mask,
            selected_components,
            selected_alpha,
            fold_distillation_config.seed + 100,
        )
        adapter_fit_seconds = time.perf_counter() - adapter_started
        outer_adapter.save(fold_dir / "outer_adapter.npz")
        outer_control = fit_student_pca_control(
            centered_student,
            outer_train_mask,
            selected_components,
            fold_distillation_config.seed + 100,
        )
        outer_control.save(fold_dir / "outer_student_pca_control.npz")

        outer_native_geometry = _load_native_geometry(
            sa_nested_root / f"fold_{fold}" / "outer_geometry.npz",
            len(rows),
        )
        outer_distilled_latent = outer_adapter.transform(centered_student)
        outer_control_latent = outer_control.transform(centered_student)
        outer_distilled_geometry, outer_distilled_runtime = (
            latent_geometry_features(rows, outer_distilled_latent)
        )
        outer_control_geometry, outer_control_runtime = (
            latent_geometry_features(rows, outer_control_latent)
        )
        outer_distilled_runtime["outer_fold"] = fold
        outer_distilled_runtime["stage"] = "outer"
        outer_distilled_runtime["method_name"] = DISTILLED_METHOD
        outer_control_runtime["outer_fold"] = fold
        outer_control_runtime["stage"] = "outer"
        outer_control_runtime["method_name"] = PCA_CONTROL_METHOD
        fold_geometry_runtime.extend(
            [outer_distilled_runtime, outer_control_runtime]
        )

        test_distilled_summary, test_distilled_family = geometry_fidelity(
            rows,
            outer_distilled_latent,
            centered_teacher,
            outer_test_mask,
            fold_distillation_config.fidelity_pairs_per_family,
            fold_distillation_config.seed + 200,
        )
        test_control_summary, test_control_family = geometry_fidelity(
            rows,
            outer_control_latent,
            centered_teacher,
            outer_test_mask,
            fold_distillation_config.fidelity_pairs_per_family,
            fold_distillation_config.seed + 200,
        )
        test_distilled_family["outer_fold"] = fold
        test_distilled_family["method_name"] = DISTILLED_METHOD
        test_control_family["outer_fold"] = fold
        test_control_family["method_name"] = PCA_CONTROL_METHOD
        fold_adapter_diagnostics = pd.concat(
            [test_distilled_family, test_control_family],
            ignore_index=True,
        )

        outer_features = {
            DISTILLED_METHOD: build_augmented_features(
                student,
                outer_native_geometry,
                outer_distilled_latent,
                outer_distilled_geometry,
            ),
            PCA_CONTROL_METHOD: build_augmented_features(
                student,
                outer_native_geometry,
                outer_control_latent,
                outer_control_geometry,
            ),
        }
        fold_predictions = []
        fold_evaluations = []
        for method_name, features in outer_features.items():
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
                fold_training_config,
                selected_epochs[method_name],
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
            evaluation["selected_epochs"] = selected_epochs[method_name]
            fold_predictions.append(predictions)
            fold_evaluations.append(evaluation)
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["method_name"] = method_name
            history["stage"] = "outer_refit"
            fold_histories.append(history)
            _save_checkpoint(
                fold_dir / f"{method_name}.pt",
                result,
                model_config,
                fold_training_config,
                mean,
                scale,
                selected_epochs[method_name],
                method_name,
                fold,
            )
            del standardized, result
            gc.collect()

        selected_frame = pd.DataFrame(selected_records)
        selected_frame["adapter_fit_seconds_outer"] = adapter_fit_seconds
        selected_frame["distilled_outer_test_geometry_score"] = (
            test_distilled_summary["selection_score"]
        )
        selected_frame["control_outer_test_geometry_score"] = (
            test_control_summary["selection_score"]
        )
        fold_predictions_frame = pd.concat(
            fold_predictions,
            ignore_index=True,
        )
        fold_evaluations_frame = pd.concat(
            fold_evaluations,
            ignore_index=True,
        )
        fold_history_frame = pd.concat(
            fold_histories,
            ignore_index=True,
            sort=False,
        )
        fold_geometry_frame = pd.concat(
            fold_geometry_runtime,
            ignore_index=True,
        )
        fold_predictions_frame.to_csv(
            fold_dir / "outer_predictions.csv.gz",
            index=False,
            compression="gzip",
        )
        fold_evaluations_frame.to_csv(
            fold_dir / "outer_evaluation.csv",
            index=False,
        )
        fold_history_frame.to_csv(
            fold_dir / "training_history.csv",
            index=False,
        )
        selected_frame.to_csv(
            fold_dir / "selected_configuration.csv",
            index=False,
        )
        adapter_search.to_csv(
            fold_dir / "adapter_search.csv",
            index=False,
        )
        fold_geometry_frame.to_csv(
            fold_dir / "geometry_runtime.csv",
            index=False,
        )
        fold_adapter_diagnostics.to_csv(
            fold_dir / "adapter_diagnostics.csv",
            index=False,
        )

        all_predictions.append(fold_predictions_frame)
        all_evaluations.append(fold_evaluations_frame)
        all_histories.append(fold_history_frame)
        all_selected.append(selected_frame)
        all_search.append(adapter_search)
        all_geometry_runtime.append(fold_geometry_frame)
        all_adapter_diagnostics.append(fold_adapter_diagnostics)
        del (
            outer_features,
            outer_native_geometry,
            outer_distilled_geometry,
            outer_control_geometry,
            outer_distilled_latent,
            outer_control_latent,
        )
        gc.collect()

    predictions = pd.concat(all_predictions, ignore_index=True)
    evaluation = pd.concat(all_evaluations, ignore_index=True)
    history = pd.concat(all_histories, ignore_index=True, sort=False)
    selected = pd.concat(all_selected, ignore_index=True)
    search = pd.concat(all_search, ignore_index=True)
    geometry_runtime = pd.concat(
        all_geometry_runtime,
        ignore_index=True,
    )
    adapter_diagnostics = pd.concat(
        all_adapter_diagnostics,
        ignore_index=True,
    )
    if evaluation.groupby(["method_name", "FAM"]).size().ne(1).any():
        raise AssertionError(
            "Every completed method/family pair must occur exactly once"
        )
    summary = aggregate_evaluation(evaluation)
    comparison = {
        metric: paired_bootstrap(
            evaluation,
            DISTILLED_METHOD,
            PCA_CONTROL_METHOD,
            metric=metric,
        )
        for metric in METRIC_NAMES
    }
    fold_summary_records = []
    for (method_name, fold), part in evaluation.groupby(
        ["method_name", "outer_fold"]
    ):
        record = {
            "method_name": method_name,
            "outer_fold": fold,
            "n_families": part["FAM"].nunique(),
        }
        for metric in METRIC_NAMES:
            record[f"{metric}_mean"] = float(part[metric].mean())
        fold_summary_records.append(record)
    fold_summary = pd.DataFrame(fold_summary_records)
    interpretation = {
        "population": (
            f"{rows['FAM'].nunique()} selected original-train families"
        ),
        "completed_outer_folds": list(selected_folds),
        "student": "chandar-lab/SaAMPLIFY_120M",
        "teacher": "esmc_300m",
        "student_and_teacher_plms_frozen": True,
        "adapter": (
            "ridge mapping from within-family-centered SaAMPLIFY embeddings "
            "to fold-specific PCA coordinates of centered ESM-C embeddings"
        ),
        "adapter_hyperparameters_selected_on": (
            "inner-validation teacher-geometry fidelity"
        ),
        "weight_predictor_selected_on": (
            "inner-validation true-weight Spearman"
        ),
        "outer_test_teacher_embeddings_used_by_predictor": False,
        "outer_test_teacher_embeddings_used_posthoc_for_fidelity_only": True,
        "external_test_was_used": False,
        "old_validation_was_used": False,
        "pca_control_has_same_added_dimension": True,
        "distilled_vs_control": comparison,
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
    fold_summary.to_csv(
        output_dir / "nested_cv_fold_summary.csv",
        index=False,
    )
    history.to_csv(
        output_dir / "nested_cv_training_history.csv",
        index=False,
    )
    selected.to_csv(
        output_dir / "nested_cv_selected_configuration.csv",
        index=False,
    )
    search.to_csv(
        output_dir / "nested_cv_adapter_search.csv",
        index=False,
    )
    geometry_runtime.to_csv(
        output_dir / "nested_cv_geometry_runtime.csv",
        index=False,
    )
    adapter_diagnostics.to_csv(
        output_dir / "nested_cv_adapter_diagnostics.csv",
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
        "fold_summary": fold_summary,
        "selected": selected,
        "search": search,
        "geometry_runtime": geometry_runtime,
        "adapter_diagnostics": adapter_diagnostics,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--student-embedding-dir", type=Path, required=True)
    parser.add_argument("--teacher-embedding-dir", type=Path, required=True)
    parser.add_argument("--sa-nested-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit-families", type=int, default=80)
    parser.add_argument("--folds", nargs="*", type=int)
    parser.add_argument("--max-epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    rows = pd.read_csv(args.rows)
    rows = rows[rows["split"].eq("train")].reset_index(drop=True)
    family_order = (
        rows["FAM"].drop_duplicates().iloc[: args.limit_families]
    )
    rows = rows[rows["FAM"].isin(family_order)].reset_index(drop=True)
    result = run_nested_distillation(
        rows,
        args.student_embedding_dir,
        args.teacher_embedding_dir,
        args.sa_nested_root,
        args.output,
        distillation_config=DistillationConfig(seed=42),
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
        folds_to_run=(
            tuple(args.folds)
            if args.folds
            else None
        ),
        reuse=args.reuse,
    )
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
