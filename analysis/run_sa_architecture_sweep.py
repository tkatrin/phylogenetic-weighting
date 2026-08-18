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
    fit_feature_standardizer,
)
from analysis.distillation import (
    StudentPCAControl,
    build_augmented_features,
    center_embeddings_within_families,
    latent_geometry_features,
)
from analysis.embedding_feature_study import load_ordered_embeddings
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    json_default,
    paired_bootstrap,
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


def _load_geometry(path: Path, n_rows: int) -> np.ndarray:
    geometry = np.load(path)["geometry"].astype(np.float32)
    if geometry.shape[0] != n_rows:
        raise ValueError(f"Geometry does not align: {path}")
    return geometry


def _standardize(
    features: np.ndarray,
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, scale = fit_feature_standardizer(features, fit_mask)
    standardized = ((features - mean) / scale).astype(np.float32)
    return standardized, mean, scale


def _fold_complete(fold_dir: Path) -> bool:
    return all(
        (fold_dir / name).exists()
        for name in [
            "outer_predictions.csv.gz",
            "outer_evaluation.csv",
            "selected_epochs.csv",
            "training_history.csv",
        ]
    )


def _load_fold(fold_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "predictions": pd.read_csv(fold_dir / "outer_predictions.csv.gz"),
        "evaluation": pd.read_csv(fold_dir / "outer_evaluation.csv"),
        "selected": pd.read_csv(fold_dir / "selected_epochs.csv"),
        "history": pd.read_csv(fold_dir / "training_history.csv"),
    }


def run_architecture_sweep(
    rows: pd.DataFrame,
    student_embedding_dir: str | Path,
    sa_nested_root: str | Path,
    distillation_root: str | Path,
    output_dir: str | Path,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
    folds_to_run: tuple[int, ...] | None = None,
    reuse: bool = False,
) -> dict:
    training_config = training_config or TrainingConfig()
    sa_nested_root = Path(sa_nested_root)
    distillation_root = Path(distillation_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = rows.reset_index(drop=True).copy()
    if set(rows["split"]) != {"train"}:
        raise AssertionError("Architecture sweep accepts original train only")

    assignments = pd.read_csv(
        distillation_root / "nested_cv_family_folds.csv"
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
    student = load_ordered_embeddings(rows, student_embedding_dir)
    centered = center_embeddings_within_families(rows, student)
    device = torch.device(device_name)

    all_predictions = []
    all_evaluations = []
    all_selected = []
    all_histories = []
    for fold in selected_folds:
        print(f"\n========== Architecture outer fold {fold + 1}/5 ==========")
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if reuse and _fold_complete(fold_dir):
            print(f"fold {fold}: reusing completed artifacts")
            completed = _load_fold(fold_dir)
            all_predictions.append(completed["predictions"])
            all_evaluations.append(completed["evaluation"])
            all_selected.append(completed["selected"])
            all_histories.append(completed["history"])
            continue

        fold_training_config = replace(
            training_config,
            seed=int(training_config.seed + fold),
        )
        inner_rows = _fold_rows(
            rows,
            assignments,
            fold,
            outer_stage=False,
        )
        inner_train_mask = inner_rows["split"].eq("train").to_numpy()
        inner_projector = StudentPCAControl.load(
            distillation_root
            / f"fold_{fold}"
            / "inner_student_pca_control.npz"
        )
        inner_latent = inner_projector.transform(centered)
        inner_latent_geometry, _ = latent_geometry_features(
            rows,
            inner_latent,
        )
        inner_native_geometry = _load_geometry(
            sa_nested_root / f"fold_{fold}" / "inner_geometry.npz",
            len(rows),
        )
        inner_features = build_augmented_features(
            student,
            inner_native_geometry,
            inner_latent,
            inner_latent_geometry,
        )
        inner_standardized, _, _ = _standardize(
            inner_features,
            inner_train_mask,
        )

        selected_epochs = {}
        fold_selected = []
        fold_histories = []
        for spec in ARCHITECTURE_SPECS:
            result = train_architecture(
                inner_rows,
                inner_standardized,
                spec,
                fold_training_config,
                device,
            )
            epochs = max(1, int(result["best_epoch"]))
            selected_epochs[spec.method_name] = epochs
            fold_selected.append(
                {
                    "outer_fold": fold,
                    "method_name": spec.method_name,
                    "architecture_kind": spec.kind,
                    "selected_epochs": epochs,
                    "inner_validation_spearman": float(
                        result["best_validation_spearman"]
                    ),
                    "parameter_count": model_parameter_count(
                        result["model"]
                    ),
                    "input_dim": inner_features.shape[1],
                    "latent_dim": inner_projector.output_dim,
                }
            )
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["method_name"] = spec.method_name
            history["stage"] = "inner"
            fold_histories.append(history)
            del result
            gc.collect()
        del (
            inner_features,
            inner_standardized,
            inner_native_geometry,
            inner_latent,
            inner_latent_geometry,
        )
        gc.collect()

        print("Refitting architectures on every outer-train family")
        outer_rows = _fold_rows(
            rows,
            assignments,
            fold,
            outer_stage=True,
        )
        outer_train_mask = outer_rows["split"].eq("train").to_numpy()
        outer_projector = StudentPCAControl.load(
            distillation_root
            / f"fold_{fold}"
            / "outer_student_pca_control.npz"
        )
        outer_latent = outer_projector.transform(centered)
        outer_latent_geometry, _ = latent_geometry_features(
            rows,
            outer_latent,
        )
        outer_native_geometry = _load_geometry(
            sa_nested_root / f"fold_{fold}" / "outer_geometry.npz",
            len(rows),
        )
        outer_features = build_augmented_features(
            student,
            outer_native_geometry,
            outer_latent,
            outer_latent_geometry,
        )
        outer_standardized, mean, scale = _standardize(
            outer_features,
            outer_train_mask,
        )

        fold_predictions = []
        fold_evaluations = []
        for spec in ARCHITECTURE_SPECS:
            result = refit_architecture(
                outer_rows,
                outer_standardized,
                spec,
                fold_training_config,
                selected_epochs[spec.method_name],
                device,
            )
            predictions, evaluation = predict_architecture(
                result["model"],
                outer_standardized,
                outer_rows,
                "outer_test",
                device,
                spec.method_name,
            )
            predictions["outer_fold"] = fold
            evaluation["outer_fold"] = fold
            evaluation["selected_epochs"] = selected_epochs[
                spec.method_name
            ]
            fold_predictions.append(predictions)
            fold_evaluations.append(evaluation)
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["method_name"] = spec.method_name
            history["stage"] = "outer_refit"
            fold_histories.append(history)
            save_architecture_checkpoint(
                fold_dir / f"{spec.method_name}.pt",
                result,
                spec,
                fold_training_config,
                mean,
                scale,
                selected_epochs[spec.method_name],
                fold,
            )
            del result
            gc.collect()

        fold_predictions_frame = pd.concat(
            fold_predictions,
            ignore_index=True,
        )
        fold_evaluations_frame = pd.concat(
            fold_evaluations,
            ignore_index=True,
        )
        fold_selected_frame = pd.DataFrame(fold_selected)
        fold_history_frame = pd.concat(
            fold_histories,
            ignore_index=True,
            sort=False,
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
        fold_selected_frame.to_csv(
            fold_dir / "selected_epochs.csv",
            index=False,
        )
        fold_history_frame.to_csv(
            fold_dir / "training_history.csv",
            index=False,
        )
        all_predictions.append(fold_predictions_frame)
        all_evaluations.append(fold_evaluations_frame)
        all_selected.append(fold_selected_frame)
        all_histories.append(fold_history_frame)
        del (
            outer_features,
            outer_standardized,
            outer_native_geometry,
            outer_latent,
            outer_latent_geometry,
        )
        gc.collect()

    predictions = pd.concat(all_predictions, ignore_index=True)
    evaluation = pd.concat(all_evaluations, ignore_index=True)
    selected = pd.concat(all_selected, ignore_index=True)
    history = pd.concat(all_histories, ignore_index=True, sort=False)
    expected_methods = {spec.method_name for spec in ARCHITECTURE_SPECS}
    if set(evaluation["method_name"]) != expected_methods:
        raise AssertionError("Not every architecture was evaluated")
    if evaluation.groupby(["method_name", "FAM"]).size().ne(1).any():
        raise AssertionError("Every architecture/family pair must be unique")

    summary = aggregate_evaluation(evaluation)
    comparisons = []
    for first_index, first in enumerate(ARCHITECTURE_SPECS):
        for second in ARCHITECTURE_SPECS[first_index + 1 :]:
            for metric in METRIC_NAMES:
                comparisons.append(
                    paired_bootstrap(
                        evaluation,
                        first.method_name,
                        second.method_name,
                        metric=metric,
                    )
                )
    interpretation = {
        "population": (
            f"{rows['FAM'].nunique()} selected original-train families"
        ),
        "completed_outer_folds": list(selected_folds),
        "features": "frozen SaAMPLIFY centered-PCA control feature family",
        "architectures": [asdict(spec) for spec in ARCHITECTURE_SPECS],
        "architecture_hyperparameters_fixed_before_outer_test": True,
        "epoch_selected_on_inner_validation_only": True,
        "external_test_was_used": False,
        "old_validation_was_used": False,
        "teacher_required": False,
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
    selected.to_csv(
        output_dir / "nested_cv_selected_epochs.csv",
        index=False,
    )
    history.to_csv(
        output_dir / "nested_cv_training_history.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / "nested_cv_overall_summary.csv",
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
        "selected": selected,
        "history": history,
        "summary": summary,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--student-embedding-dir", type=Path, required=True)
    parser.add_argument("--sa-nested-root", type=Path, required=True)
    parser.add_argument("--distillation-root", type=Path, required=True)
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
    result = run_architecture_sweep(
        rows,
        args.student_embedding_dir,
        args.sa_nested_root,
        args.distillation_root,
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
