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
    predict_families,
    train_family_model,
)
from analysis.distillation import (
    center_embeddings_within_families,
    fit_student_pca_control,
    latent_geometry_features,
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
from analysis.sa_feature_search import select_inner_candidate


LAYER_NUMBERS = (6, 12, 18, 24)
SINGLE_LAYER_CANDIDATES = tuple(
    f"layer_{layer_number}" for layer_number in LAYER_NUMBERS
)
FUSION_CANDIDATES = (
    "mean_all_layers",
    "mean_last_two_layers",
    "concat_all_layers",
    "concat_last_two_layers",
)
LAYER_CANDIDATES = SINGLE_LAYER_CANDIDATES + FUSION_CANDIDATES
SELECTED_METHOD = "sa_multilayer__inner_selected"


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


def _method_name(candidate: str) -> str:
    return f"sa_multilayer__{candidate}"


def build_layer_latent_candidates(
    layer_latents: dict[int, np.ndarray],
    mean_all_latent: np.ndarray,
    mean_last_two_latent: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build equal-width layer and layer-fusion representations."""
    missing = set(LAYER_NUMBERS) - set(layer_latents)
    if missing:
        raise KeyError(f"Missing layer latents: {sorted(missing)}")
    n_rows = {len(value) for value in layer_latents.values()}
    n_rows.update((len(mean_all_latent), len(mean_last_two_latent)))
    if len(n_rows) != 1:
        raise ValueError("Every layer representation must have equal row count")
    if any(value.shape[1] < 128 for value in layer_latents.values()):
        raise ValueError("Every layer projector must contain 128 components")
    if mean_all_latent.shape[1] < 128 or mean_last_two_latent.shape[1] < 128:
        raise ValueError("Mean-layer projectors must contain 128 components")
    candidates = {
        f"layer_{layer_number}": layer_latents[layer_number][:, :128]
        for layer_number in LAYER_NUMBERS
    }
    candidates.update(
        {
            "mean_all_layers": mean_all_latent[:, :128],
            "mean_last_two_layers": mean_last_two_latent[:, :128],
            "concat_all_layers": np.hstack(
                [
                    layer_latents[layer_number][:, :32]
                    for layer_number in LAYER_NUMBERS
                ]
            ),
            "concat_last_two_layers": np.hstack(
                [
                    layer_latents[layer_number][:, :64]
                    for layer_number in (18, 24)
                ]
            ),
        }
    )
    for name, value in candidates.items():
        if value.shape != (next(iter(n_rows)), 128):
            raise ValueError(f"Unexpected candidate shape for {name}")
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite latent values for {name}")
        candidates[name] = value.astype(np.float32, copy=False)
    return candidates


def _fit_stage_candidates(
    rows: pd.DataFrame,
    centered_layers: dict[int, np.ndarray],
    fit_mask: np.ndarray,
    seed: int,
    output_dir: Path,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    layer_latents = {}
    projector_records = []
    for layer_number in LAYER_NUMBERS:
        projector = fit_student_pca_control(
            centered_layers[layer_number],
            fit_mask,
            128,
            seed + layer_number,
        )
        projector.save(output_dir / f"layer_{layer_number}_pca128.npz")
        layer_latents[layer_number] = projector.transform(
            centered_layers[layer_number]
        )
        projector_records.append(
            {
                "representation": f"layer_{layer_number}",
                "explained_variance": projector.explained_variance,
            }
        )

    mean_all = np.mean(
        np.stack(
            [centered_layers[layer] for layer in LAYER_NUMBERS],
            axis=0,
        ),
        axis=0,
        dtype=np.float32,
    )
    mean_last_two = np.mean(
        np.stack(
            [centered_layers[layer] for layer in (18, 24)],
            axis=0,
        ),
        axis=0,
        dtype=np.float32,
    )
    mean_latents = {}
    for name, representation in (
        ("mean_all_layers", mean_all),
        ("mean_last_two_layers", mean_last_two),
    ):
        projector = fit_student_pca_control(
            representation,
            fit_mask,
            128,
            seed + (100 if name == "mean_all_layers" else 200),
        )
        projector.save(output_dir / f"{name}_pca128.npz")
        mean_latents[name] = projector.transform(representation)
        projector_records.append(
            {
                "representation": name,
                "explained_variance": projector.explained_variance,
            }
        )

    candidates = build_layer_latent_candidates(
        layer_latents,
        mean_latents["mean_all_layers"],
        mean_latents["mean_last_two_layers"],
    )
    features = {}
    runtime_parts = []
    for name, latent in candidates.items():
        geometry, runtime = latent_geometry_features(rows, latent)
        features[name] = np.hstack([latent, geometry]).astype(np.float32)
        runtime = runtime.copy()
        runtime["representation"] = name
        runtime_parts.append(runtime)
    return features, pd.DataFrame(projector_records).merge(
        pd.concat(runtime_parts, ignore_index=True),
        on="representation",
        how="right",
    )


def _fold_complete(fold_dir: Path) -> bool:
    return all(
        (fold_dir / name).exists()
        for name in (
            "inner_layer_search.csv",
            "selected_layer_configuration.csv",
            "outer_predictions.csv.gz",
            "outer_evaluation.csv",
            "training_history.csv",
            "geometry_runtime.csv",
        )
    )


def _load_fold(fold_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "search": pd.read_csv(fold_dir / "inner_layer_search.csv"),
        "selection": pd.read_csv(
            fold_dir / "selected_layer_configuration.csv"
        ),
        "predictions": pd.read_csv(fold_dir / "outer_predictions.csv.gz"),
        "evaluation": pd.read_csv(fold_dir / "outer_evaluation.csv"),
        "history": pd.read_csv(fold_dir / "training_history.csv"),
        "runtime": pd.read_csv(fold_dir / "geometry_runtime.csv"),
    }


def run_multilayer_study(
    rows: pd.DataFrame,
    embedding_root: str | Path,
    fold_assignment_path: str | Path,
    output_dir: str | Path,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
    folds_to_run: tuple[int, ...] | None = None,
    reuse: bool = False,
) -> dict:
    training_config = training_config or TrainingConfig()
    embedding_root = Path(embedding_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = rows.reset_index(drop=True).copy()
    if set(rows["split"]) != {"train"} or rows["FAM"].nunique() != 80:
        raise AssertionError("Multilayer study requires the fixed 80 families")
    assignments = pd.read_csv(fold_assignment_path)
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

    print("Loading four aligned SaAMPLIFY layers")
    layer_embeddings = {
        layer: load_ordered_embeddings(
            rows,
            embedding_root / "embeddings" / f"layer_{layer}",
        )
        for layer in LAYER_NUMBERS
    }
    centered_layers = {
        layer: center_embeddings_within_families(rows, embeddings)
        for layer, embeddings in layer_embeddings.items()
    }
    del layer_embeddings
    gc.collect()
    device = torch.device(device_name)
    parts = {
        key: []
        for key in (
            "search",
            "selection",
            "predictions",
            "evaluation",
            "history",
            "runtime",
        )
    }

    for fold in selected_folds:
        print(f"\n========== Multilayer outer fold {fold + 1}/5 ==========")
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if reuse and _fold_complete(fold_dir):
            completed = _load_fold(fold_dir)
            for key, value in completed.items():
                parts[key].append(value)
            continue
        fold_training = replace(
            training_config,
            seed=training_config.seed + fold,
        )

        inner_rows = _fold_rows(rows, assignments, fold, False)
        inner_train_mask = inner_rows["split"].eq("train").to_numpy()
        inner_features, inner_runtime = _fit_stage_candidates(
            rows,
            centered_layers,
            inner_train_mask,
            fold_training.seed,
            fold_dir / "inner_transforms",
        )
        inner_runtime["outer_fold"] = fold
        inner_runtime["stage"] = "inner"
        search_records = []
        histories = []
        for candidate in LAYER_CANDIDATES:
            method = _method_name(candidate)
            standardized, _, _ = standardize_for_mask(
                inner_features[candidate],
                inner_train_mask,
            )
            config = DeepSetsConfig(
                input_dim=standardized.shape[1],
                contextual=False,
            )
            result = train_family_model(
                inner_rows,
                standardized,
                config,
                fold_training,
                device,
                method,
            )
            search_records.append(
                {
                    "outer_fold": fold,
                    "method_name": method,
                    "layer_candidate": candidate,
                    "feature_dim": standardized.shape[1],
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
            histories.append(history)
            del standardized, result
            gc.collect()
        search = pd.DataFrame(search_records)
        selected = select_inner_candidate(search)
        selection = pd.DataFrame([selected.to_dict()])
        del inner_features
        gc.collect()

        outer_rows = _fold_rows(rows, assignments, fold, True)
        outer_train_mask = outer_rows["split"].eq("train").to_numpy()
        outer_features, outer_runtime = _fit_stage_candidates(
            rows,
            centered_layers,
            outer_train_mask,
            fold_training.seed + 1000,
            fold_dir / "outer_transforms",
        )
        outer_runtime["outer_fold"] = fold
        outer_runtime["stage"] = "outer"
        prediction_parts = []
        evaluation_parts = []
        for record in search.itertuples(index=False):
            candidate = record.layer_candidate
            method = record.method_name
            standardized, mean, scale = standardize_for_mask(
                outer_features[candidate],
                outer_train_mask,
            )
            config = DeepSetsConfig(
                input_dim=standardized.shape[1],
                contextual=False,
            )
            result = train_fixed_epoch_model(
                outer_rows,
                standardized,
                config,
                fold_training,
                int(record.selected_epochs),
                device,
                method,
            )
            predictions, evaluation = predict_families(
                result["model"],
                standardized,
                outer_rows,
                "outer_test",
                device,
                method,
            )
            predictions["outer_fold"] = fold
            evaluation["outer_fold"] = fold
            evaluation["layer_candidate"] = candidate
            evaluation["selected_epochs"] = int(record.selected_epochs)
            prediction_parts.append(predictions)
            evaluation_parts.append(evaluation)
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["method_name"] = method
            history["stage"] = "outer_refit"
            histories.append(history)
            if candidate == selected["layer_candidate"]:
                torch.save(
                    {
                        "state_dict": result["model"].cpu().state_dict(),
                        "model_config": asdict(config),
                        "training_config": asdict(fold_training),
                        "feature_mean": mean,
                        "feature_scale": scale,
                        "selected_epochs": int(record.selected_epochs),
                        "layer_candidate": candidate,
                        "outer_fold": fold,
                        "selection": "inner validation only",
                    },
                    fold_dir / f"{SELECTED_METHOD}.pt",
                )
            del standardized, result
            gc.collect()

        candidate_predictions = pd.concat(
            prediction_parts,
            ignore_index=True,
        )
        candidate_evaluation = pd.concat(
            evaluation_parts,
            ignore_index=True,
        )
        source_method = selected["method_name"]
        selected_predictions = candidate_predictions[
            candidate_predictions["method_name"].eq(source_method)
        ].copy()
        selected_predictions["source_method_name"] = source_method
        selected_predictions["method_name"] = SELECTED_METHOD
        selected_evaluation = candidate_evaluation[
            candidate_evaluation["method_name"].eq(source_method)
        ].copy()
        selected_evaluation["source_method_name"] = source_method
        selected_evaluation["method_name"] = SELECTED_METHOD
        predictions = pd.concat(
            [candidate_predictions, selected_predictions],
            ignore_index=True,
        )
        evaluation = pd.concat(
            [candidate_evaluation, selected_evaluation],
            ignore_index=True,
        )
        history = pd.concat(histories, ignore_index=True, sort=False)
        runtime = pd.concat(
            [inner_runtime, outer_runtime],
            ignore_index=True,
        )
        search.to_csv(fold_dir / "inner_layer_search.csv", index=False)
        selection.to_csv(
            fold_dir / "selected_layer_configuration.csv",
            index=False,
        )
        predictions.to_csv(
            fold_dir / "outer_predictions.csv.gz",
            index=False,
            compression="gzip",
        )
        evaluation.to_csv(fold_dir / "outer_evaluation.csv", index=False)
        history.to_csv(fold_dir / "training_history.csv", index=False)
        runtime.to_csv(fold_dir / "geometry_runtime.csv", index=False)
        for key, value in (
            ("search", search),
            ("selection", selection),
            ("predictions", predictions),
            ("evaluation", evaluation),
            ("history", history),
            ("runtime", runtime),
        ):
            parts[key].append(value)
        del outer_features
        gc.collect()

    combined = {
        key: pd.concat(value, ignore_index=True, sort=False)
        for key, value in parts.items()
    }
    evaluation = combined["evaluation"]
    if evaluation.groupby(["method_name", "FAM"]).size().ne(1).any():
        raise AssertionError("Every multilayer method/family must be unique")
    summary = aggregate_evaluation(evaluation)
    comparisons = pd.DataFrame(
        [
            paired_bootstrap(
                evaluation,
                SELECTED_METHOD,
                _method_name("layer_24"),
                metric=metric,
            )
            for metric in METRIC_NAMES
        ]
    )
    interpretation = {
        "population": "80 fixed original-train families",
        "layers_one_based": list(LAYER_NUMBERS),
        "layer_candidates": list(LAYER_CANDIDATES),
        "single_layer_protocol": (
            "fold-local centered PCA128 plus cosine/Euclidean geometry"
        ),
        "fusion_protocol": (
            "mean pooling before PCA, or concatenation of equal PCA slices"
        ),
        "all_candidate_feature_dimensions": 192,
        "selection": "candidate and epoch count on inner validation only",
        "outer_test_used_for_selection": False,
        "old_validation_or_test_used": False,
    }
    for key, frame in combined.items():
        suffix = "csv.gz" if key == "predictions" else "csv"
        frame.to_csv(
            output_dir / f"nested_cv_{key}.{suffix}",
            index=False,
            compression="gzip" if suffix.endswith(".gz") else None,
        )
    summary.to_csv(
        output_dir / "nested_cv_overall_summary.csv",
        index=False,
    )
    comparisons.to_csv(
        output_dir / "selected_vs_last_layer_comparison.csv",
        index=False,
    )
    (output_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2, default=json_default)
    )
    print(summary.to_string(index=False))
    return {
        **combined,
        "summary": summary,
        "comparisons": comparisons,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-root", type=Path, required=True)
    parser.add_argument("--fold-assignments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--folds", nargs="*", type=int)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    rows = pd.read_csv(args.rows)
    rows = rows[rows["split"].eq("train")].reset_index(drop=True)
    assignment_families = set(
        pd.read_csv(args.fold_assignments)["FAM"]
    )
    rows = rows[rows["FAM"].isin(assignment_families)].reset_index(
        drop=True
    )
    run_multilayer_study(
        rows,
        args.embedding_root,
        args.fold_assignments,
        args.output,
        TrainingConfig(
            max_epochs=args.max_epochs,
            patience=args.patience,
        ),
        args.device,
        None if args.folds is None else tuple(args.folds),
        args.reuse,
    )


if __name__ == "__main__":
    main()
