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
from analysis.distillation import center_embeddings_within_families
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
from analysis.run_sa_multilayer_study import (
    LAYER_CANDIDATES,
    LAYER_NUMBERS,
    _fit_stage_candidates,
)
from analysis.sa_feature_search import select_inner_candidate


EXPECTED_FAMILIES = {
    "train": 180,
    "validation": 60,
    "test": 60,
}
FIXED_TEST_CANDIDATES = (
    "layer_24",
    "concat_last_two_layers",
)
SELECTED_METHOD = "sa_full_layer__validation_selected"
ESMC_BASELINE_METHOD = "ridge_a10_pca_density"


def _validate_rows(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.reset_index(drop=True).copy()
    observed = rows.groupby("split")["FAM"].nunique().to_dict()
    if observed != EXPECTED_FAMILIES:
        raise AssertionError(
            f"Expected split {EXPECTED_FAMILIES}, observed {observed}"
        )
    if not rows.groupby("FAM")["split"].nunique().eq(1).all():
        raise AssertionError("Families cannot cross splits")
    return rows


def _restore_and_refit_rows(
    rows: pd.DataFrame,
    sealed_test_targets: pd.DataFrame,
) -> pd.DataFrame:
    restored = rows.merge(
        sealed_test_targets,
        on=["FAM", "sequence"],
        how="left",
        suffixes=("", "_sealed"),
        validate="one_to_one",
    )
    test_mask = restored["split"].eq("test")
    restored.loc[test_mask, "phylo_weight"] = restored.loc[
        test_mask,
        "phylo_weight_sealed",
    ]
    restored = restored.drop(columns="phylo_weight_sealed")
    if restored.loc[test_mask, "phylo_weight"].isna().any():
        raise AssertionError("Every test target must be restored")
    restored["split"] = np.where(test_mask, "test", "train")
    return restored


def _method(candidate: str) -> str:
    return f"sa_full_layer__{candidate}"


def _selected_copy(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    selected = frame[frame["method_name"].eq(source)].copy()
    if selected.empty:
        raise KeyError(source)
    selected["source_method_name"] = source
    selected["method_name"] = SELECTED_METHOD
    return selected


def run_full_multilayer_study(
    rows: pd.DataFrame,
    embedding_root: str | Path,
    original_result_dir: str | Path,
    output_dir: str | Path,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
) -> dict:
    rows = _validate_rows(rows)
    embedding_root = Path(embedding_root)
    original_result_dir = Path(original_result_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_config = training_config or TrainingConfig(
        max_epochs=80,
        patience=12,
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

    print("Loading four aligned SaAMPLIFY layers for all 300 families")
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

    print("Selecting the layer representation on validation only")
    train_mask = rows["split"].eq("train").to_numpy()
    validation_features, validation_runtime = _fit_stage_candidates(
        rows,
        centered_layers,
        train_mask,
        training_config.seed,
        output_dir / "validation_transforms",
    )
    validation_runtime["stage"] = "validation_selection"
    search_records = []
    history_parts = []
    for candidate in LAYER_CANDIDATES:
        standardized, _, _ = standardize_for_mask(
            validation_features[candidate],
            train_mask,
        )
        model_config = DeepSetsConfig(
            input_dim=standardized.shape[1],
            contextual=False,
        )
        method = _method(candidate)
        result = train_family_model(
            rows,
            standardized,
            model_config,
            training_config,
            device,
            method,
        )
        search_records.append(
            {
                "outer_fold": 0,
                "method_name": method,
                "layer_candidate": candidate,
                "feature_dim": standardized.shape[1],
                "selected_epochs": int(result["best_epoch"]),
                "training_seconds": float(result["training_seconds"]),
                "inner_validation_spearman": float(
                    result["best_validation_spearman"]
                ),
            }
        )
        history = result["history"].copy()
        history["method_name"] = method
        history["stage"] = "validation_selection"
        history_parts.append(history)
        del standardized, result
        gc.collect()
    search = pd.DataFrame(search_records)
    selected = select_inner_candidate(search)
    selection = selected.to_dict()
    frozen = {
        "selection_split": "validation only",
        "selected": selection,
        "fixed_test_controls": list(FIXED_TEST_CANDIDATES),
        "test_targets_present_during_selection": False,
        "test_metrics_read_before_selection": False,
    }
    search.to_csv(output_dir / "validation_layer_search.csv", index=False)
    pd.DataFrame([selection]).to_csv(
        output_dir / "validation_layer_selected.csv",
        index=False,
    )
    (output_dir / "selection_frozen_before_test.json").write_text(
        json.dumps(frozen, indent=2, default=json_default)
    )
    del validation_features
    gc.collect()

    print("Refitting frozen layer configurations on 240 families")
    final_rows = _restore_and_refit_rows(rows, sealed_test_targets)
    final_train_mask = final_rows["split"].eq("train").to_numpy()
    final_features, final_runtime = _fit_stage_candidates(
        final_rows,
        centered_layers,
        final_train_mask,
        training_config.seed + 1000,
        output_dir / "final_transforms",
    )
    final_runtime["stage"] = "final_refit"
    test_candidates = tuple(
        dict.fromkeys(
            (*FIXED_TEST_CANDIDATES, str(selected["layer_candidate"]))
        )
    )
    prediction_parts = []
    evaluation_parts = []
    final_fit_records = []
    for candidate in test_candidates:
        validation_record = search[
            search["layer_candidate"].eq(candidate)
        ].iloc[0]
        standardized, mean, scale = standardize_for_mask(
            final_features[candidate],
            final_train_mask,
        )
        model_config = DeepSetsConfig(
            input_dim=standardized.shape[1],
            contextual=False,
        )
        final_training = replace(
            training_config,
            seed=training_config.seed + 1000,
        )
        method = _method(candidate)
        result = train_fixed_epoch_model(
            final_rows,
            standardized,
            model_config,
            final_training,
            int(validation_record["selected_epochs"]),
            device,
            method,
        )
        predictions, evaluation = predict_families(
            result["model"],
            standardized,
            final_rows,
            "test",
            device,
            method,
        )
        evaluation["layer_candidate"] = candidate
        evaluation["selected_epochs"] = int(
            validation_record["selected_epochs"]
        )
        prediction_parts.append(predictions)
        evaluation_parts.append(evaluation)
        final_fit_records.append(
            {
                "method_name": method,
                "fit_seconds": float(result["training_seconds"]),
                "selected_epochs": int(
                    validation_record["selected_epochs"]
                ),
            }
        )
        history = result["history"].copy()
        history["method_name"] = method
        history["stage"] = "final_refit"
        history_parts.append(history)
        torch.save(
            {
                "state_dict": result["model"].cpu().state_dict(),
                "model_config": asdict(model_config),
                "training_config": asdict(final_training),
                "feature_mean": mean,
                "feature_scale": scale,
                "selected_epochs": int(
                    validation_record["selected_epochs"]
                ),
                "layer_candidate": candidate,
                "fit_families": 240,
                "test_families": 60,
            },
            output_dir / f"{method}.pt",
        )
        del standardized, result
        gc.collect()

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
    selected_source = _method(str(selected["layer_candidate"]))
    predictions = pd.concat(
        [
            candidate_predictions,
            _selected_copy(candidate_predictions, selected_source),
        ],
        ignore_index=True,
        sort=False,
    )
    new_evaluation = pd.concat(
        [
            candidate_evaluation,
            _selected_copy(candidate_evaluation, selected_source),
        ],
        ignore_index=True,
        sort=False,
    )
    if not new_evaluation.groupby("method_name")["FAM"].nunique().eq(60).all():
        raise AssertionError("Every reported method must cover 60 families")

    baseline_evaluation = pd.read_csv(
        original_result_dir / "test_per_family_eval.csv"
    )
    evaluation = pd.concat(
        [new_evaluation, baseline_evaluation],
        ignore_index=True,
        sort=False,
    )
    summary = aggregate_evaluation(evaluation)
    comparisons = pd.DataFrame(
        [
            paired_bootstrap(
                evaluation,
                SELECTED_METHOD,
                baseline,
                metric=metric,
            )
            for baseline in (
                _method("layer_24"),
                _method("concat_last_two_layers"),
                ESMC_BASELINE_METHOD,
            )
            for metric in METRIC_NAMES
        ]
    )
    history = pd.concat(history_parts, ignore_index=True, sort=False)
    runtime = pd.concat(
        [validation_runtime, final_runtime],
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
    runtime.to_csv(output_dir / "geometry_runtime.csv", index=False)
    interpretation = {
        "population": "all 300 fixed families",
        "split": EXPECTED_FAMILIES,
        "selection": "eight candidates and epochs on validation only",
        "refit": "train plus validation, 240 families",
        "final_test": "60 families after selection freeze",
        "layers_one_based": list(LAYER_NUMBERS),
        "all_candidate_feature_dimensions": 192,
        "selected_candidate": str(selected["layer_candidate"]),
        "test_targets_present_during_selection": False,
        "test_metrics_read_before_selection": False,
    }
    (output_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2, default=json_default)
    )
    print(summary.to_string(index=False))
    return {
        "search": search,
        "selection": selection,
        "predictions": predictions,
        "evaluation": evaluation,
        "summary": summary,
        "comparisons": comparisons,
        "history": history,
        "runtime": runtime,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-root", type=Path, required=True)
    parser.add_argument("--original-result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()
    run_full_multilayer_study(
        pd.read_csv(args.rows),
        args.embedding_root,
        args.original_result_dir,
        args.output,
        TrainingConfig(
            seed=42,
            max_epochs=args.max_epochs,
            patience=args.patience,
            learning_rate=8e-4,
            weight_decay=2e-4,
            family_batch_size=8,
        ),
        args.device,
    )


if __name__ == "__main__":
    main()
