from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.benchmark_panther_alignment_scaling import (
    classical_prediction_artifact_complete,
)
from analysis.evaluate_panther_fresh_holdout import (
    ERROR_METRICS,
    _validate_reused_predictions,
    validate_fresh_holdout,
)
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import gsc94_weights, json_default, paired_bootstrap, prepare_tree
from analysis.phylogenetic_weight_metrics import evaluate_phylogenetic_family
from analysis.run_panther_external_study import (
    UNIFORM,
    _aggregate,
    _size_strata,
    _stratified_summary,
)
from analysis.summarize_alignment_rule_confirmation import paired_total_ci


MODEL = "sa_multiscale_density__panther_development800__seed_ensemble"
MAFFT_HENIKOFF = "mafft_henikoff_end_to_end"
MAFFT_CLUSTERING = "mafft_frozen_clustering_end_to_end"
CLASSICAL_METHODS = (MAFFT_HENIKOFF, MAFFT_CLUSTERING)
BALANCING_METRICS = (
    "representation_weighted_rmse",
    "quantile_balanced_mae",
    "log_neff_error",
)


def paired_runtime_comparisons(
    runtime: pd.DataFrame,
    *,
    model_method: str = MODEL,
    seed: int = 20260818,
    n_resamples: int = 20_000,
) -> pd.DataFrame:
    """Compare complete pipeline times with a paired family bootstrap.

    The reported difference is SaAMPLIFY minus the classical pipeline, so a
    negative value favours SaAMPLIFY and a positive value favours classical.
    """
    required = {
        "FAM",
        "sa_end_to_end_seconds",
        "henikoff_end_to_end_seconds",
        "clustering_end_to_end_seconds",
    }
    missing = required - set(runtime)
    if missing:
        raise ValueError(f"Missing runtime columns: {sorted(missing)}")
    if runtime["FAM"].duplicated().any() or runtime.empty:
        raise ValueError("Runtime must contain one row per family")

    comparisons = (
        (MAFFT_HENIKOFF, "henikoff_end_to_end_seconds"),
        (MAFFT_CLUSTERING, "clustering_end_to_end_seconds"),
    )
    rows = []
    model = runtime["sa_end_to_end_seconds"].to_numpy(dtype=float)
    for offset, (method, column) in enumerate(comparisons):
        classical = runtime[column].to_numpy(dtype=float)
        if not np.isfinite(np.concatenate([model, classical])).all():
            raise ValueError("Runtime contains non-finite values")
        estimate, low, high = paired_total_ci(
            model,
            classical,
            seed=seed + offset,
            n_resamples=n_resamples,
        )
        rows.append(
            {
                "first": model_method,
                "second": method,
                "n_families": len(runtime),
                "first_total_seconds": float(model.sum()),
                "second_total_seconds": float(classical.sum()),
                "first_minus_second_total_seconds": estimate,
                "ci_2.5": low,
                "ci_97.5": high,
                "first_faster_family_rate": float((model < classical).mean()),
                "interpretation": (
                    "negative first_minus_second_total_seconds favours SaAMPLIFY"
                ),
            }
        )
    return pd.DataFrame(rows)


def confirmation_criterion(
    metrics_summary: pd.DataFrame,
    runtime_summary: pd.DataFrame,
    model_method: str = MODEL,
    z2_tolerance: float = 1.05,
) -> dict[str, object]:
    metric_lookup = metrics_summary.set_index(["method_name", "metric"])["mean"]
    runtime_lookup = runtime_summary.set_index("method_name")["total_seconds"]

    balancing_checks = {}
    for metric in BALANCING_METRICS:
        model_value = float(metric_lookup.loc[(model_method, metric)])
        classical_values = {
            method: float(metric_lookup.loc[(method, metric)])
            for method in CLASSICAL_METHODS
        }
        balancing_checks[metric] = {
            "model": model_value,
            "classical": classical_values,
            "model_lower_than_both": all(
                model_value < value for value in classical_values.values()
            ),
        }

    model_z2 = float(metric_lookup.loc[(model_method, "phylogenetic_z2")])
    classical_z2 = {
        method: float(metric_lookup.loc[(method, "phylogenetic_z2")])
        for method in CLASSICAL_METHODS
    }
    best_classical_z2 = min(classical_z2.values())
    z2_check = model_z2 <= z2_tolerance * best_classical_z2

    model_seconds = float(runtime_lookup.loc[model_method])
    classical_seconds = {
        method: float(runtime_lookup.loc[method]) for method in CLASSICAL_METHODS
    }
    speed_check = all(model_seconds < value for value in classical_seconds.values())
    quality_check = all(
        item["model_lower_than_both"] for item in balancing_checks.values()
    ) and z2_check
    return {
        "balancing_checks": balancing_checks,
        "z2": {
            "model": model_z2,
            "classical": classical_z2,
            "best_classical": best_classical_z2,
            "tolerance_multiplier": z2_tolerance,
            "model_within_tolerance": z2_check,
        },
        "runtime": {
            "model": model_seconds,
            "classical": classical_seconds,
            "model_faster_than_both": speed_check,
        },
        "quality_success": quality_check,
        "speed_success": speed_check,
        "joint_success": quality_check and speed_check,
    }


def evaluate_mafft_end_to_end_quality(
    dataset_dir: str | Path,
    runtime_path: str | Path,
    classical_prediction_dir: str | Path,
    model_predictions_path: str | Path,
    output_dir: str | Path,
    *,
    model_method: str = MODEL,
    seed: int = 20260818,
    expected_families: int = 200,
    minimum_sampling_rank: int = 1474,
    z2_tolerance: float = 1.05,
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    classical_prediction_dir = Path(classical_prediction_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(dataset_dir / "family_manifest.csv").sort_values(
        "sampling_rank"
    )
    split = pd.read_csv(dataset_dir / "family_split.csv")
    validate_fresh_holdout(
        manifest,
        split,
        expected_families=expected_families,
        minimum_sampling_rank=minimum_sampling_rank,
    )
    manifest["size_stratum"] = _size_strata(manifest)
    metadata = manifest.set_index("FAM").to_dict("index")

    runtime = pd.read_csv(runtime_path)
    if len(runtime) != expected_families or runtime["FAM"].nunique() != expected_families:
        raise AssertionError("Runtime must contain every confirmation family exactly once")
    if set(runtime["FAM"]) != set(manifest["FAM"]):
        raise AssertionError("Runtime and confirmation manifest families differ")
    runtime_by_family = runtime.set_index("FAM")

    model_predictions = pd.read_csv(model_predictions_path)
    _validate_reused_predictions(
        model_predictions,
        manifest,
        dataset_dir,
        model_method,
    )
    model_by_family = {
        family_id: group.set_index("sequence")["prediction_weight"]
        for family_id, group in model_predictions.groupby("FAM", sort=False)
    }

    metric_rows = []
    prediction_rows = []
    for position, family_id in enumerate(manifest["FAM"], start=1):
        family = load_panther_family(dataset_dir / "families", family_id)
        names = list(family["ASQ"])
        n = len(names)
        runtime_row = runtime_by_family.loc[family_id]
        expected_hash = str(runtime_row["mafft_alignment_sha256"])
        artifact_path = classical_prediction_dir / f"{family_id}.csv.gz"
        if not classical_prediction_artifact_complete(
            artifact_path,
            n,
            expected_hash,
        ):
            raise AssertionError(f"Invalid classical prediction artifact: {family_id}")
        classical = pd.read_csv(artifact_path)
        artifact_names = classical["sequence"].astype(str).tolist()
        if artifact_names != names:
            raise AssertionError(f"MAFFT prediction order differs for {family_id}")

        target_map = gsc94_weights(family["APH"], "as_is", n)
        target = np.asarray([target_map[name] for name in names], dtype=np.float64)
        model = model_by_family[family_id].loc[names].to_numpy(dtype=float)
        predictions = {
            model_method: model,
            MAFFT_HENIKOFF: classical["henikoff_weight"].to_numpy(dtype=float),
            MAFFT_CLUSTERING: classical["clustering_weight"].to_numpy(dtype=float),
            UNIFORM: np.ones(n, dtype=np.float64),
        }
        tree = prepare_tree(family["APH"], "as_is")
        family_meta = metadata[family_id]
        for method, prediction in predictions.items():
            values = evaluate_phylogenetic_family(tree, names, target, prediction)
            metric_rows.append(
                {
                    "method_name": method,
                    "FAM": family_id,
                    "ANO": n,
                    "split": "end_to_end_confirmation",
                    "size_stratum": family_meta["size_stratum"],
                    "sampling_rank": int(family_meta["sampling_rank"]),
                    "exact_sequence_overlap_count": int(
                        family_meta["exact_sequence_overlap_count"]
                    ),
                    **values,
                }
            )
            prediction_rows.extend(
                {
                    "method_name": method,
                    "FAM": family_id,
                    "ANO": n,
                    "sequence": name,
                    "phylo_weight": float(target[index]),
                    "prediction_weight": float(prediction[index]),
                    "mafft_alignment_sha256": (
                        expected_hash if method in CLASSICAL_METHODS else None
                    ),
                }
                for index, name in enumerate(names)
            )
        if position % 20 == 0 or position == len(manifest):
            print(
                f"MAFFT end-to-end quality: {position}/{len(manifest)} families",
                flush=True,
            )

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    metrics_summary = _aggregate(metrics, seed)
    runtime_summary = pd.DataFrame(
        [
            {
                "method_name": model_method,
                "total_seconds": float(runtime["sa_end_to_end_seconds"].sum()),
                "time_definition": "SaAMPLIFY embeddings + frozen five-seed head",
            },
            {
                "method_name": MAFFT_HENIKOFF,
                "total_seconds": float(runtime["henikoff_end_to_end_seconds"].sum()),
                "time_definition": "MAFFT + parse + encode + Henikoff weights",
            },
            {
                "method_name": MAFFT_CLUSTERING,
                "total_seconds": float(runtime["clustering_end_to_end_seconds"].sum()),
                "time_definition": "MAFFT + parse + encode + frozen clustering weights",
            },
        ]
    )
    runtime_comparisons = paired_runtime_comparisons(
        runtime,
        model_method=model_method,
        seed=seed,
    )

    comparison_rows = []
    for baseline in CLASSICAL_METHODS:
        for metric in ERROR_METRICS:
            comparison = paired_bootstrap(
                metrics,
                baseline,
                model_method,
                metric,
                n_boot=20_000,
                seed=seed,
            )
            comparison["interpretation"] = "positive mean_delta favors SaAMPLIFY"
            comparison_rows.append(comparison)
    comparisons = pd.DataFrame(comparison_rows)
    criterion = confirmation_criterion(
        metrics_summary,
        runtime_summary,
        model_method,
        z2_tolerance,
    )

    metrics.to_csv(output_dir / "metrics_per_family.csv", index=False)
    metrics_summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    _stratified_summary(metrics).to_csv(
        output_dir / "metrics_by_size_stratum.csv", index=False
    )
    comparisons.to_csv(output_dir / "paired_error_comparisons.csv", index=False)
    runtime_summary.to_csv(output_dir / "runtime_summary.csv", index=False)
    runtime_comparisons.to_csv(
        output_dir / "paired_runtime_comparisons.csv", index=False
    )
    predictions.to_csv(
        output_dir / "target_and_end_to_end_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    (output_dir / "confirmation_criterion.json").write_text(
        json.dumps(criterion, indent=2, ensure_ascii=False, default=json_default)
    )
    protocol = {
        "dataset": "PANTHER v19 alignment-rule confirmation holdout",
        "families": expected_families,
        "sequences": int(manifest["ANO"].sum()),
        "sampling_rank_min": int(manifest["sampling_rank"].min()),
        "sampling_rank_max": int(manifest["sampling_rank"].max()),
        "exact_sequence_overlap_count": int(
            manifest["exact_sequence_overlap_count"].sum()
        ),
        "classical_weights_source": (
            "the exact newly constructed MAFFT alignment whose wall-clock is in runtime_by_family"
        ),
        "classical_alignment_hash_verified_per_family": True,
        "classical_hyperparameter_tuning_on_confirmation": False,
        "model_predictions_source": str(model_predictions_path),
        "target_used_for_inference": False,
        "time_includes": {
            MAFFT_HENIKOFF: "alignment + parsing + encoding + Henikoff weights",
            MAFFT_CLUSTERING: "alignment + parsing + encoding + frozen clustering weights",
            model_method: "SaAMPLIFY embedding compute + frozen five-seed head",
        },
        "artifact_io_in_pipeline_time": False,
        "training_and_download_time_included": False,
        "runtime_measurement_schedule": (
            "SaAMPLIFY and MAFFT were measured in separate sequential runs, not interleaved"
        ),
        "joint_confirmation_rule": (
            "SaAMPLIFY lower than both classical methods on representation-weighted RMSE, "
            "quantile-balanced MAE, log-Neff error and total runtime; Z2 no more than "
            f"{z2_tolerance:.2f} times the best classical Z2"
        ),
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False, default=json_default)
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate weights saved from the same timed MAFFT run"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--runtime-path", type=Path, required=True)
    parser.add_argument("--classical-prediction-dir", type=Path, required=True)
    parser.add_argument("--model-predictions-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-method", default=MODEL)
    parser.add_argument("--seed", type=int, default=20260818)
    parser.add_argument("--expected-families", type=int, default=200)
    parser.add_argument("--minimum-sampling-rank", type=int, default=1474)
    parser.add_argument("--z2-tolerance", type=float, default=1.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_mafft_end_to_end_quality(
        args.dataset_dir,
        args.runtime_path,
        args.classical_prediction_dir,
        args.model_predictions_path,
        args.output_dir,
        model_method=args.model_method,
        seed=args.seed,
        expected_families=args.expected_families,
        minimum_sampling_rank=args.minimum_sampling_rank,
        z2_tolerance=args.z2_tolerance,
    )
    print(
        metrics.groupby("method_name")[list(BALANCING_METRICS) + ["phylogenetic_z2"]]
        .mean()
        .sort_values("representation_weighted_rmse")
    )


if __name__ == "__main__":
    main()
