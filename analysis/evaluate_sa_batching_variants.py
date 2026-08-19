from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.benchmark_sa_batching_variants import (
    BUDGETED,
    EXACT,
    aggregate_variant_runtime,
)
from analysis.evaluate_mafft_end_to_end_quality import (
    BALANCING_METRICS,
    MAFFT_CLUSTERING,
    MAFFT_HENIKOFF,
    MODEL,
)
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import gsc94_weights, json_default, paired_bootstrap, prepare_tree
from analysis.phylogenetic_weight_metrics import evaluate_phylogenetic_family
from analysis.run_panther_external_study import _aggregate, _size_strata, _stratified_summary


def budget_coverage_summary(predictions: pd.DataFrame) -> dict[str, float | int]:
    """Describe how much sequence content the two-window budget removes."""
    required = {"variant", "FAM", "raw_residues", "embedded_residues"}
    missing = required - set(predictions)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    budgeted = predictions[predictions["variant"].eq(BUDGETED)].copy()
    if budgeted.empty:
        raise ValueError("Budgeted predictions are required")
    affected = budgeted["embedded_residues"].lt(budgeted["raw_residues"])
    raw_residues = int(budgeted["raw_residues"].sum())
    embedded_residues = int(budgeted["embedded_residues"].sum())
    return {
        "sequences": int(len(budgeted)),
        "families": int(budgeted["FAM"].nunique()),
        "affected_sequences": int(affected.sum()),
        "affected_sequence_percent": 100.0 * float(affected.mean()),
        "affected_families": int(budgeted.loc[affected, "FAM"].nunique()),
        "raw_residues": raw_residues,
        "embedded_residues": embedded_residues,
        "removed_residues": raw_residues - embedded_residues,
        "removed_residue_percent": 100.0
        * (1.0 - embedded_residues / raw_residues),
        "maximum_raw_sequence_length": int(budgeted["raw_residues"].max()),
    }


def optimization_criterion(
    metrics_summary: pd.DataFrame,
    variant_runtime_summary: pd.DataFrame,
    family_runtime_medians: pd.DataFrame,
    *,
    minimum_speedup_percent: float = 15.0,
    maximum_quality_degradation_percent: float = 2.0,
) -> dict[str, object]:
    metric_lookup = metrics_summary.set_index(["method_name", "metric"])["mean"]
    variant_time = variant_runtime_summary.set_index("variant")[
        "sum_cohort_median_seconds"
    ]
    classical_times = {
        MAFFT_HENIKOFF: float(
            family_runtime_medians["henikoff_end_to_end_seconds"].sum()
        ),
        MAFFT_CLUSTERING: float(
            family_runtime_medians["clustering_end_to_end_seconds"].sum()
        ),
    }
    best_classical = min(classical_times.values())
    variants = {}
    for variant in (EXACT, BUDGETED):
        quality = {}
        for metric in BALANCING_METRICS:
            model_value = float(metric_lookup.loc[(MODEL, metric)])
            variant_value = float(metric_lookup.loc[(variant, metric)])
            degradation = 100 * (variant_value / model_value - 1)
            quality[metric] = {
                "model": model_value,
                "variant": variant_value,
                "relative_degradation_percent": degradation,
                "within_tolerance": degradation
                <= maximum_quality_degradation_percent,
            }
        seconds = float(variant_time.loc[variant])
        speedup = 100 * (1 - seconds / best_classical)
        quality_success = all(item["within_tolerance"] for item in quality.values())
        variants[variant] = {
            "total_seconds": seconds,
            "speedup_vs_best_classical_percent": speedup,
            "quality": quality,
            "speed_success": speedup >= minimum_speedup_percent,
            "quality_success": quality_success,
            "joint_success": speedup >= minimum_speedup_percent and quality_success,
        }
    return {
        "classical_total_seconds": classical_times,
        "best_classical_total_seconds": best_classical,
        "minimum_speedup_percent": minimum_speedup_percent,
        "maximum_quality_degradation_percent": maximum_quality_degradation_percent,
        "variants": variants,
    }


def evaluate_sa_batching_variants(
    dataset_dir: str | Path,
    predictions_path: str | Path,
    baseline_metrics_path: str | Path,
    variant_runtime_path: str | Path,
    family_runtime_medians_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 20260819,
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv").sort_values(
        "sampling_rank"
    )
    manifest["size_stratum"] = _size_strata(manifest)
    metadata = manifest.set_index("FAM").to_dict("index")
    predictions = pd.read_csv(predictions_path)
    expected = len(manifest) * 2
    counts = predictions.groupby(["variant", "FAM"]).size()
    if len(counts) != expected or set(predictions["variant"]) != {EXACT, BUDGETED}:
        raise AssertionError("Predictions must contain both variants for every family")
    if predictions[["variant", "FAM", "sequence"]].duplicated().any():
        raise AssertionError("Variant predictions contain duplicate sequences")

    metric_rows = []
    for family_id in manifest["FAM"]:
        family = load_panther_family(dataset_dir / "families", family_id)
        names = list(family["RAW"])
        target_map = gsc94_weights(family["APH"], "as_is", len(names))
        target = np.asarray([target_map[name] for name in names], dtype=float)
        tree = prepare_tree(family["APH"], "as_is")
        for variant in (EXACT, BUDGETED):
            group = predictions[
                predictions["variant"].eq(variant)
                & predictions["FAM"].eq(family_id)
            ].set_index("sequence")
            if set(group.index) != set(names):
                raise AssertionError(f"Prediction names differ for {family_id}")
            prediction = group.loc[names, "prediction_weight"].to_numpy(dtype=float)
            if not np.allclose(prediction.sum(), len(names), atol=1e-5):
                raise AssertionError(f"Predictions are not normalized for {family_id}")
            values = evaluate_phylogenetic_family(tree, names, target, prediction)
            metric_rows.append(
                {
                    "method_name": variant,
                    "FAM": family_id,
                    "ANO": len(names),
                    "size_stratum": metadata[family_id]["size_stratum"],
                    **values,
                }
            )
    variant_metrics = pd.DataFrame(metric_rows)
    baseline_metrics = pd.read_csv(baseline_metrics_path)
    combined = pd.concat([baseline_metrics, variant_metrics], ignore_index=True)
    metrics_summary = _aggregate(combined, seed)
    comparisons = []
    for variant in (EXACT, BUDGETED):
        for metric in (*BALANCING_METRICS, "phylogenetic_z2"):
            comparison = paired_bootstrap(
                combined,
                variant,
                MODEL,
                metric,
                n_boot=20_000,
                seed=seed,
            )
            comparison["interpretation"] = "positive mean_delta means variant is worse"
            comparisons.append(comparison)

    variant_runtime = pd.read_csv(variant_runtime_path)
    runtime_summary = aggregate_variant_runtime(variant_runtime)
    family_runtime = pd.read_csv(family_runtime_medians_path)
    criterion = optimization_criterion(
        metrics_summary,
        runtime_summary,
        family_runtime,
    )
    variant_metrics.to_csv(output_dir / "metrics_per_family.csv", index=False)
    metrics_summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    _stratified_summary(variant_metrics).to_csv(
        output_dir / "metrics_by_size_stratum.csv", index=False
    )
    pd.DataFrame(comparisons).to_csv(
        output_dir / "paired_quality_comparisons.csv", index=False
    )
    runtime_summary.to_csv(output_dir / "variant_runtime_summary.csv", index=False)
    (output_dir / "optimization_criterion.json").write_text(
        json.dumps(criterion, indent=2, ensure_ascii=False, default=json_default)
    )
    (output_dir / "budget_coverage_summary.json").write_text(
        json.dumps(
            budget_coverage_summary(predictions),
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )
    )
    return variant_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate exact and budgeted SaAMPLIFY batching variants"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--predictions-path", type=Path, required=True)
    parser.add_argument("--baseline-metrics-path", type=Path, required=True)
    parser.add_argument("--variant-runtime-path", type=Path, required=True)
    parser.add_argument("--family-runtime-medians-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260819)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_sa_batching_variants(
        args.dataset_dir,
        args.predictions_path,
        args.baseline_metrics_path,
        args.variant_runtime_path,
        args.family_runtime_medians_path,
        args.output_dir,
        seed=args.seed,
    )
    print(
        metrics.groupby("method_name")[
            [*BALANCING_METRICS, "phylogenetic_z2"]
        ].mean()
    )


if __name__ == "__main__":
    main()
