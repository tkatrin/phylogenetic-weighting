from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

from analysis.evaluate_mafft_end_to_end_quality import (
    BALANCING_METRICS,
    MAFFT_CLUSTERING,
    MAFFT_HENIKOFF,
    MODEL,
)
from analysis.phylo_local import json_default


RUNTIME_METHODS = {
    MODEL: "sa_end_to_end_seconds",
    MAFFT_HENIKOFF: "henikoff_end_to_end_seconds",
    MAFFT_CLUSTERING: "clustering_end_to_end_seconds",
}
ROUTER_FEATURES = (
    "log_family_size",
    "log_raw_residues",
    "log_median_length",
    "log_max_length",
)


def family_runtime_medians(runtime: pd.DataFrame, expected_repeats: int = 3) -> pd.DataFrame:
    required = {
        "FAM",
        "repeat",
        "ANO",
        "raw_residues",
        "raw_length_median",
        "raw_length_max",
        "mafft_auto_strategy",
        *RUNTIME_METHODS.values(),
    }
    missing = required - set(runtime)
    if missing:
        raise ValueError(f"Missing runtime columns: {sorted(missing)}")
    counts = runtime.groupby("FAM")["repeat"].nunique()
    if not counts.eq(expected_repeats).all():
        raise AssertionError("Every family must have every repeat")
    if runtime[["FAM", "repeat"]].duplicated().any():
        raise AssertionError("Family-repeat rows must be unique")
    metadata_columns = [
        "ANO",
        "raw_residues",
        "raw_length_median",
        "raw_length_max",
        "mafft_auto_strategy",
    ]
    metadata = runtime.groupby("FAM", sort=False)[metadata_columns].first()
    medians = runtime.groupby("FAM", sort=False)[
        list(RUNTIME_METHODS.values())
    ].median()
    return metadata.join(medians).reset_index()


def order_effect_summary(runtime: pd.DataFrame) -> pd.DataFrame:
    """Summarize runtime after normalizing out each family's typical cost."""
    if "pipeline_order" not in runtime:
        raise ValueError("Runtime is missing pipeline_order")
    rows = []
    for method, column in RUNTIME_METHODS.items():
        family_median = runtime.groupby("FAM")[column].transform("median")
        normalized = runtime[column] / family_median
        if method == MODEL:
            ran_first = runtime["pipeline_order"].str.startswith("sa_amplify")
        else:
            ran_first = runtime["pipeline_order"].str.startswith("mafft")
        for first, index in ran_first.groupby(ran_first).groups.items():
            values = normalized.loc[index]
            rows.append(
                {
                    "method_name": method,
                    "ran_first": bool(first),
                    "n_runs": len(values),
                    "mean_runtime_over_family_median": float(values.mean()),
                    "median_runtime_over_family_median": float(values.median()),
                }
            )
    return pd.DataFrame(rows)


def hierarchical_paired_total_ci(
    runtime: pd.DataFrame,
    first_column: str,
    second_column: str,
    *,
    seed: int = 20260819,
    n_resamples: int = 20_000,
    batch_size: int = 500,
) -> tuple[float, float, float]:
    """Bootstrap families and paired repeats for a total-time difference."""
    first = runtime.pivot(index="FAM", columns="repeat", values=first_column)
    second = runtime.pivot(index="FAM", columns="repeat", values=second_column)
    if not first.index.equals(second.index) or first.isna().any().any():
        raise ValueError("Runtime pivots are incomplete or unpaired")
    if second.isna().any().any() or first.shape[1] < 2:
        raise ValueError("At least two complete paired repeats are required")
    first_values = first.to_numpy(dtype=float)
    second_values = second.to_numpy(dtype=float)
    estimate = float(
        np.median(first_values, axis=1).sum()
        - np.median(second_values, axis=1).sum()
    )
    n_families, n_repeats = first_values.shape
    rng = np.random.default_rng(seed)
    totals = np.empty(n_resamples, dtype=float)
    for start in range(0, n_resamples, batch_size):
        stop = min(start + batch_size, n_resamples)
        size = stop - start
        family_indices = rng.integers(
            0, n_families, size=(size, n_families)
        )
        repeat_indices = rng.integers(
            0,
            n_repeats,
            size=(size, n_families, n_repeats),
        )
        selected_first = first_values[family_indices[:, :, None], repeat_indices]
        selected_second = second_values[
            family_indices[:, :, None], repeat_indices
        ]
        totals[start:stop] = (
            np.median(selected_first, axis=2).sum(axis=1)
            - np.median(selected_second, axis=2).sum(axis=1)
        )
    low, high = np.quantile(totals, [0.025, 0.975])
    return estimate, float(low), float(high)


def _router_design(families: pd.DataFrame) -> pd.DataFrame:
    design = pd.DataFrame(
        {
            "log_family_size": np.log1p(families["ANO"]),
            "log_raw_residues": np.log1p(families["raw_residues"]),
            "log_median_length": np.log1p(families["raw_length_median"]),
            "log_max_length": np.log1p(families["raw_length_max"]),
        }
    )
    strategy = pd.get_dummies(
        families["mafft_auto_strategy"],
        prefix="strategy",
        dtype=float,
    )
    return pd.concat([design, strategy], axis=1)


def out_of_fold_router(
    families: pd.DataFrame,
    classical_method: str,
    *,
    seed: int = 20260819,
    n_splits: int = 5,
) -> pd.DataFrame:
    if classical_method not in {MAFFT_HENIKOFF, MAFFT_CLUSTERING}:
        raise ValueError("Router baseline must be Henikoff or clustering")
    classical_column = RUNTIME_METHODS[classical_method]
    design = _router_design(families)
    target = np.log(
        families[RUNTIME_METHODS[MODEL]].to_numpy(dtype=float)
        / families[classical_column].to_numpy(dtype=float)
    )
    prediction = np.empty(len(families), dtype=float)
    folds = np.empty(len(families), dtype=int)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train_index, validation_index) in enumerate(splitter.split(design)):
        model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            loss="huber",
            random_state=seed + fold,
        )
        model.fit(design.iloc[train_index], target[train_index])
        prediction[validation_index] = model.predict(design.iloc[validation_index])
        folds[validation_index] = fold
    result = families.copy()
    result["router_baseline"] = classical_method
    result["fold"] = folds
    result["observed_log_sa_over_classical"] = target
    result["predicted_log_sa_over_classical"] = prediction
    result["router_choose_sa"] = prediction < 0.0
    result["router_seconds"] = np.where(
        result["router_choose_sa"],
        result[RUNTIME_METHODS[MODEL]],
        result[classical_column],
    )
    result["oracle_seconds"] = np.minimum(
        result[RUNTIME_METHODS[MODEL]],
        result[classical_column],
    )
    return result


def summarize_router(
    decisions: pd.DataFrame,
    metrics: pd.DataFrame,
) -> dict[str, object]:
    baseline = str(decisions["router_baseline"].iloc[0])
    metric_lookup = metrics.set_index(["method_name", "FAM"])
    routed_quality = {}
    model_quality = {}
    relative_degradation = {}
    for metric in (*BALANCING_METRICS, "phylogenetic_z2"):
        model_values = metric_lookup.loc[MODEL, metric]
        baseline_values = metric_lookup.loc[baseline, metric]
        values = np.asarray(
            [
                model_values.loc[row.FAM]
                if row.router_choose_sa
                else baseline_values.loc[row.FAM]
                for row in decisions.itertuples(index=False)
            ],
            dtype=float,
        )
        routed_quality[metric] = float(values.mean())
        model_quality[metric] = float(model_values.loc[decisions["FAM"]].mean())
        relative_degradation[metric] = float(
            100 * (routed_quality[metric] / model_quality[metric] - 1)
        )
    model_total = float(decisions[RUNTIME_METHODS[MODEL]].sum())
    baseline_total = float(decisions[RUNTIME_METHODS[baseline]].sum())
    router_total = float(decisions["router_seconds"].sum())
    best_always = min(model_total, baseline_total)
    speedup = 100 * (1 - router_total / best_always)
    quality_ok = all(
        relative_degradation[metric] <= 2.0 for metric in BALANCING_METRICS
    )
    return {
        "baseline": baseline,
        "families": len(decisions),
        "router_sa_choices": int(decisions["router_choose_sa"].sum()),
        "router_classical_choices": int((~decisions["router_choose_sa"]).sum()),
        "model_total_seconds": model_total,
        "classical_total_seconds": baseline_total,
        "router_total_seconds": router_total,
        "oracle_total_seconds": float(decisions["oracle_seconds"].sum()),
        "router_speedup_vs_best_always_percent": speedup,
        "routed_quality": routed_quality,
        "model_quality": model_quality,
        "relative_quality_degradation_percent": relative_degradation,
        "speed_success_15_percent": speedup >= 15.0,
        "quality_success_2_percent_each_primary": quality_ok,
        "joint_success": speedup >= 15.0 and quality_ok,
    }


def analyze_interleaved_speed(
    runtime_path: str | Path,
    metrics_path: str | Path,
    output_dir: str | Path,
    *,
    expected_repeats: int = 3,
    seed: int = 20260819,
) -> dict[str, object]:
    runtime = pd.read_csv(runtime_path)
    metrics = pd.read_csv(metrics_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    families = family_runtime_medians(runtime, expected_repeats)
    families.to_csv(output_dir / "family_runtime_medians.csv", index=False)

    repeat_totals = (
        runtime.groupby("repeat", sort=True)[list(RUNTIME_METHODS.values())]
        .sum()
        .reset_index()
    )
    repeat_totals.to_csv(output_dir / "repeat_totals.csv", index=False)
    order_effect_summary(runtime).to_csv(
        output_dir / "pipeline_order_effect.csv", index=False
    )
    comparison_rows = []
    for offset, (method, column) in enumerate(RUNTIME_METHODS.items()):
        if method == MODEL:
            continue
        estimate, low, high = hierarchical_paired_total_ci(
            runtime,
            RUNTIME_METHODS[MODEL],
            column,
            seed=seed + offset,
        )
        comparison_rows.append(
            {
                "first": MODEL,
                "second": method,
                "first_minus_second_total_seconds": estimate,
                "ci_2.5": low,
                "ci_97.5": high,
                "interpretation": "negative favours SaAMPLIFY",
            }
        )
    pd.DataFrame(comparison_rows).to_csv(
        output_dir / "hierarchical_runtime_comparisons.csv", index=False
    )

    router_summaries = []
    decision_parts = []
    for offset, baseline in enumerate((MAFFT_HENIKOFF, MAFFT_CLUSTERING)):
        decisions = out_of_fold_router(
            families,
            baseline,
            seed=seed + offset,
        )
        decision_parts.append(decisions)
        router_summaries.append(summarize_router(decisions, metrics))
    pd.concat(decision_parts, ignore_index=True).to_csv(
        output_dir / "router_oof_decisions.csv", index=False
    )
    summary = {
        "families": len(families),
        "repeats": expected_repeats,
        "primary_runtime_estimator": "sum of within-family medians",
        "method_total_seconds": {
            method: float(families[column].sum())
            for method, column in RUNTIME_METHODS.items()
        },
        "router": router_summaries,
        "quality_metrics_source": str(metrics_path),
        "router_is_out_of_fold": True,
        "router_is_fresh_external_confirmation": False,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=json_default)
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze repeated interleaved runtimes and an OOF cost router"
    )
    parser.add_argument("--runtime-path", type=Path, required=True)
    parser.add_argument("--metrics-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260819)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = analyze_interleaved_speed(
        args.runtime_path,
        args.metrics_path,
        args.output_dir,
        expected_repeats=args.expected_repeats,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default))


if __name__ == "__main__":
    main()
