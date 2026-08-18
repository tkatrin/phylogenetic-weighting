from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.phylo_local import (
    bootstrap_mean_ci,
    gsc94_weights,
    json_default,
    paired_bootstrap,
    parse_pandit_families,
    prepare_tree,
)
from analysis.phylogenetic_weight_metrics import (
    REBALANCING_METRIC_NAMES,
    evaluate_phylogenetic_family,
    evaluate_phylogenetic_predictions,
)


UNIFORM = "uniform_weights"
CURRENT_GRAPH = "current_graph__seed_ensemble"
CALIBRATED_GRAPH = "current_graph_power_calibrated__seed_ensemble"
WEIGHT_FIRST_RESIDUAL = "residue_residual_weight_first__seed_ensemble"
ADAPTIVE_KERNEL = "sa_adaptive_kernel_tree__seed_ensemble"
MULTISCALE_HIERARCHY = (
    "sa_multiscale_hierarchy_knn_tree__seed_ensemble"
)
CLUSTERING_BEST = "clustering_best_nested_tree_wasserstein"
CLUSTERING_COMPONENTS = "clustering_components_nested_tree_wasserstein"
CLUSTERING_ORACLE = "clustering_oracle_per_family"

HONEST_METHODS = (
    CURRENT_GRAPH,
    CALIBRATED_GRAPH,
    WEIGHT_FIRST_RESIDUAL,
    ADAPTIVE_KERNEL,
    MULTISCALE_HIERARCHY,
    CLUSTERING_BEST,
    CLUSTERING_COMPONENTS,
)
ALL_METHODS = (UNIFORM, *HONEST_METHODS, CLUSTERING_ORACLE)


def _read_expected_methods(
    path: str | Path,
    expected_methods: tuple[str, ...],
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    observed = set(frame["method_name"])
    if observed != set(expected_methods):
        raise AssertionError(
            f"Unexpected methods in {path}: {sorted(observed)}"
        )
    return frame


def _uniform_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    first_method = predictions["method_name"].iloc[0]
    uniform = predictions[
        predictions["method_name"].eq(first_method)
    ].copy()
    uniform["prediction_weight"] = 1.0
    uniform["zero_probability"] = np.nan
    uniform["method_name"] = UNIFORM
    return uniform


def _verify_aligned_predictions(predictions: pd.DataFrame) -> None:
    key = ["FAM", "sequence"]
    reference = (
        predictions[predictions["method_name"].eq(HONEST_METHODS[0])]
        [key + ["ANO", "phylo_weight"]]
        .sort_values(key)
        .reset_index(drop=True)
    )
    for method, group in predictions.groupby("method_name", sort=False):
        observed = (
            group[key + ["ANO", "phylo_weight"]]
            .sort_values(key)
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            reference,
            observed,
            check_dtype=False,
            atol=1e-10,
            obj=f"aligned predictions for {method}",
        )


def _aggregate(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in evaluation.groupby("method_name", sort=False):
        for metric in REBALANCING_METRIC_NAMES:
            values = group[metric].dropna().to_numpy(dtype=float)
            mean, low, high = bootstrap_mean_ci(
                values,
                n_boot=8000,
                seed=42,
            )
            rows.append(
                {
                    "method_name": method,
                    "metric": metric,
                    "n_families": len(values),
                    "mean": mean,
                    "median": float(np.median(values)),
                    "ci_2.5": low,
                    "ci_97.5": high,
                }
            )
    return pd.DataFrame(rows)


def _paired_comparisons(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for first, second in combinations(ALL_METHODS, 2):
        for metric in REBALANCING_METRIC_NAMES:
            rows.append(
                paired_bootstrap(
                    evaluation,
                    first,
                    second,
                    metric,
                    n_boot=8000,
                    seed=42,
                )
            )
    return pd.DataFrame(rows)


def _metric_correlations(evaluation: pd.DataFrame) -> pd.DataFrame:
    comparison_metrics = (
        "normalized_tree_wasserstein",
        "rmse",
        "representation_weighted_rmse",
        "log_neff_error",
    )
    rows = []
    for method, group in evaluation.groupby("method_name", sort=False):
        for metric in comparison_metrics:
            aligned = group[["phylogenetic_z2", metric]].dropna()
            correlation = spearmanr(
                aligned["phylogenetic_z2"],
                aligned[metric],
            ).statistic
            rows.append(
                {
                    "method_name": method,
                    "first_metric": "phylogenetic_z2",
                    "second_metric": metric,
                    "n_families": len(aligned),
                    "spearman": float(correlation),
                }
            )
    return pd.DataFrame(rows)


def _tail_summary(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, group in evaluation.groupby("method_name", sort=False):
        for metric in (
            "phylogenetic_z2",
            "phylogenetic_z4",
            "rmse",
            "representation_weighted_rmse",
            "log_neff_error",
        ):
            values = group[metric].dropna().to_numpy(dtype=float)
            q95 = float(np.quantile(values, 0.95))
            rows.append(
                {
                    "method_name": method,
                    "metric": metric,
                    "n_families": len(values),
                    "q90": float(np.quantile(values, 0.90)),
                    "q95": q95,
                    "q99": float(np.quantile(values, 0.99)),
                    "cvar95": float(values[values >= q95].mean()),
                    "maximum": float(np.max(values)),
                }
            )
    return pd.DataFrame(rows)


def _family_winners(evaluation: pd.DataFrame) -> pd.DataFrame:
    honest = evaluation[evaluation["method_name"].isin(HONEST_METHODS)]
    wide = honest.pivot(
        index="FAM",
        columns="method_name",
        values="phylogenetic_z2",
    )
    winners = wide.idxmin(axis=1).value_counts()
    return pd.DataFrame(
        {
            "method_name": list(HONEST_METHODS),
            "families_won": [int(winners.get(method, 0)) for method in HONEST_METHODS],
            "win_fraction": [
                float(winners.get(method, 0) / len(wide))
                for method in HONEST_METHODS
            ],
        }
    )


def _reference_rooting_variability(
    target_rows: pd.DataFrame,
    families: dict[str, dict],
) -> pd.DataFrame:
    rows = []
    for family_id, group in target_rows.groupby("FAM", sort=False):
        names = group["sequence"].astype(str).tolist()
        target = group["phylo_weight"].to_numpy(dtype=np.float64)
        newick = families[family_id]["APH"]
        midpoint = gsc94_weights(newick, "midpoint", len(group))
        midpoint_values = np.asarray(
            [midpoint[name] for name in names],
            dtype=np.float64,
        )
        if not np.allclose(target, midpoint_values, atol=1e-8):
            raise AssertionError(f"Saved midpoint target mismatch: {family_id}")
        tree = prepare_tree(newick, "midpoint")
        for rooting in ("as_is", "first_leaf"):
            variant = gsc94_weights(newick, rooting, len(group))
            variant_values = np.asarray(
                [variant[name] for name in names],
                dtype=np.float64,
            )
            metrics = evaluate_phylogenetic_family(
                tree,
                names,
                target,
                variant_values,
            )
            rows.append(
                {
                    "method_name": f"gsc94_{rooting}_vs_midpoint",
                    "rooting_variant": rooting,
                    "FAM": family_id,
                    "ANO": len(group),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def run_reassessment(
    baseline_predictions_path: str | Path,
    adaptive_predictions_path: str | Path,
    multiscale_predictions_path: str | Path,
    clustering_predictions_path: str | Path,
    rows_path: str | Path,
    pandit_path: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline = _read_expected_methods(
        baseline_predictions_path,
        (CURRENT_GRAPH, CALIBRATED_GRAPH, WEIGHT_FIRST_RESIDUAL),
    )
    adaptive = _read_expected_methods(
        adaptive_predictions_path,
        (ADAPTIVE_KERNEL,),
    )
    multiscale = _read_expected_methods(
        multiscale_predictions_path,
        (MULTISCALE_HIERARCHY,),
    )
    clustering = _read_expected_methods(
        clustering_predictions_path,
        (CLUSTERING_BEST, CLUSTERING_COMPONENTS, CLUSTERING_ORACLE),
    )
    predictions = pd.concat(
        [baseline, adaptive, multiscale, clustering],
        ignore_index=True,
        sort=False,
    )
    if set(predictions["method_name"]) != set((*HONEST_METHODS, CLUSTERING_ORACLE)):
        raise AssertionError("The frozen comparison set is incomplete")
    _verify_aligned_predictions(predictions)

    source_rows = pd.read_csv(rows_path)
    development = source_rows[
        source_rows["split"].isin(["train", "validation"])
    ].reset_index(drop=True)
    test_families = set(
        source_rows.loc[source_rows["split"].eq("test"), "FAM"]
    )
    if set(predictions["FAM"]) & test_families:
        raise AssertionError("Current test families must remain excluded")
    if predictions["FAM"].nunique() != 240:
        raise AssertionError("Expected all 240 development families")
    key = ["FAM", "sequence"]
    expected = development[key + ["phylo_weight"]].sort_values(key)
    observed = (
        baseline[baseline["method_name"].eq(CURRENT_GRAPH)]
        [key + ["phylo_weight"]]
        .sort_values(key)
    )
    pd.testing.assert_frame_equal(
        observed.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        atol=1e-10,
    )

    families = parse_pandit_families(pandit_path, predictions["FAM"].unique())
    family_newicks = {
        family_id: family["APH"]
        for family_id, family in families.items()
    }
    if len(family_newicks) != 240:
        raise AssertionError("Expected 240 reference trees")

    complete_predictions = pd.concat(
        [predictions, _uniform_predictions(baseline)],
        ignore_index=True,
        sort=False,
    )
    evaluation = evaluate_phylogenetic_predictions(
        complete_predictions,
        family_newicks,
        rooting="midpoint",
    )
    family_counts = evaluation.groupby("method_name")["FAM"].nunique()
    if set(family_counts.index) != set(ALL_METHODS) or family_counts.ne(240).any():
        raise AssertionError("Every method must cover all 240 families")
    evaluation.to_csv(output_dir / "metrics_per_family.csv", index=False)

    summary = _aggregate(evaluation)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    comparisons = _paired_comparisons(evaluation)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    correlations = _metric_correlations(evaluation)
    correlations.to_csv(output_dir / "metric_correlations.csv", index=False)
    tails = _tail_summary(evaluation)
    tails.to_csv(output_dir / "tail_summary.csv", index=False)
    winners = _family_winners(evaluation)
    winners.to_csv(output_dir / "family_winners.csv", index=False)

    target_rows = baseline[
        baseline["method_name"].eq(CURRENT_GRAPH)
    ][["FAM", "ANO", "sequence", "phylo_weight"]]
    rooting = _reference_rooting_variability(target_rows, families)
    rooting.to_csv(output_dir / "reference_rooting_variability.csv", index=False)
    rooting_summary = _aggregate(rooting)
    rooting_summary.to_csv(
        output_dir / "reference_rooting_variability_summary.csv",
        index=False,
    )

    protocol = {
        "development_population": (
            "original train-180 plus validation-60; current test-60 excluded"
        ),
        "n_families": 240,
        "reference_target": "saved GSC94 midpoint weights",
        "reference_tree": "PANDIT APH tree, midpoint-rooted",
        "primary_metric": (
            "phylogenetic_z2 = sqrt(sum_e branch_length_e * "
            "clade_mass_error_e^2 / total_tree_length)"
        ),
        "primary_ideal": 0.0,
        "primary_skill_baseline": "one weight per sequence",
        "sensitivity_metric": (
            "phylogenetic_z4; fixed before inspecting model results"
        ),
        "guardrails": [
            "representation_weighted_rmse",
            "rmse",
            "absolute log Neff ratio error",
            "normalized tree-Wasserstein retained as an L1 diagnostic",
        ],
        "honest_clustering": CLUSTERING_BEST,
        "oracle_is_diagnostic_only": CLUSTERING_ORACLE,
        "new_training_was_run": False,
        "current_test_was_used": False,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, default=json_default)
    )
    metadata = {
        "methods": list(ALL_METHODS),
        "honest_methods": list(HONEST_METHODS),
        "families_evaluated": int(evaluation["FAM"].nunique()),
        "sequences_per_method": int(
            complete_predictions.groupby("method_name").size().iloc[0]
        ),
        "reference_trees_verified": len(family_newicks),
        "predictions_were_frozen": True,
        "current_test_was_used": False,
    }
    (output_dir / "summary_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    return {
        "evaluation": evaluation,
        "summary": summary,
        "comparisons": comparisons,
        "correlations": correlations,
        "tails": tails,
        "winners": winners,
        "rooting": rooting,
        "rooting_summary": rooting_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--adaptive-predictions", type=Path, required=True)
    parser.add_argument("--multiscale-predictions", type=Path, required=True)
    parser.add_argument("--clustering-predictions", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--pandit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_reassessment(
        args.baseline_predictions,
        args.adaptive_predictions,
        args.multiscale_predictions,
        args.clustering_predictions,
        args.rows,
        args.pandit,
        args.output,
    )
    print(
        result["summary"]
        .pivot(index="method_name", columns="metric", values="mean")
        [[
            "phylogenetic_z2",
            "phylogenetic_z2_skill",
            "phylogenetic_z4",
            "normalized_tree_wasserstein",
            "rmse",
            "representation_weighted_rmse",
            "log_neff_error",
        ]]
        .to_string()
    )


if __name__ == "__main__":
    main()
