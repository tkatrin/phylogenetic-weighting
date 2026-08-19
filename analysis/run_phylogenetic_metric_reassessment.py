from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.phylo_local import (
    bootstrap_mean_ci,
    gsc94_weights,
    json_default,
    paired_bootstrap,
    parse_pandit_families,
    prepare_tree,
)
from analysis.phylogenetic_weight_metrics import (
    PHYLOGENETIC_METRIC_NAMES,
    evaluate_phylogenetic_family,
    evaluate_phylogenetic_predictions,
)


UNIFORM = "uniform_weights"
CURRENT_GRAPH = "current_graph__seed_ensemble"
CALIBRATED_GRAPH = "current_graph_power_calibrated__seed_ensemble"
WEIGHT_FIRST_RESIDUAL = "residue_residual_weight_first__seed_ensemble"
MODEL_METHODS = (
    CURRENT_GRAPH,
    CALIBRATED_GRAPH,
    WEIGHT_FIRST_RESIDUAL,
)
ALL_METHODS = (UNIFORM, *MODEL_METHODS)


def _uniform_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    first_method = predictions["method_name"].iloc[0]
    uniform = predictions[
        predictions["method_name"].eq(first_method)
    ].copy()
    uniform["prediction_weight"] = 1.0
    uniform["zero_probability"] = np.nan
    uniform["method_name"] = UNIFORM
    return uniform


def _aggregate_metrics(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method_name, group in evaluation.groupby("method_name", sort=False):
        for metric in PHYLOGENETIC_METRIC_NAMES:
            values = group[metric].dropna().to_numpy(dtype=float)
            mean, low, high = bootstrap_mean_ci(
                values,
                n_boot=8000,
                seed=42,
            )
            rows.append(
                {
                    "method_name": method_name,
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
    pairs = [
        (method, UNIFORM) for method in MODEL_METHODS
    ] + [
        (CALIBRATED_GRAPH, CURRENT_GRAPH),
        (WEIGHT_FIRST_RESIDUAL, CURRENT_GRAPH),
        (WEIGHT_FIRST_RESIDUAL, CALIBRATED_GRAPH),
    ]
    for first, second in pairs:
        for metric in PHYLOGENETIC_METRIC_NAMES:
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
            raise AssertionError(
                f"Saved midpoint target mismatch: {family_id}"
            )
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
    predictions_path: str | Path,
    rows_path: str | Path,
    pandit_path: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    predictions_path = Path(predictions_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(predictions_path)
    if set(predictions["method_name"]) != set(MODEL_METHODS):
        raise AssertionError("Expected the three frozen model ensembles")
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
    target_rows = (
        predictions[
            predictions["method_name"].eq(MODEL_METHODS[0])
        ][["FAM", "ANO", "sequence", "phylo_weight"]]
        .drop_duplicates(key)
        .reset_index(drop=True)
    )
    expected = development[key + ["phylo_weight"]].sort_values(key)
    observed = target_rows[key + ["phylo_weight"]].sort_values(key)
    pd.testing.assert_frame_equal(
        observed.reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
        atol=1e-10,
    )
    families = parse_pandit_families(
        pandit_path,
        target_rows["FAM"].unique(),
    )
    family_newicks = {
        family_id: family["APH"]
        for family_id, family in families.items()
    }
    if len(family_newicks) != 240:
        raise AssertionError("Expected 240 reference trees")

    complete_predictions = pd.concat(
        [predictions, _uniform_predictions(predictions)],
        ignore_index=True,
    )
    evaluation = evaluate_phylogenetic_predictions(
        complete_predictions,
        family_newicks,
        rooting="midpoint",
    )
    if evaluation.groupby("method_name")["FAM"].nunique().ne(240).any():
        raise AssertionError("Every method must cover all 240 families")
    evaluation.to_csv(
        output_dir / "phylogenetic_metrics_per_family.csv",
        index=False,
    )
    summary = _aggregate_metrics(evaluation)
    summary.to_csv(output_dir / "phylogenetic_metrics_summary.csv", index=False)
    comparisons = _paired_comparisons(evaluation)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)

    rooting = _reference_rooting_variability(target_rows, families)
    rooting.to_csv(
        output_dir / "reference_rooting_variability.csv",
        index=False,
    )
    rooting_summary = _aggregate_metrics(rooting)
    rooting_summary.to_csv(
        output_dir / "reference_rooting_variability_summary.csv",
        index=False,
    )
    protocol = {
        "prediction_source": str(predictions_path),
        "development_population": (
            "original train-180 plus validation-60; current test-60 excluded"
        ),
        "n_families": 240,
        "reference_target": "saved GSC94 midpoint weights",
        "reference_tree": "PANDIT APH tree, midpoint-rooted",
        "primary_metric": (
            "normalized tree-Wasserstein, equivalent to normalized "
            "weighted UniFrac on reference-tree leaf distributions"
        ),
        "co_primary_metric": "macro family MAE skill versus uniform weights",
        "constraints": [
            "quantile-balanced MAE",
            "absolute log Neff ratio error",
        ],
        "positive_skill_meaning": "better than one weight per sequence",
        "rooting_noise_variants": ["as_is", "first_leaf"],
        "new_training_was_run": False,
        "current_test_was_used": False,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, default=json_default)
    )
    metadata = {
        "methods": list(ALL_METHODS),
        "families_evaluated": int(evaluation["FAM"].nunique()),
        "reference_trees_verified": len(family_newicks),
        "saved_targets_verified_against_midpoint_gsc94": True,
        "current_test_was_used": False,
    }
    (output_dir / "summary_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    return {
        "evaluation": evaluation,
        "summary": summary,
        "comparisons": comparisons,
        "rooting": rooting,
        "rooting_summary": rooting_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--pandit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_reassessment(
        args.predictions,
        args.rows,
        args.pandit,
        args.output,
    )
    print(
        result["summary"]
        .pivot(index="method_name", columns="metric", values="mean")
        .to_string()
    )


if __name__ == "__main__":
    main()
