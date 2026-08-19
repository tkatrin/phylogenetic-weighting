from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ete3 import Tree

from analysis.classical_comparison import gap_ignored_identity_matrix
from analysis.phylo_local import (
    aligned_identity_matrix,
    alignment_matrix,
    bootstrap_mean_ci,
    component_weights,
    effective_size,
    identity_neighbor_weights,
    json_default,
    paired_bootstrap,
    parse_pandit_families,
    prepare_tree,
    similarity_adjusted_weights,
    normalize_weights,
)
from analysis.phylogenetic_weight_metrics import (
    PHYLOGENETIC_METRIC_NAMES,
    evaluate_phylogenetic_predictions,
    quantile_balanced_absolute_error,
)
from analysis.run_phylogenetic_metric_reassessment import (
    CALIBRATED_GRAPH,
    CURRENT_GRAPH,
    MODEL_METHODS,
    UNIFORM,
    WEIGHT_FIRST_RESIDUAL,
    _uniform_predictions,
)


BEST_CLUSTERING = "clustering_best_nested_tree_wasserstein"
COMPONENT_CLUSTERING = "clustering_components_nested_tree_wasserstein"
ORACLE_CLUSTERING = "clustering_oracle_per_family"
IDENTITY_MODES = ("gap_ignored", "full_alignment_hamming")
WEIGHTING_MODES = ("identity_neighbors", "similarity_adjusted", "components")
POWER_VALUES = (
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.50,
    0.75,
    1.00,
    1.25,
    1.50,
    2.00,
    3.00,
)
THRESHOLDS = tuple(
    float(value)
    for value in (
        *np.round(np.arange(0.10, 0.901, 0.05), 3),
        0.925,
        0.950,
        0.975,
        0.990,
    )
)


def clustering_config_id(
    identity_mode: str,
    weighting_mode: str,
    threshold: float,
    power: float = 1.0,
) -> str:
    return (
        f"{identity_mode}__{weighting_mode}__t{threshold:.3f}"
        f"__p{power:.2f}"
    )


def clustering_weights(
    identity: np.ndarray,
    weighting_mode: str,
    threshold: float,
) -> np.ndarray:
    if weighting_mode == "identity_neighbors":
        return identity_neighbor_weights(identity, threshold)
    if weighting_mode == "similarity_adjusted":
        return similarity_adjusted_weights(identity, threshold)
    if weighting_mode == "components":
        return component_weights(identity, threshold)
    raise ValueError(f"Unknown weighting mode: {weighting_mode}")


def batch_tree_wasserstein(
    tree: Tree,
    names: list[str],
    target_weights: np.ndarray,
    predicted_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate many predictions on one tree in a single postorder pass."""
    target = np.asarray(target_weights, dtype=np.float64)
    predicted = np.asarray(predicted_weights, dtype=np.float64)
    if predicted.ndim != 2 or predicted.shape[1] != len(names):
        raise ValueError("predicted_weights must have shape [models, sequences]")
    if target.shape != (len(names),):
        raise ValueError("target_weights must align with names")
    if np.any(target < 0) or np.any(predicted < 0):
        raise ValueError("weights must be non-negative")
    if not np.isfinite(target).all() or not np.isfinite(predicted).all():
        raise ValueError("weights must be finite")
    target_total = float(target.sum())
    predicted_totals = predicted.sum(axis=1)
    if target_total <= 1e-12 or np.any(predicted_totals <= 1e-12):
        raise ValueError("weights must have positive total mass")
    target = target / target_total
    predicted = predicted / predicted_totals[:, None]

    leaf_names = [leaf.name for leaf in tree.iter_leaves()]
    if len(set(leaf_names)) != len(leaf_names) or set(leaf_names) != set(names):
        raise ValueError("Tree leaves must match sequence names exactly")
    index_by_name = {name: index for index, name in enumerate(names)}
    target_mass: dict[int, float] = {}
    predicted_mass: dict[int, np.ndarray] = {}
    numerator = np.zeros(len(predicted), dtype=np.float64)
    denominator = np.zeros(len(predicted), dtype=np.float64)
    for node in tree.traverse("postorder"):
        if node.is_leaf():
            index = index_by_name[node.name]
            node_target = float(target[index])
            node_predicted = predicted[:, index]
        else:
            node_target = sum(target_mass[id(child)] for child in node.children)
            node_predicted = sum(
                (predicted_mass[id(child)] for child in node.children),
                start=np.zeros(len(predicted), dtype=np.float64),
            )
        target_mass[id(node)] = node_target
        predicted_mass[id(node)] = node_predicted
        if node.up is not None:
            branch_length = max(float(node.dist), 0.0)
            if branch_length > 0:
                numerator += branch_length * np.abs(node_target - node_predicted)
                denominator += branch_length * (node_target + node_predicted)
    normalized = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator > 1e-12,
    )
    return numerator, normalized


def _candidate_predictions(
    encoded_alignment: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    identities = {
        "gap_ignored": gap_ignored_identity_matrix(encoded_alignment),
        "full_alignment_hamming": aligned_identity_matrix(encoded_alignment),
    }
    configurations = []
    predictions = []
    for identity_mode in IDENTITY_MODES:
        identity = identities[identity_mode]
        for weighting_mode in WEIGHTING_MODES:
            for threshold in THRESHOLDS:
                base_weights = clustering_weights(
                    identity,
                    weighting_mode,
                    threshold,
                )
                for power in POWER_VALUES:
                    configurations.append(
                        {
                            "config_id": clustering_config_id(
                                identity_mode,
                                weighting_mode,
                                threshold,
                                power,
                            ),
                            "identity_mode": identity_mode,
                            "weighting_mode": weighting_mode,
                            "threshold": threshold,
                            "power": power,
                        }
                    )
                    predictions.append(
                        normalize_weights(base_weights**power, len(base_weights))
                    )
    return pd.DataFrame(configurations), np.asarray(predictions)


def _candidate_family_metrics(
    family_id: str,
    target: pd.DataFrame,
    family: dict,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    names = target["sequence"].astype(str).tolist()
    target_weights = target["phylo_weight"].to_numpy(dtype=np.float64)
    started = time.perf_counter()
    encoded = alignment_matrix(family["ASQ"], names)
    configurations, predictions = _candidate_predictions(encoded)
    tree = prepare_tree(family["APH"], "midpoint")
    raw_tree, normalized_tree = batch_tree_wasserstein(
        tree,
        names,
        target_weights,
        predictions,
    )
    metrics = configurations.copy()
    metrics["FAM"] = family_id
    metrics["ANO"] = len(target)
    metrics["tree_wasserstein"] = raw_tree
    metrics["normalized_tree_wasserstein"] = normalized_tree
    metrics["mae"] = np.mean(
        np.abs(predictions - target_weights[None, :]),
        axis=1,
    )
    quantile_metrics = [
        quantile_balanced_absolute_error(target_weights, prediction)
        for prediction in predictions
    ]
    metrics["quantile_balanced_mae"] = [
        item["quantile_balanced_mae"] for item in quantile_metrics
    ]
    target_neff = effective_size(target_weights)
    metrics["log_neff_error"] = [
        abs(math.log(effective_size(prediction) / target_neff))
        for prediction in predictions
    ]
    runtime = {
        "FAM": family_id,
        "ANO": len(target),
        "alignment_length": int(encoded.shape[1]),
        "candidate_configs": len(configurations),
        "candidate_seconds": time.perf_counter() - started,
    }
    return metrics, runtime


def select_nested_clustering_configs(
    candidate_metrics: pd.DataFrame,
    folds: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Choose one configuration per outer fold using inner validation only."""
    required = {
        "FAM",
        "config_id",
        "identity_mode",
        "weighting_mode",
        "threshold",
        "power",
        "normalized_tree_wasserstein",
        "quantile_balanced_mae",
        "log_neff_error",
    }
    if missing := required - set(candidate_metrics):
        raise ValueError(f"candidate_metrics is missing {sorted(missing)}")
    selected_rows = []
    score_parts = []
    config_columns = [
        "config_id",
        "identity_mode",
        "weighting_mode",
        "threshold",
        "power",
    ]
    for outer_fold, fold_rows in folds.groupby("outer_fold", sort=True):
        inner_families = set(
            fold_rows.loc[
                fold_rows["role"].eq("inner_validation"),
                "FAM",
            ]
        )
        if not inner_families:
            raise AssertionError(f"Fold {outer_fold} has no inner validation")
        inner = candidate_metrics[candidate_metrics["FAM"].isin(inner_families)]
        if inner["FAM"].nunique() != len(inner_families):
            raise AssertionError("Candidate metrics do not cover inner validation")
        scores = (
            inner.groupby(config_columns, as_index=False)
            .agg(
                normalized_tree_wasserstein_mean=(
                    "normalized_tree_wasserstein",
                    "mean",
                ),
                quantile_balanced_mae_mean=("quantile_balanced_mae", "mean"),
                log_neff_error_mean=("log_neff_error", "mean"),
                n_inner_validation_families=("FAM", "nunique"),
            )
        )
        scores.insert(0, "outer_fold", int(outer_fold))
        score_parts.append(scores)
        chosen = scores.sort_values(
            [
                "normalized_tree_wasserstein_mean",
                "quantile_balanced_mae_mean",
                "log_neff_error_mean",
                "config_id",
            ],
            ascending=True,
        ).iloc[0]
        selected_rows.append(chosen.to_dict())
    return pd.DataFrame(selected_rows), pd.concat(score_parts, ignore_index=True)


def _oracle_configs(candidate_metrics: pd.DataFrame) -> pd.DataFrame:
    ordered = candidate_metrics.sort_values(
        [
            "FAM",
            "normalized_tree_wasserstein",
            "quantile_balanced_mae",
            "log_neff_error",
            "config_id",
        ]
    )
    return ordered.groupby("FAM", as_index=False).first()[
        [
            "FAM",
            "config_id",
            "identity_mode",
            "weighting_mode",
            "threshold",
            "power",
            "normalized_tree_wasserstein",
        ]
    ]


def _config_prediction(
    encoded: np.ndarray,
    config: pd.Series | dict,
    identity_cache: dict[str, np.ndarray],
) -> np.ndarray:
    identity_mode = str(config["identity_mode"])
    if identity_mode not in identity_cache:
        if identity_mode == "gap_ignored":
            identity_cache[identity_mode] = gap_ignored_identity_matrix(encoded)
        elif identity_mode == "full_alignment_hamming":
            identity_cache[identity_mode] = aligned_identity_matrix(encoded)
        else:
            raise ValueError(f"Unknown identity mode: {identity_mode}")
    base_weights = clustering_weights(
        identity_cache[identity_mode],
        str(config["weighting_mode"]),
        float(config["threshold"]),
    )
    return normalize_weights(
        base_weights ** float(config["power"]),
        len(base_weights),
    )


def _selected_predictions(
    development: pd.DataFrame,
    families: dict[str, dict],
    folds: pd.DataFrame,
    best_selected: pd.DataFrame,
    component_selected: pd.DataFrame,
    oracle_selected: pd.DataFrame,
) -> pd.DataFrame:
    outer = folds[folds["role"].eq("outer_test")][["outer_fold", "FAM"]]
    if outer["FAM"].nunique() != len(outer) or len(outer) != 240:
        raise AssertionError("Every development family must be outer-test once")
    fold_by_family = outer.set_index("FAM")["outer_fold"].to_dict()
    best_by_fold = best_selected.set_index("outer_fold")
    component_by_fold = component_selected.set_index("outer_fold")
    oracle_by_family = oracle_selected.set_index("FAM")
    parts = []
    for family_id, target in development.groupby("FAM", sort=False):
        target = target.reset_index(drop=True)
        names = target["sequence"].astype(str).tolist()
        encoded = alignment_matrix(families[family_id]["ASQ"], names)
        identity_cache: dict[str, np.ndarray] = {}
        outer_fold = int(fold_by_family[family_id])
        selected = {
            BEST_CLUSTERING: best_by_fold.loc[outer_fold],
            COMPONENT_CLUSTERING: component_by_fold.loc[outer_fold],
            ORACLE_CLUSTERING: oracle_by_family.loc[family_id],
        }
        prediction_cache: dict[str, np.ndarray] = {}
        for method_name, config in selected.items():
            config_id = str(config["config_id"])
            if config_id not in prediction_cache:
                prediction_cache[config_id] = _config_prediction(
                    encoded,
                    config,
                    identity_cache,
                )
            part = target[["FAM", "ANO", "sequence", "phylo_weight"]].copy()
            part["prediction_weight"] = prediction_cache[config_id]
            part["method_name"] = method_name
            part["outer_fold"] = outer_fold
            part["config_id"] = config_id
            part["identity_mode"] = config["identity_mode"]
            part["weighting_mode"] = config["weighting_mode"]
            part["threshold"] = float(config["threshold"])
            part["power"] = float(config["power"])
            parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _aggregate_metrics(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method_name, group in evaluation.groupby("method_name", sort=False):
        for metric in PHYLOGENETIC_METRIC_NAMES:
            values = group[metric].dropna().to_numpy(dtype=float)
            mean, low, high = bootstrap_mean_ci(values, n_boot=8000, seed=42)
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
    pairs = [
        (BEST_CLUSTERING, UNIFORM),
        (BEST_CLUSTERING, CURRENT_GRAPH),
        (BEST_CLUSTERING, CALIBRATED_GRAPH),
        (BEST_CLUSTERING, WEIGHT_FIRST_RESIDUAL),
        (BEST_CLUSTERING, COMPONENT_CLUSTERING),
        (ORACLE_CLUSTERING, BEST_CLUSTERING),
        (ORACLE_CLUSTERING, WEIGHT_FIRST_RESIDUAL),
    ]
    return pd.DataFrame(
        [
            paired_bootstrap(
                evaluation,
                first,
                second,
                metric,
                n_boot=8000,
                seed=42,
            )
            for first, second in pairs
            for metric in PHYLOGENETIC_METRIC_NAMES
        ]
    )


def run_comparison(
    predictions_path: str | Path,
    rows_path: str | Path,
    folds_path: str | Path,
    pandit_path: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_rows = pd.read_csv(rows_path)
    development = source_rows[
        source_rows["split"].isin(["train", "validation"])
    ].reset_index(drop=True)
    test_families = set(
        source_rows.loc[source_rows["split"].eq("test"), "FAM"]
    )
    folds = pd.read_csv(folds_path)
    if development["FAM"].nunique() != 240:
        raise AssertionError("Expected 240 development families")
    if set(development["FAM"]) & test_families:
        raise AssertionError("Development and test families overlap")
    if set(folds["FAM"]) != set(development["FAM"]):
        raise AssertionError("Folds must cover the development families")
    families = parse_pandit_families(pandit_path, development["FAM"].unique())

    candidate_parts = []
    runtime_rows = []
    grouped = list(development.groupby("FAM", sort=False))
    for position, (family_id, target) in enumerate(grouped, start=1):
        metrics, runtime = _candidate_family_metrics(
            family_id,
            target.reset_index(drop=True),
            families[family_id],
        )
        candidate_parts.append(metrics)
        runtime_rows.append(runtime)
        if position % 20 == 0 or position == len(grouped):
            print(f"clustering candidate search: {position}/{len(grouped)} families")
    candidate_metrics = pd.concat(candidate_parts, ignore_index=True)
    runtime = pd.DataFrame(runtime_rows)
    candidate_metrics.to_csv(output_dir / "candidate_metrics.csv.gz", index=False)
    runtime.to_csv(output_dir / "candidate_runtime_by_family.csv", index=False)

    best_selected, best_scores = select_nested_clustering_configs(
        candidate_metrics,
        folds,
    )
    component_candidates = candidate_metrics[
        candidate_metrics["identity_mode"].eq("gap_ignored")
        & candidate_metrics["weighting_mode"].eq("components")
        & np.isclose(candidate_metrics["power"], 1.0)
    ]
    component_selected, component_scores = select_nested_clustering_configs(
        component_candidates,
        folds,
    )
    oracle_selected = _oracle_configs(candidate_metrics)
    best_selected.to_csv(output_dir / "best_config_by_fold.csv", index=False)
    best_scores.to_csv(output_dir / "best_config_inner_scores.csv.gz", index=False)
    component_selected.to_csv(
        output_dir / "component_config_by_fold.csv",
        index=False,
    )
    component_scores.to_csv(
        output_dir / "component_config_inner_scores.csv",
        index=False,
    )
    oracle_selected.to_csv(output_dir / "oracle_config_by_family.csv", index=False)

    clustering_predictions = _selected_predictions(
        development,
        families,
        folds,
        best_selected,
        component_selected,
        oracle_selected,
    )
    clustering_predictions.to_csv(
        output_dir / "selected_clustering_predictions.csv.gz",
        index=False,
    )
    model_predictions = pd.read_csv(predictions_path)
    if set(model_predictions["method_name"]) != set(MODEL_METHODS):
        raise AssertionError("Expected the three frozen model ensembles")
    if set(model_predictions["FAM"]) != set(development["FAM"]):
        raise AssertionError("Models and clustering must cover the same families")
    if set(model_predictions["FAM"]) & test_families:
        raise AssertionError("Current test families must remain excluded")
    complete_predictions = pd.concat(
        [
            model_predictions,
            _uniform_predictions(model_predictions),
            clustering_predictions,
        ],
        ignore_index=True,
    )
    complete_predictions.to_csv(
        output_dir / "all_comparison_predictions.csv.gz",
        index=False,
    )
    family_newicks = {
        family_id: family["APH"] for family_id, family in families.items()
    }
    evaluation = evaluate_phylogenetic_predictions(
        complete_predictions,
        family_newicks,
        rooting="midpoint",
    )
    if evaluation.groupby("method_name")["FAM"].nunique().ne(240).any():
        raise AssertionError("Every method must cover all 240 families")
    evaluation.to_csv(output_dir / "metrics_per_family.csv", index=False)
    summary = _aggregate_metrics(evaluation)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    comparisons = _paired_comparisons(evaluation)
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)

    protocol = {
        "development_population": (
            "original train-180 plus validation-60; current test-60 excluded"
        ),
        "n_families": 240,
        "outer_protocol": "same five outer folds as the frozen models",
        "inner_selection": (
            "minimum macro normalized tree-Wasserstein on 39 inner-validation "
            "families per outer fold"
        ),
        "clustering_input": (
            "PANDIT reference MSA; deliberately favorable quality-only "
            "comparison for clustering"
        ),
        "identity_modes": list(IDENTITY_MODES),
        "weighting_modes": list(WEIGHTING_MODES),
        "thresholds": list(THRESHOLDS),
        "weight_powers": list(POWER_VALUES),
        "candidate_configs_per_family": int(
            len(IDENTITY_MODES)
            * len(WEIGHTING_MODES)
            * len(THRESHOLDS)
            * len(POWER_VALUES)
        ),
        "oracle_is_valid_comparator": False,
        "oracle_purpose": (
            "diagnostic upper bound selected with each evaluated family's target"
        ),
        "model_predictions_are_frozen": True,
        "new_model_training_was_run": False,
        "current_test_was_used": False,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, default=json_default)
    )
    metadata = {
        "families_evaluated": int(evaluation["FAM"].nunique()),
        "methods_evaluated": sorted(evaluation["method_name"].unique()),
        "candidate_rows": len(candidate_metrics),
        "reference_alignments_verified": len(families),
        "current_test_was_used": False,
    }
    (output_dir / "summary_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    return {
        "candidate_metrics": candidate_metrics,
        "best_selected": best_selected,
        "component_selected": component_selected,
        "oracle_selected": oracle_selected,
        "clustering_predictions": clustering_predictions,
        "evaluation": evaluation,
        "summary": summary,
        "comparisons": comparisons,
        "runtime": runtime,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--pandit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_comparison(
        args.predictions,
        args.rows,
        args.folds,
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
