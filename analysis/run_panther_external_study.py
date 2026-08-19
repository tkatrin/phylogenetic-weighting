from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ete3 import Tree

from analysis.classical_comparison import gap_ignored_identity_matrix
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import (
    aligned_identity_matrix,
    alignment_matrix,
    bootstrap_mean_ci,
    gsc94_weights,
    henikoff_weights,
    identity_neighbor_weights,
    json_default,
    normalize_weights,
    prepare_tree,
    similarity_adjusted_weights,
)
from analysis.phylogenetic_weight_metrics import (
    REBALANCING_METRIC_NAMES,
    evaluate_phylogenetic_family,
)
from analysis.run_clustering_tree_wasserstein_comparison import (
    _candidate_predictions,
    clustering_weights,
)


UNIFORM = "uniform_weights"
HENIKOFF = "henikoff_position_weights"
STANDARD_CLUSTERING = "identity_neighbors_t0.80"
PANDIT_FROZEN_CLUSTERING = "pandit_cv_clustering_ensemble"
PANTHER_SELECTED_CLUSTERING = "panther_validation_selected_clustering"
IDEAL_GSC94 = "ideal_gsc94"
HONEST_METHODS = (
    UNIFORM,
    HENIKOFF,
    STANDARD_CLUSTERING,
    PANDIT_FROZEN_CLUSTERING,
)


def batch_phylogenetic_z2(
    tree: Tree,
    names: list[str],
    target_weights: np.ndarray,
    predicted_weights: np.ndarray,
) -> np.ndarray:
    """Evaluate Z2 for many predictions in one postorder tree pass."""
    target = np.asarray(target_weights, dtype=np.float64)
    predicted = np.asarray(predicted_weights, dtype=np.float64)
    if predicted.ndim != 2 or predicted.shape[1] != len(names):
        raise ValueError("predicted_weights must be [models, sequences]")
    target = target / target.sum()
    predicted = predicted / predicted.sum(axis=1, keepdims=True)
    leaves = [leaf.name for leaf in tree.iter_leaves()]
    if len(set(leaves)) != len(leaves) or set(leaves) != set(names):
        raise ValueError("Tree leaves must match names exactly")
    index_by_name = {name: index for index, name in enumerate(names)}
    target_mass: dict[int, float] = {}
    predicted_mass: dict[int, np.ndarray] = {}
    numerator = np.zeros(len(predicted), dtype=np.float64)
    total_tree_length = 0.0
    for node in tree.traverse("postorder"):
        if node.is_leaf():
            index = index_by_name[node.name]
            node_target = float(target[index])
            node_prediction = predicted[:, index]
        else:
            node_target = sum(target_mass[id(child)] for child in node.children)
            node_prediction = sum(
                (predicted_mass[id(child)] for child in node.children),
                start=np.zeros(len(predicted), dtype=np.float64),
            )
        target_mass[id(node)] = node_target
        predicted_mass[id(node)] = node_prediction
        if node.up is not None:
            branch = max(float(node.dist), 0.0)
            numerator += branch * (node_target - node_prediction) ** 2
            total_tree_length += branch
    if total_tree_length <= 1e-12:
        return np.full(len(predicted), np.nan)
    return np.sqrt(numerator / total_tree_length)


def _selected_clustering_prediction(
    encoded: np.ndarray,
    config: pd.Series,
) -> np.ndarray:
    if config["identity_mode"] == "gap_ignored":
        identity = gap_ignored_identity_matrix(encoded)
    elif config["identity_mode"] == "full_alignment_hamming":
        identity = aligned_identity_matrix(encoded)
    else:
        raise ValueError(config["identity_mode"])
    base = clustering_weights(
        identity,
        str(config["weighting_mode"]),
        float(config["threshold"]),
    )
    return normalize_weights(base ** float(config["power"]), len(base))


def pandit_frozen_clustering_prediction(identity: np.ndarray) -> np.ndarray:
    """Deploy the five PANDIT outer-fold choices without PANTHER tuning.

    Three folds selected similarity-adjusted weights at threshold .35 and
    power .50; two selected identity-neighbour weights at threshold .40 and
    power .25. Their equal-fold ensemble is therefore a 3:2 average.
    """
    n = len(identity)
    similarity = normalize_weights(
        similarity_adjusted_weights(identity, 0.35) ** 0.50,
        n,
    )
    neighbours = normalize_weights(
        identity_neighbor_weights(identity, 0.40) ** 0.25,
        n,
    )
    return normalize_weights(0.60 * similarity + 0.40 * neighbours, n)


def _aggregate(metrics: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = []
    for method, group in metrics.groupby("method_name", sort=False):
        for metric in REBALANCING_METRIC_NAMES:
            values = group[metric].dropna().to_numpy(dtype=float)
            mean, low, high = bootstrap_mean_ci(
                values,
                n_boot=4000,
                seed=seed,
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
                    "q90": float(np.quantile(values, 0.90)),
                    "q95": float(np.quantile(values, 0.95)),
                }
            )
    return pd.DataFrame(rows)


def _size_strata(manifest: pd.DataFrame) -> pd.Series:
    return pd.cut(
        manifest["ANO"],
        bins=[0, 24, 49, 99, 249, 499, np.inf],
        labels=["2-24", "25-49", "50-99", "100-249", "250-499", "500+"],
    ).astype(str)


def _stratified_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, stratum), group in metrics.groupby(
        ["method_name", "size_stratum"], observed=True, sort=False
    ):
        for metric in (
            "phylogenetic_z2",
            "phylogenetic_z2_skill",
            "rmse",
            "representation_weighted_rmse",
            "log_neff_error",
        ):
            values = group[metric].dropna().to_numpy(dtype=float)
            rows.append(
                {
                    "method_name": method,
                    "size_stratum": stratum,
                    "metric": metric,
                    "n_families": len(values),
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "median": float(np.median(values)) if len(values) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def run_panther_external_study(
    dataset_dir: str | Path,
    output_dir: str | Path,
    seed: int = 20260802,
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv")
    split = pd.read_csv(dataset_dir / "family_split.csv")[["FAM", "split"]]
    manifest = manifest.merge(split, on="FAM", validate="one_to_one")
    manifest["size_stratum"] = _size_strata(manifest)
    metadata = manifest.set_index("FAM").to_dict("index")

    per_family_rows = []
    prediction_rows = []
    runtime_rows = []
    validation_candidate_parts = []
    for position, family_id in enumerate(manifest["FAM"], start=1):
        family = load_panther_family(dataset_dir / "families", family_id)
        names = list(family["ASQ"])
        n = len(names)
        total_started = time.perf_counter()

        target_started = time.perf_counter()
        target_map = gsc94_weights(family["APH"], "as_is", n)
        target = np.asarray([target_map[name] for name in names], dtype=np.float64)
        target_seconds = time.perf_counter() - target_started

        alignment_started = time.perf_counter()
        encoded = alignment_matrix(family["ASQ"], names)
        henikoff = henikoff_weights(encoded)
        alignment_seconds = time.perf_counter() - alignment_started

        identity_started = time.perf_counter()
        identity = gap_ignored_identity_matrix(encoded)
        standard = identity_neighbor_weights(identity, 0.80)
        frozen = pandit_frozen_clustering_prediction(identity)
        identity_seconds = time.perf_counter() - identity_started
        predictions = {
            UNIFORM: np.ones(n, dtype=np.float64),
            HENIKOFF: henikoff,
            STANDARD_CLUSTERING: standard,
            PANDIT_FROZEN_CLUSTERING: frozen,
            IDEAL_GSC94: target,
        }
        tree = prepare_tree(family["APH"], "as_is")
        family_metadata = metadata[family_id]
        if family_metadata["split"] == "validation":
            candidate_config, candidate_prediction = _candidate_predictions(
                encoded
            )
            candidate_metrics = candidate_config.copy()
            candidate_metrics["FAM"] = family_id
            candidate_metrics["ANO"] = n
            candidate_metrics["phylogenetic_z2"] = batch_phylogenetic_z2(
                tree,
                names,
                target,
                candidate_prediction,
            )
            validation_candidate_parts.append(candidate_metrics)
        for method, prediction in predictions.items():
            metrics = evaluate_phylogenetic_family(
                tree,
                names,
                target,
                prediction,
            )
            per_family_rows.append(
                {
                    "method_name": method,
                    "FAM": family_id,
                    "ANO": n,
                    "split": family_metadata["split"],
                    "size_stratum": family_metadata["size_stratum"],
                    "exact_sequence_overlap_count": family_metadata[
                        "exact_sequence_overlap_count"
                    ],
                    **metrics,
                }
            )
        for index, name in enumerate(names):
            prediction_rows.append(
                {
                    "FAM": family_id,
                    "ANO": n,
                    "sequence": name,
                    "phylo_weight": target[index],
                    **{
                        method: prediction[index]
                        for method, prediction in predictions.items()
                        if method != IDEAL_GSC94
                    },
                }
            )
        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": n,
                "alignment_length": encoded.shape[1],
                "gsc94_target_seconds": target_seconds,
                "henikoff_seconds": alignment_seconds,
                "pairwise_clustering_seconds": identity_seconds,
                "total_seconds": time.perf_counter() - total_started,
            }
        )
        if position % 25 == 0 or position == len(manifest):
            print(f"PANTHER evaluation: {position}/{len(manifest)} families", flush=True)

    validation_candidates = pd.concat(
        validation_candidate_parts,
        ignore_index=True,
    )
    validation_scores = (
        validation_candidates.groupby(
            [
                "config_id",
                "identity_mode",
                "weighting_mode",
                "threshold",
                "power",
            ],
            as_index=False,
        )
        .agg(
            phylogenetic_z2_mean=("phylogenetic_z2", "mean"),
            phylogenetic_z2_median=("phylogenetic_z2", "median"),
            n_validation_families=("FAM", "nunique"),
        )
        .sort_values(
            ["phylogenetic_z2_mean", "phylogenetic_z2_median", "config_id"]
        )
        .reset_index(drop=True)
    )
    selected_config = validation_scores.iloc[0]
    validation_scores["selected"] = validation_scores["config_id"].eq(
        selected_config["config_id"]
    )
    validation_candidates.to_csv(
        output_dir / "validation_clustering_candidate_metrics.csv.gz",
        index=False,
        compression="gzip",
    )
    validation_scores.to_csv(
        output_dir / "validation_clustering_config_scores.csv",
        index=False,
    )

    selected_prediction_rows = []
    for family_id in manifest.loc[manifest["split"].eq("test"), "FAM"]:
        family = load_panther_family(dataset_dir / "families", family_id)
        names = list(family["ASQ"])
        n = len(names)
        encoded = alignment_matrix(family["ASQ"], names)
        target_map = gsc94_weights(family["APH"], "as_is", n)
        target = np.asarray(
            [target_map[name] for name in names],
            dtype=np.float64,
        )
        prediction = _selected_clustering_prediction(
            encoded,
            selected_config,
        )
        family_metadata = metadata[family_id]
        selected_metrics = evaluate_phylogenetic_family(
            prepare_tree(family["APH"], "as_is"),
            names,
            target,
            prediction,
        )
        per_family_rows.append(
            {
                "method_name": PANTHER_SELECTED_CLUSTERING,
                "FAM": family_id,
                "ANO": n,
                "split": "test",
                "size_stratum": family_metadata["size_stratum"],
                "exact_sequence_overlap_count": family_metadata[
                    "exact_sequence_overlap_count"
                ],
                **selected_metrics,
            }
        )
        selected_prediction_rows.extend(
            {
                "method_name": PANTHER_SELECTED_CLUSTERING,
                "FAM": family_id,
                "ANO": n,
                "sequence": name,
                "phylo_weight": target[index],
                "prediction_weight": prediction[index],
            }
            for index, name in enumerate(names)
        )

    metrics = pd.DataFrame(per_family_rows)
    predictions = pd.DataFrame(prediction_rows)
    runtimes = pd.DataFrame(runtime_rows)
    metrics.to_csv(output_dir / "metrics_per_family.csv", index=False)
    predictions.to_csv(
        output_dir / "target_and_classical_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    runtimes.to_csv(output_dir / "runtime_per_family.csv", index=False)
    pd.DataFrame(selected_prediction_rows).to_csv(
        output_dir / "panther_selected_clustering_test_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    summary = _aggregate(metrics, seed=seed)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    _aggregate(metrics[metrics["split"].eq("test")], seed=seed).to_csv(
        output_dir / "heldout_test_metrics_summary.csv",
        index=False,
    )
    _stratified_summary(metrics).to_csv(
        output_dir / "metrics_by_size_stratum.csv", index=False
    )
    protocol = {
        "dataset": "PANTHER v19 uniform family sample",
        "families": len(manifest),
        "sequences": int(manifest["ANO"].sum()),
        "primary_rooting": "as_is official PANTHER reconciled root",
        "primary_metric": "macro family phylogenetic_z2",
        "method_selection_on_panther": {
            PANDIT_FROZEN_CLUSTERING: False,
            PANTHER_SELECTED_CLUSTERING: "validation-200 only",
        },
        "panther_selected_clustering": {
            key: (
                float(selected_config[key])
                if key
                in {"threshold", "power", "phylogenetic_z2_mean"}
                else str(selected_config[key])
            )
            for key in (
                "config_id",
                "identity_mode",
                "weighting_mode",
                "threshold",
                "power",
                "phylogenetic_z2_mean",
            )
        },
        "pandit_frozen_clustering_fold_mix": {
            "similarity_adjusted_t0.35_p0.50": 3,
            "identity_neighbors_t0.40_p0.25": 2,
        },
        "exact_overlap_families": int(
            (manifest["exact_sequence_overlap_count"] > 0).sum()
        ),
        "current_pandit_test_used": False,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False, default=json_default)
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate classical weighting on PANTHER")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260802)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_panther_external_study(args.dataset_dir, args.output_dir, args.seed)
    print(
        metrics.groupby("method_name")["phylogenetic_z2"].mean().sort_values()
    )


if __name__ == "__main__":
    main()
