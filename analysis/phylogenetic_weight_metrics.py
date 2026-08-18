from __future__ import annotations

import math

import numpy as np
import pandas as pd
from ete3 import Tree

from analysis.phylo_local import effective_size, prepare_tree


PHYLOGENETIC_METRIC_NAMES = (
    "tree_wasserstein",
    "normalized_tree_wasserstein",
    "tree_wasserstein_skill",
    "mae",
    "mae_skill",
    "quantile_balanced_mae",
    "quantile_balanced_mae_skill",
    "log_neff_error",
    "mae_zero",
    "mae_low_positive",
    "mae_middle_positive",
    "mae_high_positive",
)

REBALANCING_METRIC_NAMES = (
    "phylogenetic_z2",
    "phylogenetic_z2_skill",
    "phylogenetic_z4",
    "rmse",
    "rmse_skill",
    "representation_weighted_rmse",
    "representation_weighted_rmse_skill",
    *PHYLOGENETIC_METRIC_NAMES,
)


def _probability(weights: np.ndarray) -> np.ndarray:
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("weights must be a non-empty vector")
    if not np.isfinite(values).all():
        raise ValueError("weights must be finite")
    if np.any(values < 0):
        raise ValueError("weights must be non-negative")
    total = float(values.sum())
    if total <= 1e-12:
        raise ValueError("weights must have positive total mass")
    return values / total


def _branch_mass_components(
    tree: Tree,
    names: list[str],
    target_weights: np.ndarray,
    predicted_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    leaves = [leaf.name for leaf in tree.iter_leaves()]
    if len(set(leaves)) != len(leaves):
        raise ValueError("Tree leaf names must be unique")
    if set(names) != set(leaves):
        missing = sorted(set(names) - set(leaves))
        extra = sorted(set(leaves) - set(names))
        raise ValueError(
            f"Tree leaves do not match sequences; missing={missing[:3]}, "
            f"extra={extra[:3]}"
        )
    if len(names) != len(target_weights) or len(names) != len(predicted_weights):
        raise ValueError("One target and prediction are required per sequence")
    target = _probability(target_weights)
    predicted = _probability(predicted_weights)
    target_by_name = dict(zip(names, target, strict=True))
    predicted_by_name = dict(zip(names, predicted, strict=True))
    branch_lengths = []
    target_masses = []
    predicted_masses = []
    for node in tree.iter_descendants():
        branch_length = max(float(node.dist), 0.0)
        if branch_length <= 0:
            continue
        descendants = [leaf.name for leaf in node.iter_leaves()]
        branch_lengths.append(branch_length)
        target_masses.append(
            sum(target_by_name[name] for name in descendants)
        )
        predicted_masses.append(
            sum(predicted_by_name[name] for name in descendants)
        )
    return (
        np.asarray(branch_lengths, dtype=np.float64),
        np.asarray(target_masses, dtype=np.float64),
        np.asarray(predicted_masses, dtype=np.float64),
    )


def _tree_wasserstein_from_components(
    branch_lengths: np.ndarray,
    target_masses: np.ndarray,
    predicted_masses: np.ndarray,
) -> dict[str, float]:
    numerator = float(
        np.sum(branch_lengths * np.abs(target_masses - predicted_masses))
    )
    denominator = float(
        np.sum(branch_lengths * (target_masses + predicted_masses))
    )
    return {
        "tree_wasserstein": numerator,
        "normalized_tree_wasserstein": (
            numerator / denominator if denominator > 1e-12 else math.nan
        ),
    }


def _phylogenetic_zp_from_components(
    branch_lengths: np.ndarray,
    target_masses: np.ndarray,
    predicted_masses: np.ndarray,
    p: float,
) -> float:
    total_tree_length = float(branch_lengths.sum())
    if total_tree_length <= 1e-12:
        return math.nan
    powered_error = float(
        np.sum(
            branch_lengths * np.abs(target_masses - predicted_masses) ** p
        )
    )
    return float((powered_error / total_tree_length) ** (1.0 / p))


def tree_wasserstein(
    tree: Tree,
    names: list[str],
    target_weights: np.ndarray,
    predicted_weights: np.ndarray,
) -> dict[str, float]:
    """Tree earth-mover distance and its normalized weighted-UniFrac form."""
    components = _branch_mass_components(
        tree, names, target_weights, predicted_weights
    )
    return _tree_wasserstein_from_components(*components)


def phylogenetic_zp(
    tree: Tree,
    names: list[str],
    target_weights: np.ndarray,
    predicted_weights: np.ndarray,
    p: float,
) -> float:
    """Length-standardized phylogenetic Zolotarev ``Z_p`` distance.

    This is the discrete-tree form of Evans and Matsen's Lp family:
    the descendant-clade mass discrepancy is raised to ``p`` on every
    branch. Dividing branch lengths by total tree length makes the result
    comparable across the differently scaled family trees used here.

    ``p=1`` is the total-tree-length-standardized raw Tree-Wasserstein.
    ``p=2`` is not Wasserstein-2; it is the phylogenetic L2/Z2 distance.
    """
    if not np.isfinite(p) or p < 1:
        raise ValueError("p must be finite and at least one")
    components = _branch_mass_components(
        tree, names, target_weights, predicted_weights
    )
    return _phylogenetic_zp_from_components(*components, p=p)


def representation_weighted_rmse(
    target_weights: np.ndarray,
    predicted_weights: np.ndarray,
) -> float:
    """Raw-weight RMSE emphasizing sequences with high target mass."""
    target = np.asarray(target_weights, dtype=np.float64)
    predicted = np.asarray(predicted_weights, dtype=np.float64)
    if target.shape != predicted.shape or target.ndim != 1:
        raise ValueError("target and prediction must be aligned vectors")
    target_mass = _probability(target)
    return float(np.sqrt(np.sum(target_mass * (target - predicted) ** 2)))


def _target_strata(target: np.ndarray) -> dict[str, np.ndarray]:
    target = np.asarray(target, dtype=np.float64)
    zero = target <= 1e-12
    positive_values = target[~zero]
    if not len(positive_values):
        return {"zero": zero}
    low_threshold = float(np.quantile(positive_values, 0.10))
    high_threshold = float(np.quantile(positive_values, 0.90))
    low = (~zero) & (target <= low_threshold)
    high = (~zero) & (target >= high_threshold)
    middle = (~zero) & ~(low | high)
    return {
        "zero": zero,
        "low_positive": low,
        "middle_positive": middle,
        "high_positive": high,
    }


def quantile_balanced_absolute_error(
    target_weights: np.ndarray,
    predicted_weights: np.ndarray,
) -> dict[str, float]:
    target = np.asarray(target_weights, dtype=np.float64)
    predicted = np.asarray(predicted_weights, dtype=np.float64)
    if target.shape != predicted.shape or target.ndim != 1:
        raise ValueError("target and prediction must be aligned vectors")
    absolute = np.abs(target - predicted)
    result: dict[str, float] = {}
    available = []
    for name, mask in _target_strata(target).items():
        value = float(absolute[mask].mean()) if mask.any() else math.nan
        result[f"mae_{name}"] = value
        if np.isfinite(value):
            available.append(value)
    result["quantile_balanced_mae"] = (
        float(np.mean(available)) if available else math.nan
    )
    return result


def log_neff_error(
    target_weights: np.ndarray,
    predicted_weights: np.ndarray,
) -> float:
    target_neff = effective_size(np.asarray(target_weights, dtype=np.float64))
    predicted_neff = effective_size(
        np.asarray(predicted_weights, dtype=np.float64)
    )
    if min(target_neff, predicted_neff) <= 0 or not np.isfinite(
        [target_neff, predicted_neff]
    ).all():
        return math.nan
    return float(abs(np.log(predicted_neff / target_neff)))


def evaluate_phylogenetic_family(
    tree: Tree,
    names: list[str],
    target_weights: np.ndarray,
    predicted_weights: np.ndarray,
) -> dict[str, float | int]:
    target = np.asarray(target_weights, dtype=np.float64)
    predicted = np.asarray(predicted_weights, dtype=np.float64)
    if target.shape != predicted.shape or target.shape != (len(names),):
        raise ValueError("Names, targets and predictions must align")
    uniform = np.ones(len(target), dtype=np.float64)
    predicted_components = _branch_mass_components(
        tree, names, target, predicted
    )
    uniform_components = _branch_mass_components(tree, names, target, uniform)
    z2 = _phylogenetic_zp_from_components(*predicted_components, p=2)
    uniform_z2 = _phylogenetic_zp_from_components(*uniform_components, p=2)
    z4 = _phylogenetic_zp_from_components(*predicted_components, p=4)
    tree_error = _tree_wasserstein_from_components(*predicted_components)
    uniform_tree_error = _tree_wasserstein_from_components(*uniform_components)
    mae = float(np.mean(np.abs(target - predicted)))
    uniform_mae = float(np.mean(np.abs(target - uniform)))
    rmse = float(np.sqrt(np.mean((target - predicted) ** 2)))
    uniform_rmse = float(np.sqrt(np.mean((target - uniform) ** 2)))
    weighted_rmse = representation_weighted_rmse(target, predicted)
    uniform_weighted_rmse = representation_weighted_rmse(target, uniform)
    strata = quantile_balanced_absolute_error(target, predicted)
    uniform_strata = quantile_balanced_absolute_error(target, uniform)
    normalized_tree = tree_error["normalized_tree_wasserstein"]
    normalized_uniform_tree = uniform_tree_error[
        "normalized_tree_wasserstein"
    ]
    return {
        "phylogenetic_z2": z2,
        "uniform_phylogenetic_z2": uniform_z2,
        "phylogenetic_z2_skill": (
            1.0 - z2 / uniform_z2 if uniform_z2 > 1e-12 else math.nan
        ),
        "phylogenetic_z4": z4,
        **tree_error,
        "uniform_normalized_tree_wasserstein": normalized_uniform_tree,
        "tree_wasserstein_skill": (
            1.0 - normalized_tree / normalized_uniform_tree
            if normalized_uniform_tree > 1e-12
            else math.nan
        ),
        "mae": mae,
        "uniform_mae": uniform_mae,
        "mae_skill": (
            1.0 - mae / uniform_mae if uniform_mae > 1e-12 else math.nan
        ),
        "rmse": rmse,
        "uniform_rmse": uniform_rmse,
        "rmse_skill": (
            1.0 - rmse / uniform_rmse if uniform_rmse > 1e-12 else math.nan
        ),
        "representation_weighted_rmse": weighted_rmse,
        "uniform_representation_weighted_rmse": uniform_weighted_rmse,
        "representation_weighted_rmse_skill": (
            1.0 - weighted_rmse / uniform_weighted_rmse
            if uniform_weighted_rmse > 1e-12
            else math.nan
        ),
        **strata,
        "uniform_quantile_balanced_mae": uniform_strata[
            "quantile_balanced_mae"
        ],
        "quantile_balanced_mae_skill": (
            1.0
            - strata["quantile_balanced_mae"]
            / uniform_strata["quantile_balanced_mae"]
            if uniform_strata["quantile_balanced_mae"] > 1e-12
            else math.nan
        ),
        "log_neff_error": log_neff_error(target, predicted),
        "target_neff": effective_size(target),
        "predicted_neff": effective_size(predicted),
        "target_zero_count": int((target <= 1e-12).sum()),
        "prediction_sum_error": float(abs(predicted.sum() - len(predicted))),
    }


def evaluate_phylogenetic_predictions(
    predictions: pd.DataFrame,
    family_newicks: dict[str, str],
    rooting: str = "midpoint",
) -> pd.DataFrame:
    required = {
        "method_name",
        "FAM",
        "ANO",
        "sequence",
        "phylo_weight",
        "prediction_weight",
    }
    missing = required - set(predictions)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    rows = []
    for (method_name, family_id), group in predictions.groupby(
        ["method_name", "FAM"],
        sort=False,
    ):
        if family_id not in family_newicks:
            raise KeyError(f"Missing reference tree for {family_id}")
        tree = prepare_tree(family_newicks[family_id], rooting)
        metrics = evaluate_phylogenetic_family(
            tree,
            group["sequence"].astype(str).tolist(),
            group["phylo_weight"].to_numpy(dtype=np.float64),
            group["prediction_weight"].to_numpy(dtype=np.float64),
        )
        rows.append(
            {
                "method_name": method_name,
                "FAM": family_id,
                "ANO": int(group["ANO"].iloc[0]),
                **metrics,
            }
        )
    return pd.DataFrame(rows)
