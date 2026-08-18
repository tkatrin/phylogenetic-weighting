from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analysis.distillation import StudentPCAControl, center_embeddings_within_families
from analysis.embedding_feature_study import load_ordered_embeddings
from analysis.phylo_local import gsc94_weights, parse_pandit_families, prepare_tree
from analysis.phylogenetic_weight_metrics import evaluate_phylogenetic_predictions


COMPONENTS = (
    "terminal",
    "internal_2",
    "internal_3_4",
    "internal_5_16",
    "internal_17_64",
    "internal_65_plus",
)


def _component_name(descendant_count: int) -> str:
    if descendant_count <= 2:
        return "internal_2"
    if descendant_count <= 4:
        return "internal_3_4"
    if descendant_count <= 16:
        return "internal_5_16"
    if descendant_count <= 64:
        return "internal_17_64"
    return "internal_65_plus"


def gsc_hierarchy_components(
    newick: str,
    names: list[str],
    total: float,
) -> pd.DataFrame:
    tree = prepare_tree(newick, "midpoint")
    leaves = {leaf.name: leaf for leaf in tree.iter_leaves()}
    if set(leaves) != set(names):
        raise ValueError("Tree leaves and sequence names differ")
    weights = {
        name: max(float(leaves[name].dist), 0.0) for name in names
    }
    contributions = {
        component: {name: 0.0 for name in names} for component in COMPONENTS
    }
    for name in names:
        contributions["terminal"][name] = weights[name]
    for node in tree.traverse("postorder"):
        if node.is_leaf() or node.is_root():
            continue
        descendants = [leaf.name for leaf in node.get_leaves()]
        branch = max(float(node.dist), 0.0)
        if branch <= 0:
            continue
        subtotal = sum(weights[name] for name in descendants)
        if subtotal <= 1e-12:
            allocation = {name: 1.0 / len(descendants) for name in descendants}
        else:
            allocation = {name: weights[name] / subtotal for name in descendants}
        component = _component_name(len(descendants))
        for name in descendants:
            increment = branch * allocation[name]
            weights[name] += increment
            contributions[component][name] += increment
    raw_total = sum(weights.values())
    scale = total / max(raw_total, 1e-12)
    frame = pd.DataFrame({"sequence": names})
    for component in COMPONENTS:
        frame[component] = [
            contributions[component][name] * scale for name in names
        ]
    frame["reconstructed_weight"] = frame[list(COMPONENTS)].sum(axis=1)
    expected = gsc94_weights(newick, "midpoint", total)
    expected_values = np.asarray([expected[name] for name in names])
    if not np.allclose(
        frame["reconstructed_weight"].to_numpy(), expected_values, atol=1e-6
    ):
        raise AssertionError("Hierarchy decomposition does not reproduce GSC94")
    return frame


def _safe_spearman(first: np.ndarray, second: np.ndarray) -> float:
    if np.unique(first).size < 2 or np.unique(second).size < 2:
        return np.nan
    return float(spearmanr(first, second).statistic)


def _embedding_signals(distances: np.ndarray) -> dict[str, np.ndarray]:
    n_sequences = len(distances)
    if n_sequences == 1:
        return {
            "embedding_nearest_distance": np.ones(1),
            **{f"embedding_inverse_density_q{q}": np.ones(1) for q in (10, 25, 50, 75, 90)},
            "embedding_multiscale_mean": np.ones(1),
            "embedding_fine_coarse_contrast": np.zeros(1),
        }
    off_diagonal = distances[np.triu_indices(n_sequences, k=1)]
    quantiles = np.quantile(off_diagonal, [0.10, 0.25, 0.50, 0.75, 0.90])
    nearest = np.where(
        np.eye(n_sequences, dtype=bool), np.inf, distances
    ).min(axis=1)
    normalized_inverse = []
    result = {"embedding_nearest_distance": nearest}
    for label, scale in zip((10, 25, 50, 75, 90), quantiles, strict=True):
        kernel = np.exp(-distances / max(float(scale), 0.005))
        inverse = 1.0 / np.maximum(kernel.sum(axis=1), 1e-12)
        inverse = inverse / max(float(inverse.mean()), 1e-12)
        result[f"embedding_inverse_density_q{label}"] = inverse
        normalized_inverse.append(inverse)
    curve = np.stack(normalized_inverse, axis=1)
    result["embedding_multiscale_mean"] = curve.mean(axis=1)
    result["embedding_fine_coarse_contrast"] = np.log(
        np.maximum(curve[:, 0], 1e-12) / np.maximum(curve[:, -1], 1e-12)
    )
    return result


def analyze(
    rows_path: str | Path,
    embedding_dir: str | Path,
    pandit_path: str | Path,
    folds_path: str | Path,
    stage_cache_root: str | Path,
    output_dir: str | Path,
) -> dict:
    source_rows = pd.read_csv(rows_path)
    test_families = set(
        source_rows.loc[source_rows["split"].eq("test"), "FAM"]
    )
    rows = source_rows[
        source_rows["split"].isin(["train", "validation"])
    ].reset_index(drop=True)
    if rows["FAM"].nunique() != 240 or set(rows["FAM"]) & test_families:
        raise AssertionError("Expected development-240 without test")
    assignments = pd.read_csv(folds_path)
    embeddings = load_ordered_embeddings(rows, embedding_dir)
    centered = center_embeddings_within_families(rows, embeddings)
    families = parse_pandit_families(pandit_path, rows["FAM"].unique())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    component_parts = []
    component_mass_rows = []
    for family_id, group in rows.groupby("FAM", sort=False):
        names = group["sequence"].astype(str).tolist()
        components = gsc_hierarchy_components(
            families[family_id]["APH"], names, len(group)
        )
        components["FAM"] = family_id
        components["ANO"] = len(group)
        components["phylo_weight"] = group["phylo_weight"].to_numpy()
        component_parts.append(components)
        totals = components[list(COMPONENTS)].sum()
        component_mass_rows.append(
            {
                "FAM": family_id,
                "ANO": len(group),
                **{
                    f"{component}_mass_fraction": float(
                        totals[component] / max(totals.sum(), 1e-12)
                    )
                    for component in COMPONENTS
                },
            }
        )
    component_frame = pd.concat(component_parts, ignore_index=True)
    component_frame.to_csv(
        output_dir / "gsc_hierarchy_components_per_sequence.csv.gz",
        index=False,
        compression="gzip",
    )
    component_mass = pd.DataFrame(component_mass_rows)
    component_mass.to_csv(
        output_dir / "gsc_component_mass_by_family.csv", index=False
    )
    cumulative_predictions = []
    active_components = []
    method_names = []
    for component in COMPONENTS:
        active_components.append(component)
        method_name = "gsc_components_" + "_plus_".join(active_components)
        method_names.append(method_name)
        part = component_frame[
            ["FAM", "ANO", "sequence", "phylo_weight"]
        ].copy()
        raw = component_frame[active_components].sum(axis=1)
        raw_sum = raw.groupby(component_frame["FAM"]).transform("sum")
        part["prediction_weight"] = (
            raw
            * component_frame["ANO"].to_numpy(dtype=float)
            / np.maximum(raw_sum.to_numpy(dtype=float), 1e-12)
        )
        part["method_name"] = method_name
        cumulative_predictions.append(part)
    cumulative_evaluation = evaluate_phylogenetic_predictions(
        pd.concat(cumulative_predictions, ignore_index=True),
        {family_id: family["APH"] for family_id, family in families.items()},
        rooting="midpoint",
    )
    cumulative_evaluation.to_csv(
        output_dir / "gsc_cumulative_component_metrics_per_family.csv",
        index=False,
    )
    cumulative_summary = (
        cumulative_evaluation.groupby("method_name", as_index=False)
        .agg(
            normalized_tree_wasserstein=(
                "normalized_tree_wasserstein",
                "mean",
            ),
            mae=("mae", "mean"),
            quantile_balanced_mae=("quantile_balanced_mae", "mean"),
            log_neff_error=("log_neff_error", "mean"),
        )
        .set_index("method_name")
        .loc[method_names]
        .reset_index()
    )
    cumulative_summary.to_csv(
        output_dir / "gsc_cumulative_component_metrics_summary.csv",
        index=False,
    )

    signal_parts = []
    stage_cache_root = Path(stage_cache_root)
    for fold in range(5):
        projector = StudentPCAControl.load(
            stage_cache_root / f"fold_{fold}" / "outer_stage" / "centered_pca256.npz"
        )
        latent = projector.transform(centered)[:, :128].astype(np.float32)
        outer_families = set(
            assignments.loc[
                assignments["outer_fold"].eq(fold)
                & assignments["role"].eq("outer_test"),
                "FAM",
            ]
        )
        for family_id, group in rows[rows["FAM"].isin(outer_families)].groupby(
            "FAM", sort=False
        ):
            index = group.index.to_numpy()
            values = latent[index]
            normalized = values / np.maximum(
                np.linalg.norm(values, axis=1, keepdims=True), 1e-8
            )
            distances = np.clip(1.0 - normalized @ normalized.T, 0.0, 2.0)
            np.fill_diagonal(distances, 0.0)
            signals = _embedding_signals(distances)
            part = pd.DataFrame(signals)
            part["FAM"] = family_id
            part["outer_fold"] = fold
            part["sequence"] = group["sequence"].to_numpy()
            part["phylo_weight"] = group["phylo_weight"].to_numpy()
            signal_parts.append(part)
    signal_frame = pd.concat(signal_parts, ignore_index=True)
    if signal_frame["FAM"].nunique() != 240:
        raise AssertionError("Every development family needs held-out geometry")
    signal_frame = signal_frame.merge(
        component_frame.drop(columns=["ANO", "phylo_weight"]),
        on=["FAM", "sequence"],
        validate="one_to_one",
    )
    signal_frame.to_csv(
        output_dir / "heldout_input_signals_per_sequence.csv.gz",
        index=False,
        compression="gzip",
    )
    signal_columns = [
        "terminal",
        "internal_2",
        "internal_3_4",
        "internal_5_16",
        "internal_17_64",
        "internal_65_plus",
        "embedding_nearest_distance",
        "embedding_inverse_density_q10",
        "embedding_inverse_density_q25",
        "embedding_inverse_density_q50",
        "embedding_inverse_density_q75",
        "embedding_inverse_density_q90",
        "embedding_multiscale_mean",
        "embedding_fine_coarse_contrast",
    ]
    correlation_rows = []
    for family_id, group in signal_frame.groupby("FAM", sort=False):
        target = group["phylo_weight"].to_numpy(dtype=float)
        for signal in signal_columns:
            correlation_rows.append(
                {
                    "FAM": family_id,
                    "ANO": len(group),
                    "signal": signal,
                    "spearman": _safe_spearman(
                        target, group[signal].to_numpy(dtype=float)
                    ),
                }
            )
    correlations = pd.DataFrame(correlation_rows)
    correlations.to_csv(
        output_dir / "signal_correlations_per_family.csv", index=False
    )
    correlation_summary = (
        correlations.groupby("signal", as_index=False)
        .agg(
            families=("spearman", "count"),
            macro_spearman=("spearman", "mean"),
            median_spearman=("spearman", "median"),
        )
        .sort_values("macro_spearman", ascending=False)
    )
    correlation_summary.to_csv(
        output_dir / "signal_correlation_summary.csv", index=False
    )
    component_summary = pd.DataFrame(
        [
            {
                "component": component,
                "macro_family_mass_fraction": component_mass[
                    f"{component}_mass_fraction"
                ].mean(),
                "median_family_mass_fraction": component_mass[
                    f"{component}_mass_fraction"
                ].median(),
            }
            for component in COMPONENTS
        ]
    )
    component_summary.to_csv(
        output_dir / "gsc_component_summary.csv", index=False
    )
    metadata = {
        "families": int(signal_frame["FAM"].nunique()),
        "geometry": "outer-held-out fold-local SaAMPLIFY PCA-128 cosine distance",
        "target": "saved midpoint-rooted GSC94",
        "test_was_used": False,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return {
        "correlation_summary": correlation_summary,
        "component_summary": component_summary,
        "cumulative_summary": cumulative_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--pandit", type=Path, required=True)
    parser.add_argument("--folds-path", type=Path, required=True)
    parser.add_argument("--stage-cache-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(
        args.rows,
        args.embedding_dir,
        args.pandit,
        args.folds_path,
        args.stage_cache_root,
        args.output,
    )
    print(result["component_summary"].to_string(index=False))
    print(result["cumulative_summary"].to_string(index=False))
    print(result["correlation_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
