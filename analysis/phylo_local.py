from __future__ import annotations

import gzip
import json
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ete3 import Tree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from scipy.stats import kendalltau, spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


GAP_BYTES = {ord("-"), ord(".")}
DENSITY_FEATURE_NAMES = [
    "mean_distance_all",
    "std_distance_all",
    "nearest_1",
    "nearest_2",
    "mean_knn_3",
    "mean_knn_5",
    "mean_knn_10",
    "kernel_density_5",
    "inv_kernel_density_5",
    "mean_distance_all_rank",
    "nearest_1_rank",
    "mean_knn_3_rank",
    "mean_knn_5_rank",
    "mean_knn_10_rank",
    "kernel_density_5_rank",
    "inv_kernel_density_5_rank",
]
METRIC_NAMES = [
    "spearman",
    "kendall",
    "mae",
    "rmse",
    "ndcg_k",
    "topk",
    "neff_err",
    "js",
]


def json_default(value):
    """Convert NumPy scalars and paths in persisted analysis metadata."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


@dataclass(frozen=True)
class StudyPaths:
    result_root: Path
    pandit_path: Path
    embedding_dir: Path
    output_dir: Path

    @classmethod
    def from_result_root(
        cls,
        result_root: str | Path,
        output_dir: str | Path,
    ) -> "StudyPaths":
        result_root = Path(result_root)
        return cls(
            result_root=result_root,
            pandit_path=result_root.parent / "Pandit17.0.gz",
            embedding_dir=result_root / "embeddings" / "esmc_300m",
            output_dir=Path(output_dir),
        )


def load_study_tables(paths: StudyPaths) -> dict[str, pd.DataFrame | dict]:
    result_dir = paths.result_root / "results"
    if not result_dir.exists():
        raise FileNotFoundError(result_dir)
    paths.output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "weights": pd.read_csv(result_dir / "gsc94_weights.csv"),
        "split": pd.read_csv(result_dir / "family_split.csv"),
        "test_predictions": pd.read_csv(result_dir / "test_predictions.csv"),
        "test_eval": pd.read_csv(result_dir / "test_per_family_eval.csv"),
        "validation_selection": pd.read_csv(
            result_dir / "validation_model_selection.csv"
        ),
        "manifest": json.loads((result_dir / "manifest.json").read_text()),
    }


def parse_pandit_families(
    path: str | Path,
    selected_families: Iterable[str],
) -> dict[str, dict]:
    selected = set(selected_families)
    families: dict[str, dict] = {}
    current: dict | None = None
    current_name: str | None = None
    with gzip.open(path, "rt", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if not line:
                continue
            tag = line[:3]
            value = line[5:].strip() if len(line) > 5 else ""
            if tag == "FAM":
                if current is not None and current["FAM"] in selected:
                    families[current["FAM"]] = current
                current = {"FAM": value, "ASQ": {}}
                current_name = None
            elif current is not None:
                if tag in {"PID", "DES", "APH"}:
                    current[tag] = value
                elif tag in {"ANO", "ALN"}:
                    current[tag] = int(value)
                elif tag == "NAM":
                    current_name = value
                elif tag == "ASQ" and current_name is not None:
                    current["ASQ"][current_name] = value.upper().replace(".", "-")
        if current is not None and current["FAM"] in selected:
            families[current["FAM"]] = current
    missing = selected - set(families)
    if missing:
        raise ValueError(f"Missing PANDIT families: {sorted(missing)[:5]}")
    return families


def normalize_weights(values: np.ndarray, total: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = np.clip(values, 0.0, None)
    current = float(values.sum())
    if not np.isfinite(current) or current <= 1e-12:
        return np.full(len(values), total / max(len(values), 1))
    return values * total / current


def normalize_prediction_by_family(
    frame: pd.DataFrame,
    raw_prediction: np.ndarray,
) -> np.ndarray:
    frame = frame.reset_index(drop=True)
    result = np.zeros(len(frame), dtype=float)
    for _, group in frame.groupby("FAM", sort=False):
        index = group.index.to_numpy()
        result[index] = normalize_weights(raw_prediction[index], len(group))
    return result


def _distribution(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=float), 0.0, None)
    total = float(values.sum())
    if total <= 1e-12:
        return np.full(len(values), 1.0 / max(len(values), 1))
    return values / total


def effective_size(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    denominator = float(np.sum(values**2))
    return float(values.sum() ** 2 / denominator) if denominator > 1e-12 else math.nan


def evaluate_family(
    true_weight: np.ndarray,
    predicted_weight: np.ndarray,
    top_k: int = 10,
) -> dict[str, float | int]:
    true_weight = np.asarray(true_weight, dtype=float)
    predicted_weight = np.asarray(predicted_weight, dtype=float)
    mask = np.isfinite(true_weight) & np.isfinite(predicted_weight)
    true_weight = true_weight[mask]
    predicted_weight = predicted_weight[mask]
    n = len(true_weight)
    result: dict[str, float | int] = {"n": n}

    variable = (
        n >= 3
        and np.std(true_weight) > 1e-12
        and np.std(predicted_weight) > 1e-12
    )
    result["spearman"] = (
        float(spearmanr(true_weight, predicted_weight).statistic)
        if variable
        else math.nan
    )
    result["kendall"] = (
        float(kendalltau(true_weight, predicted_weight).statistic)
        if variable
        else math.nan
    )
    result["mae"] = float(np.mean(np.abs(true_weight - predicted_weight)))
    result["rmse"] = float(np.sqrt(np.mean((true_weight - predicted_weight) ** 2)))

    k = min(top_k, n)
    if k:
        true_order = np.argsort(-true_weight)[:k]
        pred_order = np.argsort(-predicted_weight)[:k]
        discount = 1.0 / np.log2(np.arange(2, k + 2))
        ideal = float(np.sum(true_weight[true_order] * discount))
        observed = float(np.sum(true_weight[pred_order] * discount))
        result["ndcg_k"] = observed / ideal if ideal > 1e-12 else math.nan
        result["topk"] = len(set(true_order) & set(pred_order)) / k
    else:
        result["ndcg_k"] = math.nan
        result["topk"] = math.nan

    true_neff = effective_size(true_weight)
    pred_neff = effective_size(predicted_weight)
    result["neff_err"] = (
        abs(pred_neff - true_neff) / true_neff
        if np.isfinite(true_neff) and true_neff > 1e-12
        else math.nan
    )

    p = _distribution(true_weight) + 1e-12
    q = _distribution(predicted_weight) + 1e-12
    p /= p.sum()
    q /= q.sum()
    midpoint = 0.5 * (p + q)
    result["js"] = float(
        0.5 * np.sum(p * np.log2(p / midpoint))
        + 0.5 * np.sum(q * np.log2(q / midpoint))
    )
    return result


def evaluate_prediction_frame(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    method_name: str,
) -> pd.DataFrame:
    frame = frame.reset_index(drop=True)
    rows = []
    for family_id, group in frame.groupby("FAM", sort=False):
        index = group.index.to_numpy()
        metrics = evaluate_family(
            group["phylo_weight"].to_numpy(),
            prediction[index],
        )
        metrics.update(
            FAM=family_id,
            ANO=int(group["ANO"].iloc[0]),
            method_name=method_name,
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def aggregate_evaluation(evaluation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method_name, group in evaluation.groupby("method_name"):
        row: dict[str, float | int | str] = {
            "method_name": method_name,
            "n_families": group["FAM"].nunique(),
        }
        for metric in METRIC_NAMES:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_median"] = group[metric].median()
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        "spearman_mean",
        ascending=False,
        na_position="last",
    )


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 4000,
    seed: int = 42,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return (
        float(values.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def paired_bootstrap(
    evaluation: pd.DataFrame,
    first: str,
    second: str,
    metric: str = "spearman",
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, float | int | str]:
    wide = evaluation.pivot(index="FAM", columns="method_name", values=metric)
    differences = (wide[first] - wide[second]).dropna()
    mean, low, high = bootstrap_mean_ci(differences, n_boot=n_boot, seed=seed)
    return {
        "first": first,
        "second": second,
        "metric": metric,
        "n_families": len(differences),
        "mean_delta": mean,
        "ci_2.5": low,
        "ci_97.5": high,
        "median_delta": float(differences.median()),
        "win_rate": float((differences > 0).mean()),
    }


def alignment_matrix(
    alignment: dict[str, str],
    names: list[str],
) -> np.ndarray:
    sequences = [alignment[name].replace(".", "-") for name in names]
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1:
        raise ValueError(f"Alignment lengths differ: {sorted(lengths)[:3]}")
    length = lengths.pop()
    payload = "".join(sequences).encode("ascii")
    return np.frombuffer(payload, dtype=np.uint8).reshape(len(names), length)


def henikoff_weights(encoded_alignment: np.ndarray) -> np.ndarray:
    n_sequences, alignment_length = encoded_alignment.shape
    raw = np.zeros(n_sequences, dtype=float)
    for position in range(alignment_length):
        column = encoded_alignment[:, position]
        valid = ~np.isin(column, list(GAP_BYTES))
        if not valid.any():
            continue
        symbols, inverse, counts = np.unique(
            column[valid],
            return_inverse=True,
            return_counts=True,
        )
        raw[valid] += 1.0 / (len(symbols) * counts[inverse])
    return normalize_weights(raw, n_sequences)


def aligned_identity_matrix(encoded_alignment: np.ndarray) -> np.ndarray:
    # DCA convention: Hamming identity across the full aligned length, with
    # gap treated as the 21st state.
    distance = squareform(pdist(encoded_alignment, metric="hamming"))
    identity = 1.0 - distance
    np.fill_diagonal(identity, 1.0)
    return identity.astype(np.float32, copy=False)


def identity_neighbor_weights(
    identity: np.ndarray,
    threshold: float,
) -> np.ndarray:
    counts = np.sum(identity >= threshold, axis=1)
    raw = 1.0 / np.maximum(counts, 1)
    return normalize_weights(raw, len(raw))


def similarity_adjusted_weights(
    identity: np.ndarray,
    threshold: float,
) -> np.ndarray:
    contribution = np.clip(
        (identity - threshold) / max(1.0 - threshold, 1e-12),
        0.0,
        1.0,
    )
    raw = 1.0 / np.maximum(contribution.sum(axis=1), 1e-12)
    return normalize_weights(raw, len(raw))


def component_weights(
    identity: np.ndarray,
    threshold: float,
) -> np.ndarray:
    adjacency = csr_matrix(identity >= threshold)
    _, labels = connected_components(adjacency, directed=False)
    counts = np.bincount(labels)
    raw = 1.0 / counts[labels]
    return normalize_weights(raw, len(raw))


def _family_target_frame(
    target_weights: pd.DataFrame,
    family_id: str,
) -> pd.DataFrame:
    return target_weights[target_weights["FAM"] == family_id].reset_index(drop=True)


def run_classical_benchmark(
    target_weights: pd.DataFrame,
    split_manifest: pd.DataFrame,
    families: dict[str, dict],
    existing_test_evaluation: pd.DataFrame,
    output_dir: str | Path,
    identity_thresholds: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
    component_thresholds: tuple[float, ...] = (
        0.3,
        0.4,
        0.5,
        0.6,
        0.62,
        0.7,
        0.8,
    ),
) -> dict[str, pd.DataFrame | dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_by_family = split_manifest.set_index("FAM")["split"].to_dict()
    selected_families = {
        family_id
        for family_id, split in split_by_family.items()
        if split in {"validation", "test"}
    }

    predictions = []
    timings = []
    for position, family_id in enumerate(sorted(selected_families), start=1):
        started = time.perf_counter()
        target = _family_target_frame(target_weights, family_id)
        names = target["sequence"].tolist()
        encoded = alignment_matrix(families[family_id]["ASQ"], names)
        identity = aligned_identity_matrix(encoded)
        method_values: dict[str, np.ndarray] = {
            "uniform": np.ones(len(target), dtype=float),
            "henikoff": henikoff_weights(encoded),
        }
        for threshold in identity_thresholds:
            method_values[f"identity_neighbor_t{threshold:.2f}"] = (
                identity_neighbor_weights(identity, threshold)
            )
            method_values[f"similarity_adjusted_t{threshold:.2f}"] = (
                similarity_adjusted_weights(identity, threshold)
            )
        for threshold in component_thresholds:
            method_values[f"connected_component_t{threshold:.2f}"] = (
                component_weights(identity, threshold)
            )

        for method_name, values in method_values.items():
            part = target[
                ["FAM", "ANO", "sequence", "phylo_weight"]
            ].copy()
            part["split"] = split_by_family[family_id]
            part["method_name"] = method_name
            part["prediction_weight"] = values
            predictions.append(part)
        timings.append(
            {
                "FAM": family_id,
                "ANO": len(target),
                "alignment_length": encoded.shape[1],
                "seconds": time.perf_counter() - started,
            }
        )
        if position % 20 == 0:
            print(f"classical baselines: {position}/{len(selected_families)}")

    prediction_frame = pd.concat(predictions, ignore_index=True)
    evaluation_parts = []
    for (split, method), group in prediction_frame.groupby(
        ["split", "method_name"]
    ):
        evaluation = evaluate_prediction_frame(
            group,
            group["prediction_weight"].to_numpy(),
            method,
        )
        evaluation["split"] = split
        evaluation_parts.append(evaluation)
    evaluation = pd.concat(evaluation_parts, ignore_index=True)

    validation = evaluation[evaluation["split"] == "validation"]
    validation_summary = aggregate_evaluation(validation)
    categories = {
        "identity_neighbor": r"^identity_neighbor_",
        "similarity_adjusted": r"^similarity_adjusted_",
        "connected_component": r"^connected_component_",
    }
    selected: dict[str, str] = {"henikoff": "henikoff", "uniform": "uniform"}
    for category, pattern in categories.items():
        candidates = validation_summary[
            validation_summary["method_name"].str.contains(pattern, regex=True)
        ]
        selected[category] = candidates.iloc[0]["method_name"]

    test = evaluation[
        (evaluation["split"] == "test")
        & evaluation["method_name"].isin(selected.values())
    ].copy()
    existing = existing_test_evaluation.copy()
    existing["split"] = "test"
    combined_test = pd.concat([test, existing], ignore_index=True, sort=False)
    combined_summary = aggregate_evaluation(combined_test)

    plm_name = (
        existing.loc[
            existing["method_name"] != "unsupervised_inverse_density",
            "method_name",
        ]
        .drop_duplicates()
        .iloc[0]
    )
    classical_candidates = [
        selected["identity_neighbor"],
        selected["similarity_adjusted"],
        selected["connected_component"],
        "henikoff",
    ]
    best_classical = validation_summary[
        validation_summary["method_name"].isin(classical_candidates)
    ].iloc[0]["method_name"]
    comparison = paired_bootstrap(
        combined_test,
        plm_name,
        best_classical,
    )

    prediction_frame.to_csv(
        output_dir / "classical_predictions_validation_test.csv.gz",
        index=False,
        compression="gzip",
    )
    evaluation.to_csv(output_dir / "classical_per_family_eval.csv", index=False)
    validation_summary.to_csv(
        output_dir / "classical_validation_selection.csv",
        index=False,
    )
    combined_test.to_csv(
        output_dir / "combined_test_per_family_eval.csv",
        index=False,
    )
    combined_summary.to_csv(
        output_dir / "combined_test_summary.csv",
        index=False,
    )
    pd.DataFrame(timings).to_csv(
        output_dir / "classical_runtime_by_family.csv",
        index=False,
    )
    (output_dir / "classical_selected.json").write_text(
        json.dumps(
            {
                "selected_on_validation": selected,
                "plm_method": plm_name,
                "best_classical_selected_on_validation": best_classical,
                "paired_plm_vs_best_classical": comparison,
                "identity_definition": (
                    "fraction of identical states across full aligned length; "
                    "gap is treated as the 21st state"
                ),
            },
            indent=2,
            default=json_default,
        )
    )
    return {
        "predictions": prediction_frame,
        "evaluation": evaluation,
        "validation_summary": validation_summary,
        "selected": selected,
        "combined_test": combined_test,
        "combined_summary": combined_summary,
        "comparison": comparison,
        "timings": pd.DataFrame(timings),
    }


def _normalize_tree_weights(
    weights: dict[str, float],
    total: float,
) -> dict[str, float]:
    names = list(weights)
    normalized = normalize_weights(
        np.asarray([weights[name] for name in names]),
        total,
    )
    return dict(zip(names, normalized, strict=True))


def prepare_tree(newick: str, rooting: str) -> Tree:
    tree = Tree(newick, format=1)
    if rooting == "midpoint" and len(tree) > 2:
        outgroup = tree.get_midpoint_outgroup()
        if outgroup is None:
            raise ValueError("Could not determine midpoint outgroup")
        tree.set_outgroup(outgroup)
    elif rooting == "first_leaf" and len(tree) > 2:
        first = min(tree.iter_leaves(), key=lambda node: node.name)
        tree.set_outgroup(first)
    elif rooting != "as_is":
        raise ValueError(rooting)
    return tree


def gsc94_weights(
    newick: str,
    rooting: str,
    total: float,
) -> dict[str, float]:
    tree = prepare_tree(newick, rooting)
    leaves = list(tree.iter_leaves())
    weights = {leaf.name: max(float(leaf.dist), 0.0) for leaf in leaves}
    for node in tree.traverse("postorder"):
        if node.is_leaf() or node.is_root():
            continue
        descendants = node.get_leaves()
        branch = max(float(node.dist), 0.0)
        if branch <= 0:
            continue
        subtotal = sum(weights[leaf.name] for leaf in descendants)
        if subtotal <= 1e-12:
            increment = branch / len(descendants)
            for leaf in descendants:
                weights[leaf.name] += increment
        else:
            for leaf in descendants:
                weights[leaf.name] += (
                    branch * weights[leaf.name] / subtotal
                )
    return _normalize_tree_weights(weights, total)


def run_rooting_sensitivity(
    target_weights: pd.DataFrame,
    families: dict[str, dict],
    output_dir: str | Path,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    rows = []
    for family_id, target in target_weights.groupby("FAM", sort=False):
        names = target["sequence"].tolist()
        midpoint = gsc94_weights(
            families[family_id]["APH"],
            "midpoint",
            len(target),
        )
        as_is = gsc94_weights(
            families[family_id]["APH"],
            "as_is",
            len(target),
        )
        first_leaf = gsc94_weights(
            families[family_id]["APH"],
            "first_leaf",
            len(target),
        )
        saved = target["phylo_weight"].to_numpy()
        midpoint_values = np.asarray([midpoint[name] for name in names])
        as_is_values = np.asarray([as_is[name] for name in names])
        first_values = np.asarray([first_leaf[name] for name in names])
        if not np.allclose(saved, midpoint_values, atol=1e-8):
            raise AssertionError(f"Saved midpoint target mismatch: {family_id}")
        rows.append(
            {
                "FAM": family_id,
                "ANO": len(target),
                "midpoint_vs_as_is_spearman": spearmanr(
                    midpoint_values, as_is_values
                ).statistic,
                "midpoint_vs_first_leaf_spearman": spearmanr(
                    midpoint_values, first_values
                ).statistic,
                "midpoint_vs_as_is_mae": np.mean(
                    np.abs(midpoint_values - as_is_values)
                ),
                "midpoint_vs_first_leaf_mae": np.mean(
                    np.abs(midpoint_values - first_values)
                ),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "rooting_sensitivity.csv", index=False)
    return result


def cosine_distance_features(embedding: np.ndarray) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(embedding, axis=1, keepdims=True)
    normalized = embedding / np.maximum(norm, 1e-12)
    distance = 1.0 - normalized @ normalized.T
    np.fill_diagonal(distance, np.inf)
    sorted_distance = np.sort(distance, axis=1)[:, : min(20, len(embedding) - 1)]
    all_distance = distance.copy()
    np.fill_diagonal(all_distance, np.nan)

    k = min(5, len(embedding) - 1)
    sigma = max(float(np.median(sorted_distance[:, :k])), 1e-6)
    density = np.exp(
        -(sorted_distance[:, :k] ** 2) / (2 * sigma**2)
    ).sum(axis=1)

    raw = {
        "mean_distance_all": np.nanmean(all_distance, axis=1),
        "std_distance_all": np.nanstd(all_distance, axis=1),
        "nearest_1": sorted_distance[:, 0],
        "nearest_2": sorted_distance[:, min(1, sorted_distance.shape[1] - 1)],
        "mean_knn_3": sorted_distance[:, : min(3, sorted_distance.shape[1])].mean(
            axis=1
        ),
        "mean_knn_5": sorted_distance[:, : min(5, sorted_distance.shape[1])].mean(
            axis=1
        ),
        "mean_knn_10": sorted_distance[
            :, : min(10, sorted_distance.shape[1])
        ].mean(axis=1),
        "kernel_density_5": density,
        "inv_kernel_density_5": 1.0 / (density + 1e-8),
    }
    result = pd.DataFrame(raw)
    rank_columns = [
        "mean_distance_all",
        "nearest_1",
        "mean_knn_3",
        "mean_knn_5",
        "mean_knn_10",
        "kernel_density_5",
        "inv_kernel_density_5",
    ]
    for column in rank_columns:
        result[f"{column}_rank"] = (
            result[column].rank(method="average") - 1
        ) / max(len(result) - 1, 1)
    return result[DENSITY_FEATURE_NAMES].to_numpy(dtype=np.float32)


def prepare_model_sweep_features(
    target_weights: pd.DataFrame,
    split_manifest: pd.DataFrame,
    embedding_dir: str | Path,
    output_dir: str | Path,
    pca_components: int = 64,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "model_sweep_features.npz"
    meta_path = output_dir / "model_sweep_rows.csv.gz"
    info_path = output_dir / "model_sweep_feature_info.json"
    if cache_path.exists() and meta_path.exists() and info_path.exists():
        cached = np.load(cache_path)
        features = {key: cached[key] for key in cached.files}
        return (
            pd.read_csv(meta_path),
            features,
            json.loads(info_path.read_text()),
        )

    embedding_dir = Path(embedding_dir)
    split_by_family = split_manifest.set_index("FAM")["split"].to_dict()
    development_families = {
        family_id
        for family_id, split in split_by_family.items()
        if split in {"train", "validation"}
    }
    rows = target_weights[
        target_weights["FAM"].isin(development_families)
    ].copy()
    rows["split"] = rows["FAM"].map(split_by_family)
    rows = rows.reset_index(drop=True)

    all_embeddings = []
    all_density = []
    ordered_parts = []
    for position, family_id in enumerate(
        rows["FAM"].drop_duplicates(),
        start=1,
    ):
        target = rows[rows["FAM"] == family_id].copy()
        names = pd.read_csv(
            embedding_dir / f"{family_id}_names.csv"
        )["sequence"].tolist()
        embedding = np.load(
            embedding_dir / f"{family_id}_embeddings.npy"
        ).astype(np.float32)
        index = {name: i for i, name in enumerate(names)}
        order = [index[name] for name in target["sequence"]]
        embedding = embedding[order]
        all_embeddings.append(embedding)
        all_density.append(cosine_distance_features(embedding))
        ordered_parts.append(target)
        if position % 50 == 0:
            print(f"model features: {position}/{len(development_families)}")

    rows = pd.concat(ordered_parts, ignore_index=True)
    embedding = np.vstack(all_embeddings).astype(np.float32)
    density = np.vstack(all_density).astype(np.float32)
    train_mask = rows["split"].eq("train").to_numpy()

    embedding_scaler = StandardScaler()
    train_scaled = embedding_scaler.fit_transform(embedding[train_mask])
    pca = PCA(
        n_components=pca_components,
        svd_solver="randomized",
        random_state=seed,
    )
    pca.fit(train_scaled)
    pca_features = np.empty(
        (len(embedding), pca_components),
        dtype=np.float32,
    )
    batch_size = 4096
    for start in range(0, len(embedding), batch_size):
        stop = min(start + batch_size, len(embedding))
        scaled = embedding_scaler.transform(embedding[start:stop])
        pca_features[start:stop] = pca.transform(scaled).astype(np.float32)

    features = {
        "density": density,
        "pca": pca_features,
        "pca_density": np.hstack([density, pca_features]).astype(np.float32),
    }
    info = {
        "pca_components": pca_components,
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "fit_families": int(rows.loc[train_mask, "FAM"].nunique()),
        "validation_families": int(
            rows.loc[~train_mask, "FAM"].nunique()
        ),
        "feature_names": {
            "density": DENSITY_FEATURE_NAMES,
            "pca": [f"pca_{index}" for index in range(pca_components)],
            "pca_density": DENSITY_FEATURE_NAMES
            + [f"pca_{index}" for index in range(pca_components)],
        },
    }
    np.savez_compressed(cache_path, **features)
    rows.to_csv(meta_path, index=False, compression="gzip")
    info_path.write_text(json.dumps(info, indent=2))
    return rows, features, info


def family_balanced_sample_weight(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("FAM")["FAM"].transform("size").to_numpy()
    return 1.0 / counts


def _fit_with_sample_weight(model, x, y, sample_weight):
    if hasattr(model, "steps"):
        final_name = model.steps[-1][0]
        model.fit(x, y, **{f"{final_name}__sample_weight": sample_weight})
    else:
        model.fit(x, y, sample_weight=sample_weight)
    return model


def model_registry(seed: int = 42) -> dict[str, Callable[[], object]]:
    return {
        "ridge_a10": lambda: make_pipeline(
            StandardScaler(), Ridge(alpha=10.0)
        ),
        "ridge_a100": lambda: make_pipeline(
            StandardScaler(), Ridge(alpha=100.0)
        ),
        "elasticnet": lambda: make_pipeline(
            StandardScaler(),
            ElasticNet(
                alpha=0.001,
                l1_ratio=0.05,
                max_iter=10000,
                random_state=seed,
            ),
        ),
        "hist_gb_shallow": lambda: HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=seed,
        ),
        "hist_gb": lambda: HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=250,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=seed,
        ),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=120,
            min_samples_leaf=5,
            max_features=0.7,
            n_jobs=-1,
            random_state=seed,
        ),
        "extra_trees": lambda: ExtraTreesRegressor(
            n_estimators=120,
            min_samples_leaf=5,
            max_features=0.7,
            n_jobs=-1,
            random_state=seed,
        ),
    }


def run_model_sweep(
    rows: pd.DataFrame,
    feature_sets: dict[str, np.ndarray],
    feature_info: dict,
    output_dir: str | Path,
    seed: int = 42,
) -> dict[str, pd.DataFrame | dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_mask = rows["split"].eq("train").to_numpy()
    validation_mask = rows["split"].eq("validation").to_numpy()
    if rows.loc[train_mask, "FAM"].nunique() != 180:
        raise AssertionError("Model sweep must use exactly 180 train families")
    if rows.loc[validation_mask, "FAM"].nunique() != 60:
        raise AssertionError("Model sweep must use exactly 60 validation families")
    if rows["split"].eq("test").any():
        raise AssertionError("Test rows must not enter exploratory model sweep")

    y_train = np.log(
        np.clip(
            rows.loc[train_mask, "phylo_weight"].to_numpy(dtype=float),
            1e-8,
            None,
        )
    )
    sample_weight = family_balanced_sample_weight(rows.loc[train_mask])
    registry = model_registry(seed)
    summaries = []
    evaluation_parts = []
    prediction_parts = []
    for feature_set, matrix in feature_sets.items():
        x_train = matrix[train_mask]
        x_validation = matrix[validation_mask]
        validation_rows = rows.loc[validation_mask].reset_index(drop=True)
        for model_name, factory in registry.items():
            started = time.perf_counter()
            model = _fit_with_sample_weight(
                factory(),
                x_train,
                y_train,
                sample_weight,
            )
            raw = np.exp(np.clip(model.predict(x_validation), -20, 20))
            prediction = normalize_prediction_by_family(validation_rows, raw)
            method_name = f"{model_name}__{feature_set}"
            evaluation = evaluate_prediction_frame(
                validation_rows,
                prediction,
                method_name,
            )
            evaluation["model_name"] = model_name
            evaluation["feature_set"] = feature_set
            evaluation_parts.append(evaluation)
            prediction_part = validation_rows[
                ["FAM", "ANO", "sequence", "phylo_weight"]
            ].copy()
            prediction_part["prediction_weight"] = prediction
            prediction_part["method_name"] = method_name
            prediction_parts.append(prediction_part)
            row = {
                "method_name": method_name,
                "model_name": model_name,
                "feature_set": feature_set,
                "n_families": evaluation["FAM"].nunique(),
                "fit_seconds": time.perf_counter() - started,
            }
            for metric in METRIC_NAMES:
                row[f"{metric}_mean"] = evaluation[metric].mean()
                row[f"{metric}_median"] = evaluation[metric].median()
            summaries.append(row)
            print(
                f"{method_name}: "
                f"Spearman={row['spearman_mean']:.4f}, "
                f"{row['fit_seconds']:.1f}s"
            )

    summary = pd.DataFrame(summaries).sort_values(
        ["spearman_mean", "mae_mean"],
        ascending=[False, True],
    ).reset_index(drop=True)
    evaluation = pd.concat(evaluation_parts, ignore_index=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)

    linear_names = {"ridge_a10", "ridge_a100", "elasticnet"}
    best_linear = summary[summary["model_name"].isin(linear_names)].iloc[0]
    best_nonlinear = summary[~summary["model_name"].isin(linear_names)].iloc[0]
    nonlinearity_comparison = paired_bootstrap(
        evaluation,
        best_nonlinear["method_name"],
        best_linear["method_name"],
        n_boot=4000,
        seed=seed,
    )

    summary.to_csv(output_dir / "model_sweep_validation_summary.csv", index=False)
    evaluation.to_csv(
        output_dir / "model_sweep_validation_per_family.csv",
        index=False,
    )
    predictions.to_csv(
        output_dir / "model_sweep_validation_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    (output_dir / "model_sweep_interpretation.json").write_text(
        json.dumps(
            {
                "best_overall": summary.iloc[0].to_dict(),
                "best_linear": best_linear.to_dict(),
                "best_nonlinear": best_nonlinear.to_dict(),
                "paired_nonlinear_minus_linear": nonlinearity_comparison,
                "test_was_used": False,
                "feature_info": feature_info,
            },
            indent=2,
            default=json_default,
        )
    )

    _save_model_sweep_plot(summary, output_dir)
    relationship = _save_relationship_curves(
        rows.loc[validation_mask].reset_index(drop=True),
        feature_sets["density"][validation_mask],
        output_dir,
    )
    return {
        "summary": summary,
        "evaluation": evaluation,
        "predictions": predictions,
        "interpretation": {
            "best_linear": best_linear.to_dict(),
            "best_nonlinear": best_nonlinear.to_dict(),
            "comparison": nonlinearity_comparison,
        },
        "relationship": relationship,
    }


def _save_model_sweep_plot(summary: pd.DataFrame, output_dir: Path) -> None:
    plot = summary.sort_values("spearman_mean")
    fig, axis = plt.subplots(figsize=(10, 9))
    axis.barh(plot["method_name"], plot["spearman_mean"])
    axis.set_xlabel("Validation macro mean Spearman")
    axis.set_title("Linear and nonlinear model sweep (test untouched)")
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "model_sweep_validation.png", dpi=180)
    plt.close(fig)


def _save_relationship_curves(
    validation_rows: pd.DataFrame,
    density_features: np.ndarray,
    output_dir: Path,
) -> pd.DataFrame:
    selected = [
        "mean_distance_all_rank",
        "nearest_1_rank",
        "mean_knn_5_rank",
        "inv_kernel_density_5_rank",
    ]
    feature_frame = pd.DataFrame(
        density_features,
        columns=DENSITY_FEATURE_NAMES,
    )
    feature_frame["phylo_weight"] = validation_rows["phylo_weight"].to_numpy()
    feature_frame["family_weight"] = family_balanced_sample_weight(
        validation_rows
    )
    rows = []
    for feature in selected:
        feature_frame["bin"] = pd.cut(
            feature_frame[feature],
            bins=np.linspace(0, 1, 11),
            include_lowest=True,
        )
        for bin_value, group in feature_frame.groupby("bin", observed=True):
            weights = group["family_weight"].to_numpy()
            target = group["phylo_weight"].to_numpy()
            rows.append(
                {
                    "feature": feature,
                    "bin": str(bin_value),
                    "feature_mean": np.average(group[feature], weights=weights),
                    "target_weight_mean": np.average(target, weights=weights),
                    "n_sequences": len(group),
                }
            )
    relationship = pd.DataFrame(rows)
    relationship.to_csv(
        output_dir / "empirical_relationship_curves.csv",
        index=False,
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for axis, feature in zip(axes.flat, selected, strict=True):
        part = relationship[relationship["feature"] == feature]
        axis.plot(
            part["feature_mean"],
            part["target_weight_mean"],
            marker="o",
        )
        axis.set_title(feature)
        axis.set_xlabel("Within-family feature rank")
        axis.set_ylabel("Family-balanced mean GSC94 weight")
        axis.grid(alpha=0.25)
    fig.suptitle("Empirical shape of PLM-local-feature relationships")
    fig.tight_layout()
    fig.savefig(output_dir / "empirical_relationship_curves.png", dpi=180)
    plt.close(fig)
    return relationship


def save_test_size_analysis(
    combined_test_evaluation: pd.DataFrame,
    output_dir: str | Path,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    frame = combined_test_evaluation.copy()
    frame["size_group"] = pd.cut(
        frame["ANO"],
        bins=[0, 150, 250, 500, np.inf],
        labels=["100-150", "151-250", "251-500", ">500"],
        include_lowest=True,
    )
    result = (
        frame.groupby(["method_name", "size_group"], observed=True)
        .agg(
            n_families=("FAM", "nunique"),
            mean_ano=("ANO", "mean"),
            spearman_mean=("spearman", "mean"),
            mae_mean=("mae", "mean"),
            neff_err_mean=("neff_err", "mean"),
        )
        .reset_index()
    )
    result.to_csv(output_dir / "test_metrics_by_size.csv", index=False)
    return result


def analyze_problem_families(
    family_ids: Iterable[str],
    families: dict[str, dict],
    target_weights: pd.DataFrame,
    test_predictions: pd.DataFrame,
    combined_test_evaluation: pd.DataFrame,
    rooting_sensitivity: pd.DataFrame,
    classical_predictions: pd.DataFrame,
    selected_classical: dict[str, str],
    output_dir: str | Path,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    rows = []
    plm_method = test_predictions["method_name"].iloc[0]
    selected_methods = {
        plm_method,
        selected_classical["identity_neighbor"],
        selected_classical["similarity_adjusted"],
        selected_classical["connected_component"],
        "henikoff",
    }
    test_classical = classical_predictions[
        (classical_predictions["split"] == "test")
        & classical_predictions["method_name"].isin(selected_methods)
    ]
    for family_id in family_ids:
        target = _family_target_frame(target_weights, family_id)
        alignment = alignment_matrix(
            families[family_id]["ASQ"],
            target["sequence"].tolist(),
        )
        gap_fraction = float(
            np.isin(alignment, list(GAP_BYTES)).mean()
        )
        eval_rows = combined_test_evaluation[
            combined_test_evaluation["FAM"] == family_id
        ]
        root_row = rooting_sensitivity[
            rooting_sensitivity["FAM"] == family_id
        ].iloc[0]
        for _, evaluation in eval_rows.iterrows():
            rows.append(
                {
                    "FAM": family_id,
                    "ANO": len(target),
                    "alignment_length": alignment.shape[1],
                    "gap_fraction": gap_fraction,
                    "target_std": target["phylo_weight"].std(),
                    "target_max": target["phylo_weight"].max(),
                    "target_zero_fraction": (
                        target["phylo_weight"] == 0
                    ).mean(),
                    "method_name": evaluation["method_name"],
                    "spearman": evaluation["spearman"],
                    "mae": evaluation["mae"],
                    "neff_err": evaluation["neff_err"],
                    "midpoint_vs_as_is_spearman": root_row[
                        "midpoint_vs_as_is_spearman"
                    ],
                    "midpoint_vs_first_leaf_spearman": root_row[
                        "midpoint_vs_first_leaf_spearman"
                    ],
                }
            )

        true = target.set_index("sequence")["phylo_weight"]
        plot_parts = [
            test_predictions[
                test_predictions["FAM"] == family_id
            ][["sequence", "prediction_weight"]].assign(method_name=plm_method)
        ]
        plot_parts.extend(
            part[["sequence", "prediction_weight"]].assign(method_name=method)
            for method, part in test_classical[
                test_classical["FAM"] == family_id
            ].groupby("method_name")
        )
        plot = pd.concat(plot_parts, ignore_index=True)
        plot["true_weight"] = plot["sequence"].map(true)
        methods = plot["method_name"].unique()
        fig, axes = plt.subplots(
            1,
            len(methods),
            figsize=(4 * len(methods), 4),
            squeeze=False,
        )
        for axis, method in zip(axes[0], methods, strict=True):
            part = plot[plot["method_name"] == method]
            axis.scatter(
                part["true_weight"],
                part["prediction_weight"],
                s=14,
                alpha=0.7,
            )
            bound = max(
                part["true_weight"].max(),
                part["prediction_weight"].max(),
            )
            axis.plot([0, bound], [0, bound], color="black", linewidth=1)
            axis.set_title(method)
            axis.set_xlabel("GSC94 target")
            axis.set_ylabel("Predicted weight")
            axis.grid(alpha=0.2)
        fig.suptitle(f"{family_id}: predicted versus target weights")
        fig.tight_layout()
        fig.savefig(
            output_dir / f"problem_family_{family_id}.png",
            dpi=180,
        )
        plt.close(fig)
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "problem_family_diagnostics.csv", index=False)
    return result
