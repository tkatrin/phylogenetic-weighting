from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ete3 import Tree
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from analysis.deepsets_model import (
    DeepSetsConfig,
    TrainingConfig,
    benchmark_model_latency,
    family_indices,
    fit_feature_standardizer,
    load_deepsets_checkpoint,
    model_parameter_count,
    predict_families,
    train_family_model,
)
from analysis.phylo_local import (
    METRIC_NAMES,
    json_default,
    paired_bootstrap,
    parse_pandit_families,
)


GEOMETRY_BASE_NAMES = [
    "mean_distance",
    "std_distance",
    "nearest_1",
    "nearest_2",
    "mean_knn_3",
    "mean_knn_5",
    "mean_knn_10",
    "mean_knn_20",
    "distance_q10",
    "distance_q25",
    "distance_q50",
    "distance_q75",
    "distance_q90",
    "kernel_density_5",
    "inverse_kernel_density_5",
    "mean_distance_rank",
    "nearest_1_rank",
    "mean_knn_5_rank",
    "mean_knn_10_rank",
    "distance_q90_rank",
    "kernel_density_5_rank",
    "inverse_kernel_density_5_rank",
    "incoming_degree_5",
    "incoming_degree_10",
    "reciprocal_fraction_5",
    "reciprocal_fraction_10",
    "mst_degree",
    "mst_incident_min",
    "mst_incident_mean",
    "mst_incident_max",
    "mst_incident_sum",
    "mst_incident_sum_rank",
]
GEOMETRY_METRICS = ("cosine", "euclidean", "saliency_l1")
GEOMETRY_FEATURE_NAMES = [
    f"{metric}__{name}"
    for metric in GEOMETRY_METRICS
    for name in GEOMETRY_BASE_NAMES
]


@dataclass(frozen=True)
class FeatureStudyConfig:
    seed: int = 42
    probe_pairs_per_family: int = 128
    saliency_fraction: float = 0.10
    elastic_net_alpha: float = 1e-4
    elastic_net_l1_ratio: float = 0.50
    geometry_cache_version: int = 1


def validate_development_rows(rows: pd.DataFrame) -> None:
    required = {"FAM", "ANO", "sequence", "phylo_weight", "split"}
    missing = required - set(rows)
    if missing:
        raise ValueError(f"Rows are missing columns: {sorted(missing)}")
    if set(rows["split"]) != {"train", "validation"}:
        raise AssertionError("Feature study accepts train and validation only")
    if rows.loc[rows["split"].eq("train"), "FAM"].nunique() != 180:
        raise AssertionError("Feature study requires 180 train families")
    if rows.loc[rows["split"].eq("validation"), "FAM"].nunique() != 60:
        raise AssertionError("Feature study requires 60 validation families")
    if rows.duplicated(["FAM", "sequence"]).any():
        raise AssertionError("Sequence names must be unique within each family")


def load_ordered_embeddings(
    rows: pd.DataFrame,
    embedding_dir: str | Path,
) -> np.ndarray:
    """Load full sequence embeddings in exactly the same order as rows."""
    embedding_dir = Path(embedding_dir)
    parts = []
    dimensions = set()
    groups = list(rows.groupby("FAM", sort=False))
    for position, (family_id, group) in enumerate(groups, start=1):
        names = pd.read_csv(
            embedding_dir / f"{family_id}_names.csv"
        )["sequence"].astype(str)
        embedding = np.load(
            embedding_dir / f"{family_id}_embeddings.npy",
            mmap_mode="r",
        )
        if len(names) != len(embedding):
            raise ValueError(f"Embedding/name count mismatch for {family_id}")
        name_to_index = {name: index for index, name in enumerate(names)}
        missing = set(group["sequence"]) - set(name_to_index)
        if missing:
            raise KeyError(
                f"Missing embeddings for {family_id}: {sorted(missing)[:3]}"
            )
        order = [name_to_index[name] for name in group["sequence"]]
        selected = np.asarray(embedding[order], dtype=np.float32)
        if not np.isfinite(selected).all():
            raise ValueError(f"Non-finite embeddings for {family_id}")
        dimensions.add(selected.shape[1])
        parts.append(selected)
        if position % 50 == 0:
            print(f"full embeddings: {position}/{len(groups)} families")
    if len(dimensions) != 1:
        raise ValueError(f"Embedding dimensions differ: {sorted(dimensions)}")
    return np.vstack(parts).astype(np.float32, copy=False)


def center_embeddings_within_family(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
) -> np.ndarray:
    """Subtract each family's centroid without sharing information across splits."""
    if len(rows) != len(embeddings):
        raise ValueError("Rows and embeddings must have equal length")
    centered = np.empty_like(embeddings, dtype=np.float32)
    for index in family_indices(rows, "train").values():
        centered[index] = embeddings[index] - embeddings[index].mean(
            axis=0,
            dtype=np.float64,
        )
    for index in family_indices(rows, "validation").values():
        centered[index] = embeddings[index] - embeddings[index].mean(
            axis=0,
            dtype=np.float64,
        )
    return centered


def _sample_family_pairs(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    families: dict[str, dict],
    split: str,
    pairs_per_family: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    groups = family_indices(rows, split)
    dimension = embeddings.shape[1]
    total_pairs = len(groups) * pairs_per_family
    differences = np.empty((total_pairs, dimension), dtype=np.float32)
    targets = np.empty(total_pairs, dtype=np.float32)
    records = []
    rng = np.random.default_rng(seed)
    cursor = 0
    for family_id, index in groups.items():
        tree = Tree(families[family_id]["APH"], format=1)
        nodes = {leaf.name: leaf for leaf in tree.iter_leaves()}
        names = rows.loc[index, "sequence"].tolist()
        missing = set(names) - set(nodes)
        if missing:
            raise KeyError(
                f"Tree leaves missing for {family_id}: {sorted(missing)[:3]}"
            )
        n = len(index)
        first = rng.integers(0, n, size=pairs_per_family)
        second = rng.integers(0, n - 1, size=pairs_per_family)
        second += second >= first
        stop = cursor + pairs_per_family
        differences[cursor:stop] = np.abs(
            embeddings[index[first]] - embeddings[index[second]]
        )
        family_targets = np.asarray(
            [
                tree.get_distance(nodes[names[i]], nodes[names[j]])
                for i, j in zip(first, second, strict=True)
            ],
            dtype=np.float32,
        )
        targets[cursor:stop] = np.log1p(family_targets)
        records.extend(
            {
                "FAM": family_id,
                "split": split,
                "true_log1p_distance": float(value),
            }
            for value in targets[cursor:stop]
        )
        cursor = stop
    return differences, targets, pd.DataFrame(records)


def fit_evolutionary_distance_probe(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    pandit_path: str | Path,
    output_dir: str | Path,
    config: FeatureStudyConfig,
    families: dict[str, dict] | None = None,
) -> dict:
    """Fit the literature-inspired absolute-difference probe on train only."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if families is None:
        families = parse_pandit_families(pandit_path, rows["FAM"].unique())
    train_x, train_y, train_pairs = _sample_family_pairs(
        rows,
        embeddings,
        families,
        "train",
        config.probe_pairs_per_family,
        config.seed,
    )
    has_validation = rows["split"].eq("validation").any()
    if has_validation:
        validation_x, validation_y, validation_pairs = _sample_family_pairs(
            rows,
            embeddings,
            families,
            "validation",
            config.probe_pairs_per_family,
            config.seed + 1,
        )

    scaler = StandardScaler(copy=False)
    train_x = scaler.fit_transform(train_x).astype(np.float32, copy=False)
    probe = ElasticNet(
        alpha=config.elastic_net_alpha,
        l1_ratio=config.elastic_net_l1_ratio,
        fit_intercept=True,
        max_iter=5000,
        tol=1e-4,
        selection="random",
        random_state=config.seed,
    )
    started = time.perf_counter()
    probe.fit(train_x, train_y)
    fit_seconds = time.perf_counter() - started
    train_pairs["predicted_log1p_distance"] = probe.predict(train_x)
    pair_parts = [train_pairs]
    if has_validation:
        validation_x = scaler.transform(validation_x).astype(
            np.float32,
            copy=False,
        )
        validation_pairs["predicted_log1p_distance"] = probe.predict(
            validation_x
        )
        pair_parts.append(validation_pairs)
    pair_predictions = pd.concat(pair_parts, ignore_index=True)
    per_family = (
        pair_predictions.groupby(["split", "FAM"], sort=False)
        .apply(
            lambda group: spearmanr(
                group["true_log1p_distance"],
                group["predicted_log1p_distance"],
            ).statistic,
            include_groups=False,
        )
        .rename("spearman")
        .reset_index()
    )
    summary = {
        split: {
            "n_families": int(part["FAM"].nunique()),
            "macro_spearman": float(part["spearman"].mean()),
            "median_spearman": float(part["spearman"].median()),
        }
        for split, part in per_family.groupby("split")
    }

    coefficient = np.asarray(probe.coef_, dtype=np.float32)
    raw_coefficient = coefficient / np.maximum(
        np.asarray(scaler.scale_, dtype=np.float32),
        1e-8,
    )
    top_count = max(
        1,
        int(round(config.saliency_fraction * embeddings.shape[1])),
    )
    top_indices = np.argsort(-np.abs(coefficient))[:top_count].astype(np.int64)
    nonzero = int(np.count_nonzero(np.abs(coefficient) > 1e-12))
    metadata = {
        "target": "log1p(patristic distance)",
        "pair_feature": "absolute difference of full mean-pooled embedding",
        "probe": "ElasticNet",
        "fit_split": "train only",
        "pairs_per_family": config.probe_pairs_per_family,
        "alpha": config.elastic_net_alpha,
        "l1_ratio": config.elastic_net_l1_ratio,
        "fit_seconds": fit_seconds,
        "embedding_dimension": int(embeddings.shape[1]),
        "selected_neurons": top_count,
        "nonzero_coefficients": nonzero,
        "summary": summary,
        "test_was_used": False,
    }
    np.savez_compressed(
        output_dir / "embedding_distance_probe.npz",
        coefficient=coefficient,
        raw_coefficient=raw_coefficient,
        feature_mean=np.asarray(scaler.mean_, dtype=np.float32),
        feature_scale=np.asarray(scaler.scale_, dtype=np.float32),
        top_indices=top_indices,
    )
    per_family.to_csv(
        output_dir / "embedding_distance_probe_per_family.csv",
        index=False,
    )
    (
        output_dir / "embedding_distance_probe_summary.json"
    ).write_text(json.dumps(metadata, indent=2, default=json_default))
    return {
        "top_indices": top_indices,
        "coefficient": coefficient,
        "raw_coefficient": raw_coefficient,
        "per_family": per_family,
        "metadata": metadata,
    }


def _normalized_rank(values: np.ndarray) -> np.ndarray:
    return (
        pd.Series(values).rank(method="average").to_numpy(dtype=np.float32) - 1
    ) / max(len(values) - 1, 1)


def _knn_graph_features(
    distance: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(distance)
    k = min(k, n - 1)
    if k <= 0:
        return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    work = distance.copy()
    np.fill_diagonal(work, np.inf)
    neighbors = np.argpartition(work, kth=k - 1, axis=1)[:, :k]
    incoming = np.bincount(
        neighbors.reshape(-1),
        minlength=n,
    ).astype(np.float32) / k
    adjacency = np.zeros((n, n), dtype=bool)
    adjacency[np.arange(n)[:, None], neighbors] = True
    reciprocal = (adjacency & adjacency.T).sum(axis=1).astype(np.float32) / k
    return incoming, reciprocal


def _mst_features(distance: np.ndarray) -> dict[str, np.ndarray]:
    n = len(distance)
    degree = np.zeros(n, dtype=np.float32)
    incident_sum = np.zeros(n, dtype=np.float32)
    incident_min = np.full(n, np.inf, dtype=np.float32)
    incident_max = np.zeros(n, dtype=np.float32)
    tree = minimum_spanning_tree(distance).tocoo()
    for first, second, value in zip(
        tree.row,
        tree.col,
        tree.data,
        strict=True,
    ):
        value = float(value)
        for node in (int(first), int(second)):
            degree[node] += 1
            incident_sum[node] += value
            incident_min[node] = min(incident_min[node], value)
            incident_max[node] = max(incident_max[node], value)
    incident_min[~np.isfinite(incident_min)] = 0.0
    incident_mean = incident_sum / np.maximum(degree, 1.0)
    return {
        "mst_degree": degree / max(n - 1, 1),
        "mst_incident_min": incident_min,
        "mst_incident_mean": incident_mean,
        "mst_incident_max": incident_max,
        "mst_incident_sum": incident_sum,
        "mst_incident_sum_rank": _normalized_rank(incident_sum),
    }


def distance_geometry_features(distance: np.ndarray) -> np.ndarray:
    """Turn a within-family distance matrix into node/novelty features."""
    distance = np.asarray(distance, dtype=np.float32)
    if distance.ndim != 2 or distance.shape[0] != distance.shape[1]:
        raise ValueError("Distance matrix must be square")
    n = len(distance)
    if n < 2:
        raise ValueError("At least two sequences are required")
    if not np.isfinite(distance).all():
        raise ValueError("Distance matrix contains non-finite values")
    distance = np.maximum(0.5 * (distance + distance.T), 0.0)
    np.fill_diagonal(distance, 0.0)
    work = distance.copy()
    np.fill_diagonal(work, np.inf)
    neighbor_count = min(20, n - 1)
    nearest = np.partition(
        work,
        kth=neighbor_count - 1,
        axis=1,
    )[:, :neighbor_count]
    nearest.sort(axis=1)
    without_diagonal = work.copy()
    without_diagonal[~np.isfinite(without_diagonal)] = np.nan
    quantiles = np.nanquantile(
        without_diagonal,
        [0.10, 0.25, 0.50, 0.75, 0.90],
        axis=1,
    ).astype(np.float32)
    k_density = min(5, neighbor_count)
    sigma = max(
        float(np.median(nearest[:, :k_density])),
        1e-6,
    )
    density = np.exp(
        -(nearest[:, :k_density] ** 2) / (2 * sigma**2)
    ).sum(axis=1)
    raw = {
        "mean_distance": np.nanmean(without_diagonal, axis=1),
        "std_distance": np.nanstd(without_diagonal, axis=1),
        "nearest_1": nearest[:, 0],
        "nearest_2": nearest[:, min(1, neighbor_count - 1)],
        "mean_knn_3": nearest[:, : min(3, neighbor_count)].mean(axis=1),
        "mean_knn_5": nearest[:, : min(5, neighbor_count)].mean(axis=1),
        "mean_knn_10": nearest[:, : min(10, neighbor_count)].mean(axis=1),
        "mean_knn_20": nearest.mean(axis=1),
        "distance_q10": quantiles[0],
        "distance_q25": quantiles[1],
        "distance_q50": quantiles[2],
        "distance_q75": quantiles[3],
        "distance_q90": quantiles[4],
        "kernel_density_5": density,
        "inverse_kernel_density_5": 1.0 / (density + 1e-8),
    }
    for name in [
        "mean_distance",
        "nearest_1",
        "mean_knn_5",
        "mean_knn_10",
        "distance_q90",
        "kernel_density_5",
        "inverse_kernel_density_5",
    ]:
        raw[f"{name}_rank"] = _normalized_rank(raw[name])
    incoming_5, reciprocal_5 = _knn_graph_features(distance, 5)
    incoming_10, reciprocal_10 = _knn_graph_features(distance, 10)
    raw.update(
        incoming_degree_5=incoming_5,
        incoming_degree_10=incoming_10,
        reciprocal_fraction_5=reciprocal_5,
        reciprocal_fraction_10=reciprocal_10,
    )
    raw.update(_mst_features(distance))
    return np.column_stack(
        [raw[name] for name in GEOMETRY_BASE_NAMES]
    ).astype(np.float32)


def family_geometry_features(
    embedding: np.ndarray,
    top_indices: np.ndarray,
    raw_coefficient: np.ndarray,
) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32)
    cosine = squareform(pdist(embedding, metric="cosine")).astype(np.float32)
    cosine = np.nan_to_num(cosine, nan=0.0, posinf=2.0, neginf=0.0)
    euclidean = squareform(pdist(embedding, metric="euclidean")).astype(
        np.float32
    )
    weights = np.abs(np.asarray(raw_coefficient)[top_indices]).astype(np.float32)
    positive = weights[weights > 1e-12]
    weights /= float(positive.mean()) if len(positive) else 1.0
    weighted = embedding[:, top_indices] * weights
    saliency_l1 = squareform(pdist(weighted, metric="cityblock")).astype(
        np.float32
    )
    return np.hstack(
        [
            distance_geometry_features(cosine),
            distance_geometry_features(euclidean),
            distance_geometry_features(saliency_l1),
        ]
    ).astype(np.float32)


def prepare_geometry_features(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    top_indices: np.ndarray,
    raw_coefficient: np.ndarray,
    output_dir: str | Path,
    config: FeatureStudyConfig,
    reuse_cache: bool = True,
) -> tuple[np.ndarray, pd.DataFrame]:
    output_dir = Path(output_dir)
    cache_path = output_dir / "embedding_geometry_features.npz"
    runtime_path = output_dir / "embedding_geometry_runtime_by_family.csv"
    if reuse_cache and cache_path.exists() and runtime_path.exists():
        cache = np.load(cache_path)
        if (
            int(cache["version"][0]) == config.geometry_cache_version
            and int(cache["n_rows"][0]) == len(rows)
            and np.array_equal(cache["top_indices"], top_indices)
        ):
            return cache["geometry"].astype(np.float32), pd.read_csv(runtime_path)

    geometry = np.empty(
        (len(rows), len(GEOMETRY_FEATURE_NAMES)),
        dtype=np.float32,
    )
    runtimes = []
    groups = list(rows.groupby("FAM", sort=False))
    for position, (family_id, group) in enumerate(groups, start=1):
        index = group.index.to_numpy()
        started = time.perf_counter()
        geometry[index] = family_geometry_features(
            embeddings[index],
            top_indices,
            raw_coefficient,
        )
        runtimes.append(
            {
                "FAM": family_id,
                "split": group["split"].iloc[0],
                "ANO": len(index),
                "geometry_seconds": time.perf_counter() - started,
            }
        )
        if position % 25 == 0:
            print(f"geometry features: {position}/{len(groups)} families")
    runtime = pd.DataFrame(runtimes)
    np.savez_compressed(
        cache_path,
        version=np.asarray([config.geometry_cache_version], dtype=np.int64),
        n_rows=np.asarray([len(rows)], dtype=np.int64),
        top_indices=top_indices,
        geometry=geometry,
        feature_names=np.asarray(GEOMETRY_FEATURE_NAMES),
    )
    runtime.to_csv(runtime_path, index=False)
    return geometry, runtime


def feature_variant_names() -> list[str]:
    return [
        "full_embedding",
        "full_embedding_density",
        "centered_embedding_density",
        "geometry_only",
        "saliency_geometry",
        "full_cosine_geometry",
        "full_euclidean_geometry",
        "full_saliency_l1_geometry",
        "full_geometry",
        "centered_geometry",
        "full_centered_density",
        "full_centered_geometry",
    ]


def build_feature_variant(
    name: str,
    embeddings: np.ndarray,
    centered: np.ndarray,
    density: np.ndarray,
    geometry: np.ndarray,
    top_indices: np.ndarray,
) -> np.ndarray:
    if name == "full_embedding":
        parts = [embeddings]
    elif name == "full_embedding_density":
        parts = [embeddings, density]
    elif name == "centered_embedding_density":
        parts = [centered, density]
    elif name == "geometry_only":
        parts = [geometry]
    elif name == "saliency_geometry":
        parts = [
            embeddings[:, top_indices],
            centered[:, top_indices],
            geometry,
        ]
    elif name == "full_cosine_geometry":
        parts = [embeddings, geometry[:, : len(GEOMETRY_BASE_NAMES)]]
    elif name == "full_euclidean_geometry":
        start = len(GEOMETRY_BASE_NAMES)
        parts = [embeddings, geometry[:, start : 2 * start]]
    elif name == "full_saliency_l1_geometry":
        start = 2 * len(GEOMETRY_BASE_NAMES)
        parts = [embeddings, geometry[:, start:]]
    elif name == "full_geometry":
        parts = [embeddings, geometry]
    elif name == "centered_geometry":
        parts = [centered, geometry]
    elif name == "full_centered_density":
        parts = [embeddings, centered, density]
    elif name == "full_centered_geometry":
        parts = [embeddings, centered, geometry]
    else:
        raise KeyError(f"Unknown feature variant: {name}")
    return np.hstack(parts).astype(np.float32, copy=False)


def _model_summary(
    result: dict,
    method_name: str,
    variant: str,
    feature_dim: int,
    reused: bool,
) -> dict:
    evaluation = result["evaluation"]
    row = {
        "method_name": method_name,
        "feature_variant": variant,
        "feature_dim": feature_dim,
        "n_families": evaluation["FAM"].nunique(),
        "best_epoch": result["best_epoch"],
        "training_seconds": result["training_seconds"],
        "parameter_count": model_parameter_count(result["model"]),
        "reused_artifact": reused,
    }
    for metric in METRIC_NAMES:
        row[f"{metric}_mean"] = evaluation[metric].mean()
        row[f"{metric}_median"] = evaluation[metric].median()
    return row


def _checkpoint_matches(
    checkpoint: dict,
    variant: str,
    feature_dim: int,
    training_config: TrainingConfig,
) -> bool:
    return (
        checkpoint.get("feature_variant") == variant
        and checkpoint["model_config"]["input_dim"] == feature_dim
        and checkpoint.get("training_config") == asdict(training_config)
    )


def train_feature_variant(
    rows: pd.DataFrame,
    features: np.ndarray,
    variant: str,
    output_dir: str | Path,
    training_config: TrainingConfig,
    device: torch.device,
    reuse_artifacts: bool = True,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, bool]:
    output_dir = Path(output_dir)
    method_name = f"feature__{variant}"
    checkpoint_path = output_dir / f"embedding_feature_{variant}.pt"
    evaluation_path = output_dir / f"embedding_feature_{variant}_evaluation.csv"
    predictions_path = (
        output_dir / f"embedding_feature_{variant}_predictions.csv.gz"
    )
    history_path = output_dir / f"embedding_feature_{variant}_history.csv"
    train_mask = rows["split"].eq("train").to_numpy()
    mean, scale = fit_feature_standardizer(features, train_mask)
    standardized = ((features - mean) / scale).astype(np.float32)

    if (
        reuse_artifacts
        and checkpoint_path.exists()
        and evaluation_path.exists()
        and predictions_path.exists()
        and history_path.exists()
    ):
        model, saved_mean, saved_scale, checkpoint = load_deepsets_checkpoint(
            checkpoint_path,
            str(device),
        )
        if _checkpoint_matches(
            checkpoint,
            variant,
            features.shape[1],
            training_config,
        ):
            if not (
                np.allclose(mean, saved_mean)
                and np.allclose(scale, saved_scale)
            ):
                raise AssertionError(f"Standardizer changed for {variant}")
            evaluation = pd.read_csv(evaluation_path)
            predictions = pd.read_csv(predictions_path)
            history = pd.read_csv(history_path)
            result = {
                "model": model,
                "history": history,
                "predictions": predictions,
                "evaluation": evaluation,
                "best_epoch": int(checkpoint["best_epoch"]),
                "best_validation_spearman": float(
                    evaluation["spearman"].mean()
                ),
                "training_seconds": float(
                    checkpoint.get("training_seconds", math.nan)
                ),
            }
            print(f"{method_name}: reused existing checkpoint")
            return result, standardized, mean, scale, True

    model_config = DeepSetsConfig(
        input_dim=features.shape[1],
        contextual=False,
    )
    result = train_family_model(
        rows,
        standardized,
        model_config,
        training_config,
        device,
        method_name,
    )
    torch.save(
        {
            "state_dict": result["model"].cpu().state_dict(),
            "model_config": asdict(model_config),
            "training_config": asdict(training_config),
            "feature_mean": mean,
            "feature_scale": scale,
            "feature_variant": variant,
            "best_epoch": result["best_epoch"],
            "training_seconds": result["training_seconds"],
        },
        checkpoint_path,
    )
    result["evaluation"].to_csv(evaluation_path, index=False)
    result["predictions"].to_csv(
        predictions_path,
        index=False,
        compression="gzip",
    )
    result["history"].to_csv(history_path, index=False)
    return result, standardized, mean, scale, False


def _baseline_records(
    output_dir: Path,
) -> tuple[dict, pd.DataFrame]:
    summary = pd.read_csv(output_dir / "deepsets_validation_summary.csv")
    evaluation = pd.read_csv(output_dir / "deepsets_validation_per_family.csv")
    baseline_name = "independent_mlp_multitask"
    row = summary[summary["method_name"].eq(baseline_name)].iloc[0].to_dict()
    row.update(
        method_name="feature__pca_density",
        feature_variant="pca_density",
        feature_dim=80,
        reused_artifact=True,
    )
    baseline_evaluation = evaluation[
        evaluation["method_name"].eq(baseline_name)
    ].copy()
    baseline_evaluation["method_name"] = "feature__pca_density"
    return row, baseline_evaluation


def save_feature_study_plot(
    summary: pd.DataFrame,
    probe_per_family: pd.DataFrame,
    runtime: pd.DataFrame,
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    plot = summary.sort_values("spearman_mean")
    axes[0].barh(plot["feature_variant"], plot["spearman_mean"])
    axes[0].set_xlabel("Validation macro mean Spearman")
    axes[0].set_title("Ablation of embedding features")
    axes[0].grid(axis="x", alpha=0.25)

    parts = [
        probe_per_family.loc[
            probe_per_family["split"].eq(split),
            "spearman",
        ].dropna()
        for split in ["train", "validation"]
    ]
    axes[1].boxplot(parts, tick_labels=["train", "validation"])
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Pair-distance Spearman per family")
    axes[1].set_title("Train-only evolutionary-distance probe")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].scatter(
        runtime["ANO"],
        1000 * runtime["geometry_seconds"],
        alpha=0.65,
        s=20,
    )
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Family size")
    axes[2].set_ylabel("Geometry construction, ms")
    axes[2].set_title("Downstream feature cost")
    axes[2].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "embedding_feature_study.png", dpi=180)
    plt.close(figure)


def run_embedding_feature_study(
    rows: pd.DataFrame,
    density: np.ndarray,
    embedding_dir: str | Path,
    pandit_path: str | Path,
    output_dir: str | Path,
    feature_config: FeatureStudyConfig | None = None,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
    reuse_artifacts: bool = True,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_config = feature_config or FeatureStudyConfig()
    training_config = training_config or TrainingConfig()
    validate_development_rows(rows)
    if len(rows) != len(density):
        raise ValueError("Rows and density features must have equal length")

    print("1/5 Loading full ESM-C 300M embeddings")
    embeddings = load_ordered_embeddings(rows, embedding_dir)
    centered = center_embeddings_within_family(rows, embeddings)

    print("2/5 Fitting train-only evolutionary-distance probe")
    probe = fit_evolutionary_distance_probe(
        rows,
        embeddings,
        pandit_path,
        output_dir,
        feature_config,
    )

    print("3/5 Constructing multimetric neighborhood geometry")
    geometry, geometry_runtime = prepare_geometry_features(
        rows,
        embeddings,
        probe["top_indices"],
        probe["raw_coefficient"],
        output_dir,
        feature_config,
        reuse_cache=reuse_artifacts,
    )

    print("4/5 Training fixed independent multitask MLP")
    device = torch.device(device_name)
    results = {}
    summaries = []
    evaluations = []
    predictions = []
    histories = []
    latency_parts = []
    for variant in feature_variant_names():
        print(f"\nFeature variant: {variant}")
        features = build_feature_variant(
            variant,
            embeddings,
            centered,
            density,
            geometry,
            probe["top_indices"],
        )
        result, standardized, _, _, reused = train_feature_variant(
            rows,
            features,
            variant,
            output_dir,
            training_config,
            device,
            reuse_artifacts=reuse_artifacts,
        )
        results[variant] = result
        summaries.append(
            _model_summary(
                result,
                f"feature__{variant}",
                variant,
                features.shape[1],
                reused,
            )
        )
        evaluations.append(result["evaluation"])
        predictions.append(result["predictions"])
        histories.append(
            result["history"].assign(method_name=f"feature__{variant}")
        )
        latency_parts.append(
            benchmark_model_latency(
                result["model"],
                standardized,
                rows,
                repeats=50,
            ).assign(method_name=f"feature__{variant}")
        )
        del features, standardized
        gc.collect()

    baseline_summary, baseline_evaluation = _baseline_records(output_dir)
    summary = pd.DataFrame([baseline_summary, *summaries]).sort_values(
        "spearman_mean",
        ascending=False,
    )
    evaluation = pd.concat(
        [baseline_evaluation, *evaluations],
        ignore_index=True,
        sort=False,
    )
    prediction = pd.concat(predictions, ignore_index=True, sort=False)
    history = pd.concat(histories, ignore_index=True, sort=False)
    latency = pd.concat(latency_parts, ignore_index=True, sort=False)
    best_name = str(summary.iloc[0]["method_name"])
    comparisons = {}
    for method_name in summary["method_name"]:
        if method_name != best_name:
            comparisons[str(method_name)] = paired_bootstrap(
                evaluation,
                best_name,
                str(method_name),
            )
    targeted_pairs = [
        ("feature__full_geometry", "feature__pca_density"),
        ("feature__full_geometry", "feature__full_embedding_density"),
        (
            "feature__centered_geometry",
            "feature__centered_embedding_density",
        ),
        (
            "feature__full_centered_geometry",
            "feature__full_centered_density",
        ),
        ("feature__full_geometry", "feature__centered_geometry"),
        ("feature__saliency_geometry", "feature__pca_density"),
        ("feature__full_geometry", "feature__saliency_geometry"),
    ]
    targeted_comparisons = {
        f"{first}_minus_{second}": paired_bootstrap(
            evaluation,
            first,
            second,
        )
        for first, second in targeted_pairs
    }

    summary.to_csv(
        output_dir / "embedding_feature_validation_summary.csv",
        index=False,
    )
    evaluation.to_csv(
        output_dir / "embedding_feature_validation_per_family.csv",
        index=False,
    )
    prediction.to_csv(
        output_dir / "embedding_feature_validation_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    history.to_csv(
        output_dir / "embedding_feature_training_history.csv",
        index=False,
    )
    latency.to_csv(
        output_dir / "embedding_feature_model_latency.csv",
        index=False,
    )
    metadata = {
        "best_validation_method": best_name,
        "best_minus_other_methods": comparisons,
        "targeted_ablation_comparisons": targeted_comparisons,
        "probe": probe["metadata"],
        "feature_variants": feature_variant_names(),
        "geometry_feature_count": len(GEOMETRY_FEATURE_NAMES),
        "geometry_feature_names": GEOMETRY_FEATURE_NAMES,
        "model_recipe": "independent multitask MLP; no family pooling",
        "test_was_used": False,
        "warning": (
            "Validation has been inspected repeatedly; all comparisons are "
            "exploratory and require a new external confirmation set."
        ),
    }
    (
        output_dir / "embedding_feature_interpretation.json"
    ).write_text(json.dumps(metadata, indent=2, default=json_default))
    save_feature_study_plot(
        summary,
        probe["per_family"],
        geometry_runtime,
        output_dir,
    )
    print("5/5 Feature study artifacts saved")
    return {
        "summary": summary,
        "evaluation": evaluation,
        "predictions": prediction,
        "history": history,
        "latency": latency,
        "geometry_runtime": geometry_runtime,
        "probe": probe,
        "interpretation": metadata,
        "results": results,
    }
