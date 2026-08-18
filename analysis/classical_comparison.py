from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from analysis.deepsets_model import load_deepsets_checkpoint
from analysis.embedding_feature_study import (
    build_feature_variant,
    family_geometry_features,
)
from analysis.phylo_local import (
    GAP_BYTES,
    METRIC_NAMES,
    aggregate_evaluation,
    alignment_matrix,
    evaluate_family,
    henikoff_weights,
    json_default,
    normalize_weights,
    paired_bootstrap,
)


CLUSTERING_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
CLASSICAL_METHODS = (
    "clustering_nested_threshold",
    "henikoff",
    "taxonomic_organism_code",
    "taxonomic_coarse",
)

ANIMAL = {
    "HUMAN",
    "MOUSE",
    "RAT",
    "DROME",
    "CAEEL",
    "ANOGA",
    "XENLA",
    "CHICK",
    "BOVIN",
    "DANRE",
    "CANFA",
}
PLANT = {"ARATH", "ORYSA", "MAIZE", "SOYBN", "TOBAC", "PHAVU"}
FUNGI = {"YEAST", "SCHPO", "CANAL", "NEUCR", "PNECA", "DICDI"}
ARCHAEA = {
    "ARCFU",
    "METTH",
    "METJA",
    "PYRHO",
    "AQUAE",
    "SULSO",
    "AERPE",
    "HALN1",
    "METMA",
    "METAC",
}
VIRUS = {"HCMVA", "BPT4", "BPR69"}
PROTIST = {"PLAF7", "LEIMA", "9TRYP"}


def extract_organism_code(sequence_name: str) -> str:
    """Extract the legacy UniProt organism mnemonic used in the course work."""
    return sequence_name.split("_")[-1].split("/")[0]


def coarse_taxon_group(organism_code: str) -> str:
    """Reproduce the exact coarse mapping used in the course notebook."""
    if organism_code in ANIMAL:
        return "animal"
    if organism_code in PLANT:
        return "plant"
    if organism_code in FUNGI:
        return "fungi"
    if organism_code in ARCHAEA:
        return "archaea"
    if organism_code in VIRUS:
        return "virus"
    if organism_code in PROTIST:
        return "protist"
    return "bacteria_or_other"


def inverse_group_size_weights(groups: list[str]) -> np.ndarray:
    """Assign 1 / group-size and normalize the weights to sum to family size."""
    counts = Counter(groups)
    raw = np.asarray([1.0 / counts[group] for group in groups], dtype=float)
    return normalize_weights(raw, len(groups))


def gap_ignored_identity_matrix(
    encoded_alignment: np.ndarray,
    target_block_elements: int = 8_000_000,
) -> np.ndarray:
    """Pairwise aligned identity, excluding sites with a gap in either sequence.

    The blocked implementation is mathematically equivalent to the nested
    sequence-pair loop in the original repository, but avoids materializing an
    N x N x L tensor for the whole family.
    """
    encoded_alignment = np.asarray(encoded_alignment, dtype=np.uint8)
    if encoded_alignment.ndim != 2:
        raise ValueError("encoded_alignment must have shape [N, L]")
    n_sequences, alignment_length = encoded_alignment.shape
    if n_sequences == 0 or alignment_length == 0:
        raise ValueError("alignment must contain sequences and columns")

    block_size = max(
        1,
        min(
            n_sequences,
            int(math.sqrt(target_block_elements / alignment_length)),
        ),
    )
    identity = np.zeros((n_sequences, n_sequences), dtype=np.float32)
    gap_values = tuple(GAP_BYTES)

    for first_start in range(0, n_sequences, block_size):
        first_stop = min(first_start + block_size, n_sequences)
        first = encoded_alignment[first_start:first_stop, None, :]
        for second_start in range(first_start, n_sequences, block_size):
            second_stop = min(second_start + block_size, n_sequences)
            second = encoded_alignment[None, second_start:second_stop, :]
            valid = (
                (first != gap_values[0])
                & (first != gap_values[1])
                & (second != gap_values[0])
                & (second != gap_values[1])
            )
            valid_count = valid.sum(axis=2, dtype=np.int32)
            match_count = ((first == second) & valid).sum(
                axis=2,
                dtype=np.int32,
            )
            block = np.divide(
                match_count,
                valid_count,
                out=np.zeros_like(match_count, dtype=np.float32),
                where=valid_count > 0,
            )
            identity[
                first_start:first_stop,
                second_start:second_stop,
            ] = block
            if second_start != first_start:
                identity[
                    second_start:second_stop,
                    first_start:first_stop,
                ] = block.T
    np.fill_diagonal(identity, 1.0)
    return identity


def clustering_component_weights(
    identity: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Inverse connected-component size under an identity threshold."""
    adjacency = csr_matrix(np.asarray(identity) >= threshold)
    _, labels = connected_components(adjacency, directed=False)
    counts = np.bincount(labels)
    return normalize_weights(1.0 / counts[labels], len(labels))


def select_nested_clustering_thresholds(
    candidate_evaluation: pd.DataFrame,
    folds: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select a clustering threshold on inner-validation families only."""
    required = {"FAM", "threshold", "spearman"}
    if missing := required - set(candidate_evaluation):
        raise ValueError(f"candidate_evaluation is missing {sorted(missing)}")

    score_rows = []
    selected_rows = []
    for outer_fold, fold_rows in folds.groupby("outer_fold", sort=True):
        inner_families = set(
            fold_rows.loc[
                fold_rows["role"].eq("inner_validation"),
                "FAM",
            ]
        )
        candidates = candidate_evaluation[
            candidate_evaluation["FAM"].isin(inner_families)
        ]
        for threshold, group in candidates.groupby("threshold", sort=True):
            record: dict[str, float | int] = {
                "outer_fold": int(outer_fold),
                "threshold": float(threshold),
                "n_inner_validation_families": group["FAM"].nunique(),
            }
            for metric in METRIC_NAMES:
                record[f"{metric}_mean"] = float(group[metric].mean())
            score_rows.append(record)
        fold_scores = pd.DataFrame(
            row for row in score_rows if row["outer_fold"] == outer_fold
        )
        chosen = fold_scores.sort_values(
            ["spearman_mean", "threshold"],
            ascending=[False, True],
        ).iloc[0]
        selected_rows.append(
            {
                "outer_fold": int(outer_fold),
                "selected_threshold": float(chosen["threshold"]),
                "inner_validation_spearman": float(
                    chosen["spearman_mean"]
                ),
                "n_inner_validation_families": int(
                    chosen["n_inner_validation_families"]
                ),
            }
        )
    return pd.DataFrame(selected_rows), pd.DataFrame(score_rows)


def _prediction_part(
    target: pd.DataFrame,
    prediction: np.ndarray,
    method_name: str,
    threshold: float = math.nan,
) -> pd.DataFrame:
    result = target[["FAM", "ANO", "sequence", "phylo_weight"]].copy()
    result["prediction_weight"] = prediction
    result["method_name"] = method_name
    result["threshold"] = threshold
    return result


def _evaluate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (method_name, family_id), group in predictions.groupby(
        ["method_name", "FAM"],
        sort=False,
    ):
        metrics = evaluate_family(
            group["phylo_weight"].to_numpy(),
            group["prediction_weight"].to_numpy(),
        )
        metrics.update(
            method_name=method_name,
            FAM=family_id,
            ANO=int(group["ANO"].iloc[0]),
            threshold=float(group["threshold"].iloc[0]),
        )
        records.append(metrics)
    return pd.DataFrame(records)


def compute_classical_candidates(
    rows: pd.DataFrame,
    families: dict[str, dict],
    thresholds: tuple[float, ...] = CLUSTERING_THRESHOLDS,
) -> dict[str, pd.DataFrame]:
    """Compute all classical predictions and method-only wall-clock timings."""
    candidate_parts = []
    fixed_parts = []
    runtime_rows = []
    component_runtime_rows = []
    groups = list(rows.groupby("FAM", sort=False))

    for position, (family_id, target) in enumerate(groups, start=1):
        target = target.reset_index(drop=True)
        names = target["sequence"].astype(str).tolist()
        alignment = families[family_id]["ASQ"]

        started = time.perf_counter()
        organism_codes = [extract_organism_code(name) for name in names]
        organism_prediction = inverse_group_size_weights(organism_codes)
        taxonomic_organism_seconds = time.perf_counter() - started

        started = time.perf_counter()
        coarse_groups = [
            coarse_taxon_group(extract_organism_code(name))
            for name in names
        ]
        coarse_prediction = inverse_group_size_weights(coarse_groups)
        taxonomic_coarse_seconds = time.perf_counter() - started

        started = time.perf_counter()
        encoded = alignment_matrix(alignment, names)
        alignment_encode_seconds = time.perf_counter() - started

        started = time.perf_counter()
        henikoff_prediction = henikoff_weights(encoded)
        henikoff_compute_seconds = time.perf_counter() - started

        started = time.perf_counter()
        identity = gap_ignored_identity_matrix(encoded)
        clustering_identity_seconds = time.perf_counter() - started

        fixed_parts.extend(
            [
                _prediction_part(
                    target,
                    henikoff_prediction,
                    "henikoff",
                ),
                _prediction_part(
                    target,
                    organism_prediction,
                    "taxonomic_organism_code",
                ),
                _prediction_part(
                    target,
                    coarse_prediction,
                    "taxonomic_coarse",
                ),
            ]
        )
        for threshold in thresholds:
            started = time.perf_counter()
            prediction = clustering_component_weights(identity, threshold)
            component_seconds = time.perf_counter() - started
            candidate_parts.append(
                _prediction_part(
                    target,
                    prediction,
                    f"clustering_t{threshold:.2f}",
                    threshold,
                )
            )
            component_runtime_rows.append(
                {
                    "FAM": family_id,
                    "ANO": len(target),
                    "threshold": threshold,
                    "component_seconds": component_seconds,
                }
            )

        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": len(target),
                "alignment_length": encoded.shape[1],
                "taxonomic_organism_seconds": taxonomic_organism_seconds,
                "taxonomic_coarse_seconds": taxonomic_coarse_seconds,
                "alignment_encode_seconds": alignment_encode_seconds,
                "henikoff_compute_seconds": henikoff_compute_seconds,
                "clustering_identity_seconds": clustering_identity_seconds,
            }
        )
        if position % 20 == 0 or position == len(groups):
            print(f"classical methods: {position}/{len(groups)} families")

    candidates = pd.concat(candidate_parts, ignore_index=True)
    candidates["threshold"] = candidates["threshold"].astype(float)
    return {
        "candidate_predictions": candidates,
        "candidate_evaluation": _evaluate_predictions(candidates),
        "fixed_predictions": pd.concat(fixed_parts, ignore_index=True),
        "runtime": pd.DataFrame(runtime_rows),
        "component_runtime": pd.DataFrame(component_runtime_rows),
    }


def assemble_nested_classical_predictions(
    candidates: pd.DataFrame,
    fixed_predictions: pd.DataFrame,
    folds: pd.DataFrame,
    selected_thresholds: pd.DataFrame,
) -> pd.DataFrame:
    """Keep each family's outer-test prediction at its fold-selected threshold."""
    outer = folds[folds["role"].eq("outer_test")][
        ["outer_fold", "FAM"]
    ].merge(selected_thresholds, on="outer_fold", validate="many_to_one")
    selected_parts = []
    for row in outer.itertuples(index=False):
        part = candidates[
            candidates["FAM"].eq(row.FAM)
            & np.isclose(candidates["threshold"], row.selected_threshold)
        ].copy()
        if part.empty:
            raise ValueError(f"Missing clustering prediction for {row.FAM}")
        part["method_name"] = "clustering_nested_threshold"
        part["outer_fold"] = row.outer_fold
        selected_parts.append(part)
    clustering = pd.concat(selected_parts, ignore_index=True)

    fold_by_family = outer.set_index("FAM")["outer_fold"].to_dict()
    fixed = fixed_predictions.copy()
    fixed["outer_fold"] = fixed["FAM"].map(fold_by_family)
    if fixed["outer_fold"].isna().any():
        raise AssertionError("Every fixed prediction needs an outer fold")
    return pd.concat([clustering, fixed], ignore_index=True)


def benchmark_full_geometry(
    rows: pd.DataFrame,
    embedding_dir: str | Path,
    checkpoint_path: str | Path,
    probe_path: str | Path,
) -> pd.DataFrame:
    """Benchmark the deployed full-geometry architecture with cached embeddings."""
    embedding_dir = Path(embedding_dir)
    model, mean, scale, checkpoint = load_deepsets_checkpoint(checkpoint_path)
    variant = checkpoint.get("feature_variant")
    if variant not in {"full_geometry", "nested_full_geometry"}:
        raise ValueError(
            f"Expected a full-geometry checkpoint, got {variant}"
        )
    probe = np.load(probe_path)
    top_indices = probe["top_indices"].astype(np.int64)
    raw_coefficient = probe["raw_coefficient"].astype(np.float32)

    model.eval()
    with torch.inference_mode():
        model(torch.zeros((8, len(mean)), dtype=torch.float32))

    records = []
    for family_id, group in rows.groupby("FAM", sort=False):
        started = time.perf_counter()
        stored_names = pd.read_csv(
            embedding_dir / f"{family_id}_names.csv"
        )["sequence"].astype(str)
        embedding = np.load(
            embedding_dir / f"{family_id}_embeddings.npy",
        ).astype(np.float32)
        name_to_index = {
            name: index for index, name in enumerate(stored_names)
        }
        order = [name_to_index[name] for name in group["sequence"].astype(str)]
        embedding = embedding[order]
        embedding_cache_load_seconds = time.perf_counter() - started

        started = time.perf_counter()
        geometry = family_geometry_features(
            embedding,
            top_indices,
            raw_coefficient,
        )
        geometry_seconds = time.perf_counter() - started

        started = time.perf_counter()
        features = build_feature_variant(
            "full_geometry",
            embedding,
            np.empty((len(embedding), 0), dtype=np.float32),
            np.empty((len(embedding), 0), dtype=np.float32),
            geometry,
            top_indices,
        )
        standardized = ((features - mean) / scale).astype(np.float32)
        feature_assembly_seconds = time.perf_counter() - started

        tensor = torch.from_numpy(standardized)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model(tensor)
            _ = float(output["weight"].sum())
        model_seconds = time.perf_counter() - started
        downstream_seconds = (
            geometry_seconds + feature_assembly_seconds + model_seconds
        )
        records.append(
            {
                "FAM": family_id,
                "ANO": len(group),
                "embedding_cache_load_seconds": embedding_cache_load_seconds,
                "geometry_seconds": geometry_seconds,
                "feature_assembly_seconds": feature_assembly_seconds,
                "model_seconds": model_seconds,
                "downstream_seconds": downstream_seconds,
                "cached_input_total_seconds": (
                    embedding_cache_load_seconds + downstream_seconds
                ),
            }
        )
    return pd.DataFrame(records)


def build_runtime_comparison(
    classical_runtime: pd.DataFrame,
    component_runtime: pd.DataFrame,
    folds: pd.DataFrame,
    selected_thresholds: pd.DataFrame,
    full_geometry_runtime: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    outer = folds[folds["role"].eq("outer_test")][
        ["outer_fold", "FAM"]
    ].merge(selected_thresholds, on="outer_fold", validate="many_to_one")
    selected_component = component_runtime.merge(
        outer[["FAM", "selected_threshold"]],
        left_on=["FAM", "threshold"],
        right_on=["FAM", "selected_threshold"],
        validate="one_to_one",
    )[["FAM", "component_seconds"]]
    runtime = classical_runtime.merge(
        selected_component,
        on="FAM",
        validate="one_to_one",
    )
    runtime["henikoff_seconds"] = (
        runtime["alignment_encode_seconds"]
        + runtime["henikoff_compute_seconds"]
    )
    runtime["clustering_nested_threshold_seconds"] = (
        runtime["alignment_encode_seconds"]
        + runtime["clustering_identity_seconds"]
        + runtime["component_seconds"]
    )

    long_parts = []
    columns = {
        "taxonomic_organism_code": "taxonomic_organism_seconds",
        "taxonomic_coarse": "taxonomic_coarse_seconds",
        "henikoff": "henikoff_seconds",
        "clustering_nested_threshold": "clustering_nested_threshold_seconds",
    }
    for method_name, column in columns.items():
        part = runtime[["FAM", "ANO", column]].rename(
            columns={column: "seconds"}
        )
        part["method_name"] = method_name
        part["input_state"] = "aligned sequences in memory"
        long_parts.append(part)
    full = full_geometry_runtime[
        ["FAM", "ANO", "downstream_seconds"]
    ].rename(columns={"downstream_seconds": "seconds"})
    full["method_name"] = "nested_full_geometry"
    full["input_state"] = "cached ESM-C embeddings in memory"
    long_parts.append(full)
    long = pd.concat(long_parts, ignore_index=True)

    summary_rows = []
    for (method_name, input_state), group in long.groupby(
        ["method_name", "input_state"],
        sort=False,
    ):
        summary_rows.append(
            {
                "method_name": method_name,
                "input_state": input_state,
                "n_families": group["FAM"].nunique(),
                "n_sequences": int(group["ANO"].sum()),
                "total_seconds": float(group["seconds"].sum()),
                "median_family_ms": 1000 * float(group["seconds"].median()),
                "p95_family_ms": 1000
                * float(group["seconds"].quantile(0.95)),
                "max_family_seconds": float(group["seconds"].max()),
            }
        )
    return long, pd.DataFrame(summary_rows)


def _comparison_plot(
    summary: pd.DataFrame,
    runtime_summary: pd.DataFrame,
    output_path: str | Path,
) -> None:
    order = [
        "nested_full_geometry",
        "nested_pca_density",
        "clustering_nested_threshold",
        "henikoff",
        "taxonomic_organism_code",
        "taxonomic_coarse",
    ]
    quality = summary.set_index("method_name").reindex(order).dropna(how="all")
    runtime = (
        runtime_summary.set_index("method_name")
        .reindex([name for name in order if name != "nested_pca_density"])
        .dropna(how="all")
    )
    labels = {
        "nested_full_geometry": "Full geometry",
        "nested_pca_density": "PCA + density",
        "clustering_nested_threshold": "Clustering",
        "henikoff": "Henikoff",
        "taxonomic_organism_code": "Taxonomic: organism",
        "taxonomic_coarse": "Taxonomic: coarse",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(
        [labels[index] for index in quality.index][::-1],
        quality["spearman_mean"].to_numpy()[::-1],
        color="#3b82f6",
    )
    axes[0].set_xlabel("Macro mean Spearman")
    axes[0].set_title("Quality on the same 180 outer-test families")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(
        [labels[index] for index in runtime.index][::-1],
        runtime["total_seconds"].to_numpy()[::-1],
        color="#f59e0b",
    )
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Total downstream time, seconds (log scale)")
    axes[1].set_title("Weight computation after prerequisite inputs")
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_classical_comparison(
    rows: pd.DataFrame,
    families: dict[str, dict],
    folds: pd.DataFrame,
    nested_evaluation: pd.DataFrame,
    nested_predictions: pd.DataFrame,
    embedding_dir: str | Path,
    checkpoint_path: str | Path,
    probe_path: str | Path,
    output_dir: str | Path,
    thresholds: tuple[float, ...] = CLUSTERING_THRESHOLDS,
    reuse_artifacts: bool = True,
) -> dict[str, pd.DataFrame | dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    required_paths = {
        "candidate_predictions": output_dir
        / "clustering_candidate_predictions.csv.gz",
        "candidate_evaluation": output_dir
        / "clustering_candidate_per_family.csv",
        "fixed_predictions": output_dir / "classical_fixed_predictions.csv.gz",
        "runtime": output_dir / "classical_runtime_raw.csv",
        "component_runtime": output_dir
        / "clustering_component_runtime.csv",
    }
    if reuse_artifacts and all(path.exists() for path in required_paths.values()):
        classical = {
            name: pd.read_csv(path)
            for name, path in required_paths.items()
        }
    else:
        classical = compute_classical_candidates(
            rows,
            families,
            thresholds=thresholds,
        )
        for name, path in required_paths.items():
            classical[name].to_csv(
                path,
                index=False,
                compression="gzip" if path.suffix == ".gz" else None,
            )

    selected, selection_scores = select_nested_clustering_thresholds(
        classical["candidate_evaluation"],
        folds,
    )
    classical_predictions = assemble_nested_classical_predictions(
        classical["candidate_predictions"],
        classical["fixed_predictions"],
        folds,
        selected,
    )
    classical_evaluation = _evaluate_predictions(classical_predictions)

    learned_evaluation = nested_evaluation[
        nested_evaluation["method_name"].isin(
            ["nested_full_geometry", "nested_pca_density"]
        )
    ].copy()
    all_evaluation = pd.concat(
        [learned_evaluation, classical_evaluation],
        ignore_index=True,
        sort=False,
    )
    quality_summary = aggregate_evaluation(all_evaluation)

    comparisons = []
    for second in CLASSICAL_METHODS:
        for metric in METRIC_NAMES:
            comparisons.append(
                paired_bootstrap(
                    all_evaluation,
                    "nested_full_geometry",
                    second,
                    metric=metric,
                    n_boot=4000,
                    seed=42,
                )
            )
    comparison_frame = pd.DataFrame(comparisons)

    full_runtime_path = output_dir / "full_geometry_runtime_by_family.csv"
    if reuse_artifacts and full_runtime_path.exists():
        full_runtime = pd.read_csv(full_runtime_path)
    else:
        full_runtime = benchmark_full_geometry(
            rows,
            embedding_dir,
            checkpoint_path,
            probe_path,
        )
        full_runtime.to_csv(full_runtime_path, index=False)

    runtime_long, runtime_summary = build_runtime_comparison(
        classical["runtime"],
        classical["component_runtime"],
        folds,
        selected,
        full_runtime,
    )

    learned_predictions = nested_predictions[
        nested_predictions["method_name"].eq("nested_full_geometry")
    ].copy()
    prediction_columns = [
        "FAM",
        "ANO",
        "sequence",
        "phylo_weight",
        "prediction_weight",
        "method_name",
        "outer_fold",
    ]
    combined_predictions = pd.concat(
        [
            learned_predictions[prediction_columns],
            classical_predictions[prediction_columns],
        ],
        ignore_index=True,
    )

    selected.to_csv(output_dir / "selected_threshold_by_fold.csv", index=False)
    selection_scores.to_csv(
        output_dir / "inner_validation_threshold_scores.csv",
        index=False,
    )
    combined_predictions.to_csv(
        output_dir / "outer_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    all_evaluation.to_csv(
        output_dir / "per_family_metrics.csv",
        index=False,
    )
    quality_summary.to_csv(
        output_dir / "quality_summary.csv",
        index=False,
    )
    comparison_frame.to_csv(
        output_dir / "paired_full_geometry_comparisons.csv",
        index=False,
    )
    runtime_long.to_csv(output_dir / "runtime_by_family.csv", index=False)
    runtime_summary.to_csv(output_dir / "runtime_summary.csv", index=False)

    embedding_all_families_seconds = 4295.765575
    all_sequences = 65_675
    train_sequences = int(rows["ANO"].groupby(rows["FAM"]).first().sum())
    runtime_context = {
        "classical_input": "aligned sequences already parsed in memory",
        "full_geometry_input": "cached ESM-C 300M embeddings in memory",
        "timing_scope": (
            "single-process wall-clock method computation; parsing PANDIT and "
            "loading model/checkpoint are excluded"
        ),
        "measured_embedding_cell_seconds_all_300_families": (
            embedding_all_families_seconds
        ),
        "embedding_cell_sequences_all_300_families": all_sequences,
        "embedding_cell_device": "cuda",
        "embedding_cell_scope": (
            "entire original notebook embedding cell, including model load"
        ),
        "train_families": rows["FAM"].nunique(),
        "train_sequences": train_sequences,
        "estimated_embedding_seconds_train_by_sequence_count": (
            embedding_all_families_seconds
            * train_sequences
            / all_sequences
        ),
        "estimate_warning": (
            "The 180-family embedding time is a proportional estimate, not a "
            "new measurement."
        ),
        "clustering_identity_definition": (
            "aligned matches divided by columns where neither sequence has a "
            "gap; connected components; inverse component size"
        ),
        "threshold_selection": (
            "macro mean Spearman on inner-validation families separately "
            "inside each outer fold"
        ),
    }
    (output_dir / "runtime_context.json").write_text(
        json.dumps(runtime_context, indent=2, default=json_default)
    )
    _comparison_plot(
        quality_summary,
        runtime_summary,
        output_dir / "classical_comparison.png",
    )
    return {
        "selected_thresholds": selected,
        "selection_scores": selection_scores,
        "predictions": combined_predictions,
        "evaluation": all_evaluation,
        "quality_summary": quality_summary,
        "comparisons": comparison_frame,
        "runtime_by_family": runtime_long,
        "runtime_summary": runtime_summary,
        "runtime_context": runtime_context,
    }
