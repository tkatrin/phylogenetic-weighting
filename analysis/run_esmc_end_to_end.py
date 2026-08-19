from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

PROCESS_STARTED = time.perf_counter()

import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import load_deepsets_checkpoint
from analysis.embedding_feature_study import (
    build_feature_variant,
    family_geometry_features,
)
from analysis.end_to_end_benchmark import read_fasta


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def token_budget_batches(
    sequences: list[str],
    token_budget: int,
    max_batch_size: int,
) -> list[list[int]]:
    """Length-bucket sequences while bounding padded tokens per batch."""
    order = sorted(range(len(sequences)), key=lambda index: len(sequences[index]))
    batches: list[list[int]] = []
    current: list[int] = []
    current_max = 0
    for index in order:
        proposed_max = max(current_max, len(sequences[index]) + 2)
        proposed_size = len(current) + 1
        if current and (
            proposed_max * proposed_size > token_budget
            or proposed_size > max_batch_size
        ):
            batches.append(current)
            current = []
            current_max = 0
        current.append(index)
        current_max = max(current_max, len(sequences[index]) + 2)
    if current:
        batches.append(current)
    return batches


def embed_family(
    esmc,
    sequences: list[str],
    device: torch.device,
    token_budget: int,
    max_batch_size: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    batches = token_budget_batches(
        sequences,
        token_budget=token_budget,
        max_batch_size=max_batch_size,
    )
    embeddings = np.empty((len(sequences), 960), dtype=np.float32)
    padded_tokens = 0
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for indices in batches:
            batch_sequences = [sequences[index] for index in indices]
            sequence_tokens = esmc._tokenize(batch_sequences)
            padded_tokens += int(sequence_tokens.numel())
            output = esmc(sequence_tokens=sequence_tokens)
            pooled = torch.stack(
                [
                    output.embeddings[position, 1 : len(sequence) + 1].mean(0)
                    for position, sequence in enumerate(batch_sequences)
                ]
            )
            pooled_cpu = pooled.float().cpu().numpy()
            embeddings[indices] = pooled_cpu
            del output, pooled, pooled_cpu, sequence_tokens
    synchronize(device)
    seconds = time.perf_counter() - started
    return embeddings, {
        "embedding_seconds": seconds,
        "n_batches": len(batches),
        "padded_tokens": padded_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--raw-fasta-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-embedding-dir", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--token-budget", type=int, default=4096)
    parser.add_argument("--max-batch-size", type=int, default=64)
    parser.add_argument("--limit-families", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    rows = pd.read_csv(args.rows)
    rows = rows[rows["split"].eq("train")].reset_index(drop=True)
    family_order = rows["FAM"].drop_duplicates().tolist()
    if args.limit_families is not None:
        family_order = family_order[: args.limit_families]
        rows = rows[rows["FAM"].isin(family_order)].reset_index(drop=True)

    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    library_import_seconds = time.perf_counter() - PROCESS_STARTED

    from esm.models.esmc import ESMC

    synchronize(device)
    started = time.perf_counter()
    esmc = ESMC.from_pretrained("esmc_300m", device=device).eval()
    synchronize(device)
    esmc_load_seconds = time.perf_counter() - started

    synchronize(device)
    started = time.perf_counter()
    predictor, mean, scale, checkpoint = load_deepsets_checkpoint(
        args.checkpoint
    )
    predictor = predictor.to(device).eval()
    probe = np.load(args.probe)
    top_indices = probe["top_indices"].astype(np.int64)
    raw_coefficient = probe["raw_coefficient"].astype(np.float32)
    synchronize(device)
    predictor_load_seconds = time.perf_counter() - started
    if checkpoint.get("feature_variant") != "full_geometry":
        raise ValueError("Expected a full_geometry checkpoint")

    timing_rows = []
    prediction_parts = []
    reference_check: dict[str, float | str] | None = None
    for position, (family_id, group) in enumerate(
        rows.groupby("FAM", sort=False),
        start=1,
    ):
        started = time.perf_counter()
        names, sequences = read_fasta(
            args.raw_fasta_dir / f"{family_id}.fasta"
        )
        fasta_read_seconds = time.perf_counter() - started
        expected_names = group["sequence"].astype(str).tolist()
        if names != expected_names:
            raise ValueError(f"Raw FASTA order mismatch for {family_id}")

        embedding, embedding_timing = embed_family(
            esmc,
            sequences,
            device,
            token_budget=args.token_budget,
            max_batch_size=args.max_batch_size,
        )
        if reference_check is None and args.reference_embedding_dir is not None:
            reference_names = pd.read_csv(
                args.reference_embedding_dir / f"{family_id}_names.csv"
            )["sequence"].astype(str).tolist()
            reference_embedding = np.load(
                args.reference_embedding_dir / f"{family_id}_embeddings.npy"
            ).astype(np.float32)
            reference_order = {
                name: index for index, name in enumerate(reference_names)
            }
            reference_embedding = reference_embedding[
                [reference_order[name] for name in names]
            ]
            row_cosine = np.sum(embedding * reference_embedding, axis=1) / (
                np.linalg.norm(embedding, axis=1)
                * np.linalg.norm(reference_embedding, axis=1)
                + 1e-12
            )
            reference_check = {
                "FAM": family_id,
                "mean_absolute_difference": float(
                    np.mean(np.abs(embedding - reference_embedding))
                ),
                "mean_row_cosine": float(np.mean(row_cosine)),
                "min_row_cosine": float(np.min(row_cosine)),
            }

        started = time.perf_counter()
        geometry = family_geometry_features(
            embedding,
            top_indices,
            raw_coefficient,
        )
        features = build_feature_variant(
            "full_geometry",
            embedding,
            np.empty((len(embedding), 0), dtype=np.float32),
            np.empty((len(embedding), 0), dtype=np.float32),
            geometry,
            top_indices,
        )
        standardized = ((features - mean) / scale).astype(np.float32)
        feature_seconds = time.perf_counter() - started

        tensor = torch.from_numpy(standardized).to(device)
        synchronize(device)
        started = time.perf_counter()
        with torch.inference_mode():
            prediction = predictor(tensor)["weight"].float().cpu().numpy()
        synchronize(device)
        predictor_seconds = time.perf_counter() - started
        downstream_seconds = feature_seconds + predictor_seconds
        family_total_seconds = (
            fasta_read_seconds
            + float(embedding_timing["embedding_seconds"])
            + downstream_seconds
        )
        timing_rows.append(
            {
                "FAM": family_id,
                "ANO": len(group),
                "raw_residues": sum(map(len, sequences)),
                "fasta_read_seconds": fasta_read_seconds,
                **embedding_timing,
                "feature_seconds": feature_seconds,
                "predictor_seconds": predictor_seconds,
                "downstream_seconds": downstream_seconds,
                "family_total_seconds": family_total_seconds,
            }
        )
        part = group[
            ["FAM", "ANO", "sequence", "phylo_weight"]
        ].copy()
        part["prediction_weight"] = prediction
        prediction_parts.append(part)
        del embedding, geometry, features, standardized, tensor
        if position % 5 == 0 or position == len(family_order):
            elapsed = sum(row["family_total_seconds"] for row in timing_rows)
            print(
                f"ESM-C end-to-end: {position}/{len(family_order)} families; "
                f"warm pipeline {elapsed:.1f} s"
            )

    runtime = pd.DataFrame(timing_rows)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    warm_seconds = float(runtime["family_total_seconds"].sum())
    cold_seconds = esmc_load_seconds + predictor_load_seconds + warm_seconds
    summary = {
        "method_name": "full_geometry_end_to_end",
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "device": str(device),
        "dtype": str(next(esmc.parameters()).dtype),
        "token_budget": args.token_budget,
        "max_batch_size": args.max_batch_size,
        "library_import_seconds": library_import_seconds,
        "esmc_model_load_seconds": esmc_load_seconds,
        "predictor_load_seconds": predictor_load_seconds,
        "warm_total_seconds": warm_seconds,
        "cold_total_seconds": cold_seconds,
        "process_cold_total_seconds": library_import_seconds + cold_seconds,
        "embedding_seconds": float(runtime["embedding_seconds"].sum()),
        "downstream_seconds": float(runtime["downstream_seconds"].sum()),
        "fasta_read_seconds": float(runtime["fasta_read_seconds"].sum()),
        "median_family_seconds": float(runtime["family_total_seconds"].median()),
        "p95_family_seconds": float(
            runtime["family_total_seconds"].quantile(0.95)
        ),
        "max_family_seconds": float(runtime["family_total_seconds"].max()),
        "reference_embedding_check": reference_check,
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
        "software_installation_and_model_download_time_included": False,
        "cold_definition": (
            "ESM-C checkpoint load from local cache + trained predictor/probe "
            "load + raw FASTA to weights"
        ),
        "process_cold_definition": (
            "Python/library imports + cold definition; interpreter startup "
            "before this script's first timer is not included"
        ),
        "warm_definition": (
            "models already resident; raw FASTA to weights, with no cached "
            "embeddings or geometry"
        ),
    }
    runtime.to_csv(args.output / "full_geometry_runtime_by_family.csv", index=False)
    predictions.to_csv(
        args.output / "full_geometry_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    (args.output / "full_geometry_runtime_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
