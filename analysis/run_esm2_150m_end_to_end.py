from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from pathlib import Path

PROCESS_STARTED = time.perf_counter()

import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import load_deepsets_checkpoint
from analysis.embedding_feature_study import family_geometry_features
from analysis.esm2_150m import (
    EMBEDDING_DIMENSION,
    MODEL_ID,
    MODEL_NAME,
    embed_family,
    load_family_fasta_in_row_order,
    synchronize,
    torch_dtype,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--raw-fasta-dir", type=Path, required=True)
    parser.add_argument("--predictor-checkpoint", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument(
        "--esm2-checkpoint",
        type=Path,
        default=Path(
            ".torch-cache/hub/checkpoints/esm2_t30_150M_UR50D.pt"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=128)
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
    dtype = torch_dtype(args.dtype)

    import esm

    library_import_seconds = time.perf_counter() - PROCESS_STARTED
    synchronize(device)
    started = time.perf_counter()
    model_data = torch.load(
        args.esm2_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Regression weights not found",
        )
        esmc, alphabet = esm.pretrained.load_model_and_alphabet_core(
            MODEL_NAME,
            model_data,
            regression_data=None,
        )
    del model_data
    esmc = esmc.to(dtype=dtype, device=device).eval()
    batch_converter = alphabet.get_batch_converter()
    synchronize(device)
    esm2_load_seconds = time.perf_counter() - started
    if int(esmc.embed_dim) != EMBEDDING_DIMENSION:
        raise ValueError("Unexpected ESM-2 embedding dimension")

    synchronize(device)
    started = time.perf_counter()
    predictor, mean, scale, checkpoint = load_deepsets_checkpoint(
        args.predictor_checkpoint
    )
    predictor = predictor.to(device).eval()
    probe = np.load(args.probe)
    top_indices = probe["top_indices"].astype(np.int64)
    raw_coefficient = probe["raw_coefficient"].astype(np.float32)
    synchronize(device)
    predictor_load_seconds = time.perf_counter() - started
    if checkpoint.get("feature_variant") != "nested_full_geometry":
        raise ValueError("Expected a nested_full_geometry checkpoint")
    if len(mean) != EMBEDDING_DIMENSION + 96:
        raise ValueError(f"Unexpected predictor input dimension: {len(mean)}")

    timing_rows = []
    for position, (family_id, group) in enumerate(
        rows.groupby("FAM", sort=False),
        start=1,
    ):
        _, sequences, fasta_read_seconds = load_family_fasta_in_row_order(
            family_id,
            group,
            args.raw_fasta_dir,
        )
        embedding, embedding_timing = embed_family(
            esmc,
            batch_converter,
            sequences,
            device,
            token_budget=args.token_budget,
            max_batch_size=args.max_batch_size,
        )
        started = time.perf_counter()
        geometry = family_geometry_features(
            embedding,
            top_indices,
            raw_coefficient,
        )
        features = np.hstack([embedding, geometry]).astype(
            np.float32,
            copy=False,
        )
        standardized = ((features - mean) / scale).astype(np.float32)
        feature_seconds = time.perf_counter() - started

        tensor = torch.from_numpy(standardized).to(device)
        synchronize(device)
        started = time.perf_counter()
        with torch.inference_mode():
            prediction = predictor(tensor)["weight"]
            _ = float(prediction.sum().float().cpu())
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
        del embedding, geometry, features, standardized, tensor, prediction
        if position % 5 == 0 or position == len(family_order):
            elapsed = sum(
                row["family_total_seconds"] for row in timing_rows
            )
            print(
                f"ESM-2 150M end-to-end: {position}/{len(family_order)} "
                f"families; warm pipeline {elapsed:.1f}s",
                flush=True,
            )

    runtime = pd.DataFrame(timing_rows)
    warm_seconds = float(runtime["family_total_seconds"].sum())
    cold_seconds = esm2_load_seconds + predictor_load_seconds + warm_seconds
    summary = {
        "method_name": "esm2_150m_full_geometry_end_to_end",
        "model_id": MODEL_ID,
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "device": str(device),
        "dtype": str(next(esmc.parameters()).dtype),
        "embedding_dimension": int(esmc.embed_dim),
        "num_hidden_layers": int(esmc.num_layers),
        "parameter_count": int(
            sum(parameter.numel() for parameter in esmc.parameters())
        ),
        "token_budget": args.token_budget,
        "max_batch_size": args.max_batch_size,
        "runtime_predictor_checkpoint": str(args.predictor_checkpoint),
        "runtime_probe": str(args.probe),
        "runtime_checkpoint_role": (
            "outer fold 0; weights do not affect architecture latency"
        ),
        "quality_source": (
            "out-of-fold predictions from all five nested-CV checkpoints"
        ),
        "library_import_seconds": library_import_seconds,
        "esm2_model_load_seconds": esm2_load_seconds,
        "predictor_and_probe_load_seconds": predictor_load_seconds,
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
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
        "software_installation_and_model_download_time_included": False,
        "warm_definition": (
            "models already resident; raw FASTA to weights with no cached "
            "embeddings or geometry"
        ),
        "cold_definition": (
            "local ESM-2 checkpoint + predictor/probe load + raw FASTA to "
            "weights"
        ),
    }
    runtime.to_csv(
        args.output / "end_to_end_runtime_by_family.csv",
        index=False,
    )
    (args.output / "end_to_end_runtime_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
