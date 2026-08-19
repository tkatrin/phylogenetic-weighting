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

from analysis.esm2_150m import (
    EMBEDDING_DIMENSION,
    MODEL_ID,
    MODEL_NAME,
    embed_family,
    load_family_fasta_in_row_order,
    synchronize,
    torch_dtype,
    validate_embedding_artifact,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--raw-fasta-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            ".torch-cache/hub/checkpoints/esm2_t30_150M_UR50D.pt"
        ),
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=128)
    parser.add_argument("--limit-families", type=int)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    embedding_dir = args.output / "embeddings"
    embedding_dir.mkdir(parents=True, exist_ok=True)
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
    library_import_seconds = time.perf_counter() - PROCESS_STARTED

    import esm

    synchronize(device)
    started = time.perf_counter()
    model_data = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    model, alphabet = esm.pretrained.load_model_and_alphabet_core(
        MODEL_NAME,
        model_data,
        regression_data=None,
    )
    del model_data
    model = model.to(dtype=dtype, device=device).eval()
    batch_converter = alphabet.get_batch_converter()
    synchronize(device)
    model_load_seconds = time.perf_counter() - started
    if int(model.embed_dim) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected hidden size {EMBEDDING_DIMENSION}, "
            f"got {model.embed_dim}"
        )

    timing_rows = []
    for position, (family_id, group) in enumerate(
        rows.groupby("FAM", sort=False),
        start=1,
    ):
        names, sequences, fasta_read_seconds = load_family_fasta_in_row_order(
            family_id,
            group,
            args.raw_fasta_dir,
        )
        names_path = embedding_dir / f"{family_id}_names.csv"
        embedding_path = embedding_dir / f"{family_id}_embeddings.npy"
        if args.reuse and validate_embedding_artifact(
            names_path,
            embedding_path,
            names,
        ):
            timing_rows.append(
                {
                    "FAM": family_id,
                    "ANO": len(group),
                    "raw_residues": sum(map(len, sequences)),
                    "fasta_read_seconds": fasta_read_seconds,
                    "embedding_seconds": np.nan,
                    "save_seconds": 0.0,
                    "n_batches": np.nan,
                    "padded_tokens": np.nan,
                    "residue_tokens": sum(map(len, sequences)),
                    "reused_artifact": True,
                }
            )
            continue
        embedding, embedding_timing = embed_family(
            model,
            batch_converter,
            sequences,
            device,
            token_budget=args.token_budget,
            max_batch_size=args.max_batch_size,
        )
        started = time.perf_counter()
        np.save(embedding_path, embedding)
        pd.DataFrame({"sequence": names}).to_csv(names_path, index=False)
        save_seconds = time.perf_counter() - started
        timing_rows.append(
            {
                "FAM": family_id,
                "ANO": len(group),
                "raw_residues": sum(map(len, sequences)),
                "fasta_read_seconds": fasta_read_seconds,
                **embedding_timing,
                "save_seconds": save_seconds,
                "reused_artifact": False,
            }
        )
        if position % 5 == 0 or position == len(family_order):
            measured = [
                row["embedding_seconds"]
                for row in timing_rows
                if np.isfinite(row["embedding_seconds"])
            ]
            print(
                f"ESM-2 150M embeddings: {position}/{len(family_order)} "
                f"families; measured compute {sum(measured):.1f}s"
            )

    runtime = pd.DataFrame(timing_rows)
    if runtime["reused_artifact"].any():
        warm_seconds = None
        cold_seconds = None
    else:
        warm_seconds = float(
            runtime["fasta_read_seconds"].sum()
            + runtime["embedding_seconds"].sum()
        )
        cold_seconds = model_load_seconds + warm_seconds
    summary = {
        "method_name": "esm2_150m_embedding_generation",
        "model_id": args.model_id,
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "embedding_dimension": int(model.embed_dim),
        "num_hidden_layers": int(model.num_layers),
        "token_budget": args.token_budget,
        "max_batch_size": args.max_batch_size,
        "library_import_seconds": library_import_seconds,
        "model_and_alphabet_load_seconds": model_load_seconds,
        "warm_raw_fasta_to_embeddings_seconds": warm_seconds,
        "cold_raw_fasta_to_embeddings_seconds": cold_seconds,
        "embedding_compute_seconds": (
            None
            if runtime["embedding_seconds"].isna().any()
            else float(runtime["embedding_seconds"].sum())
        ),
        "artifact_save_seconds": float(runtime["save_seconds"].sum()),
        "reused_any_artifacts": bool(runtime["reused_artifact"].any()),
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
        "software_installation_and_model_download_time_included": False,
        "pooling": "last hidden layer; residue-only arithmetic mean",
    }
    runtime.to_csv(args.output / "embedding_runtime_by_family.csv", index=False)
    (args.output / "embedding_runtime_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
