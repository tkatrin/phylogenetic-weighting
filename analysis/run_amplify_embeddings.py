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

from analysis.amplify_models import (
    MODEL_SPECS,
    configure_for_embedding,
    embed_family,
    install_non_cuda_xformers_compat,
    synchronize,
    torch_dtype,
)
from analysis.esm2_150m import (
    load_family_fasta_in_row_order,
    validate_embedding_artifact,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-key",
        choices=sorted(MODEL_SPECS),
        required=True,
    )
    parser.add_argument("--model-id")
    parser.add_argument("--revision")
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--raw-fasta-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf-cache-amplify"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=128)
    parser.add_argument("--limit-families", type=int, default=80)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    spec = MODEL_SPECS[args.model_key]
    model_id = args.model_id or spec.model_id
    revision = args.revision or spec.revision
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

    used_xformers_compat = install_non_cuda_xformers_compat(device)
    from transformers import AutoModel, AutoTokenizer

    synchronize(device)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
        revision=revision,
    )
    model = AutoModel.from_pretrained(
        model_id,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
        revision=revision,
    )
    model = model.to(dtype=dtype, device=device).eval()
    patched_non_cuda_attention = configure_for_embedding(model, device)
    synchronize(device)
    model_load_seconds = time.perf_counter() - started

    hidden_size = int(getattr(model.config, "hidden_size"))
    if hidden_size != spec.embedding_dimension:
        raise ValueError(
            f"Expected hidden size {spec.embedding_dimension}, got {hidden_size}"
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
            expected_dimension=spec.embedding_dimension,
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
            tokenizer,
            sequences,
            device,
            token_budget=args.token_budget,
            max_batch_size=args.max_batch_size,
            expected_dimension=spec.embedding_dimension,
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
                f"{spec.display_name} embeddings: "
                f"{position}/{len(family_order)} families; "
                f"measured compute {sum(measured):.1f}s"
            )

    runtime = pd.DataFrame(timing_rows)
    reused = bool(runtime["reused_artifact"].any())
    warm_seconds = (
        None
        if reused
        else float(
            runtime["fasta_read_seconds"].sum()
            + runtime["embedding_seconds"].sum()
        )
    )
    summary = {
        "method_name": f"{spec.key}_embedding_generation",
        "model_key": spec.key,
        "model_id": model_id,
        "model_revision": revision,
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "embedding_dimension": hidden_size,
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "token_budget": args.token_budget,
        "max_batch_size": args.max_batch_size,
        "used_non_cuda_xformers_compat": used_xformers_compat,
        "patched_non_cuda_attention_reshape": patched_non_cuda_attention,
        "library_import_seconds": library_import_seconds,
        "model_and_tokenizer_load_seconds": model_load_seconds,
        "warm_raw_fasta_to_embeddings_seconds": warm_seconds,
        "cold_raw_fasta_to_embeddings_seconds": (
            None if warm_seconds is None else model_load_seconds + warm_seconds
        ),
        "embedding_compute_seconds": (
            None
            if runtime["embedding_seconds"].isna().any()
            else float(runtime["embedding_seconds"].sum())
        ),
        "artifact_save_seconds": float(runtime["save_seconds"].sum()),
        "reused_any_artifacts": reused,
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
        "software_installation_and_model_download_time_included": False,
        "pooling": (
            "final normalized hidden layer; residue-only arithmetic mean; "
            "unused MLM decoder replaced by identity; non-CUDA attention "
            "uses PyTorch scaled_dot_product_attention"
        ),
    }
    runtime.to_csv(args.output / "embedding_runtime_by_family.csv", index=False)
    (args.output / "embedding_runtime_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
