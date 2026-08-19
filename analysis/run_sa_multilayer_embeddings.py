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
    embed_family_layers,
    install_non_cuda_xformers_compat,
    synchronize,
    torch_dtype,
)
from analysis.esm2_150m import (
    load_family_fasta_in_row_order,
    validate_embedding_artifact,
)

LIBRARY_IMPORT_SECONDS = time.perf_counter() - PROCESS_STARTED


def _layer_directory(output: Path, layer_number: int) -> Path:
    return output / "embeddings" / f"layer_{layer_number}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--raw-fasta-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".hf-cache-amplify"),
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=128)
    parser.add_argument("--limit-families", type=int, default=80)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=("train",),
        choices=("train", "validation", "test"),
    )
    parser.add_argument(
        "--layers",
        nargs="+",
        type=int,
        default=(6, 12, 18, 24),
    )
    parser.add_argument(
        "--normalize-intermediate",
        action="store_true",
        help=(
            "Apply the trained final RMSNorm to intermediate layers; "
            "the default follows AMPLIFY hidden_states and leaves them raw"
        ),
    )
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    spec = MODEL_SPECS["sa_amplify_120m"]
    layer_numbers = tuple(dict.fromkeys(args.layers))
    args.output.mkdir(parents=True, exist_ok=True)
    for layer_number in layer_numbers:
        _layer_directory(args.output, layer_number).mkdir(
            parents=True,
            exist_ok=True,
        )
    rows = pd.read_csv(args.rows)
    rows = rows[rows["split"].isin(args.splits)].reset_index(drop=True)
    family_order = rows["FAM"].drop_duplicates().iloc[
        : args.limit_families
    ]
    rows = rows[rows["FAM"].isin(family_order)].reset_index(drop=True)

    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    dtype = torch_dtype(args.dtype)
    used_xformers_compat = install_non_cuda_xformers_compat(device)
    from transformers import AutoModel, AutoTokenizer

    synchronize(device)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
        revision=spec.revision,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        spec.model_id,
        trust_remote_code=True,
        cache_dir=args.cache_dir,
        revision=spec.revision,
        local_files_only=True,
    )
    model = model.to(dtype=dtype, device=device).eval()
    patched_attention = configure_for_embedding(model, device)
    synchronize(device)
    model_load_seconds = time.perf_counter() - started
    if max(layer_numbers) > int(model.config.num_hidden_layers):
        raise ValueError("Requested layer exceeds the model depth")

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
        valid = args.reuse and all(
            validate_embedding_artifact(
                _layer_directory(args.output, layer_number)
                / f"{family_id}_names.csv",
                _layer_directory(args.output, layer_number)
                / f"{family_id}_embeddings.npy",
                names,
                expected_dimension=spec.embedding_dimension,
            )
            for layer_number in layer_numbers
        )
        if valid:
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

        embeddings, embedding_timing = embed_family_layers(
            model,
            tokenizer,
            sequences,
            device,
            token_budget=args.token_budget,
            max_batch_size=args.max_batch_size,
            layer_numbers=layer_numbers,
            expected_dimension=spec.embedding_dimension,
            normalize_intermediate=args.normalize_intermediate,
        )
        started = time.perf_counter()
        for layer_number, embedding in embeddings.items():
            layer_dir = _layer_directory(args.output, layer_number)
            np.save(
                layer_dir / f"{family_id}_embeddings.npy",
                embedding,
            )
            pd.DataFrame({"sequence": names}).to_csv(
                layer_dir / f"{family_id}_names.csv",
                index=False,
            )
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
                f"SaAMPLIFY multilayer embeddings: "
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
        "method_name": "sa_amplify_120m_multilayer_embedding_generation",
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "selected_layers_one_based": list(layer_numbers),
        "intermediate_layer_normalization": (
            "the trained final RMSNorm is applied to every selected layer"
            if args.normalize_intermediate
            else (
                "raw AMPLIFY hidden_states for intermediate layers; "
                "trained final RMSNorm for the final layer only"
            )
        ),
        "pooling": "residue-only arithmetic mean for every selected layer",
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "embedding_dimension_per_layer": spec.embedding_dimension,
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "token_budget": args.token_budget,
        "max_batch_size": args.max_batch_size,
        "used_non_cuda_xformers_compat": used_xformers_compat,
        "patched_non_cuda_attention_reshape": patched_attention,
        "library_import_seconds": LIBRARY_IMPORT_SECONDS,
        "model_and_tokenizer_load_seconds": model_load_seconds,
        "warm_raw_fasta_to_multilayer_embeddings_seconds": warm_seconds,
        "embedding_compute_seconds": (
            None
            if runtime["embedding_seconds"].isna().any()
            else float(runtime["embedding_seconds"].sum())
        ),
        "artifact_save_seconds": float(runtime["save_seconds"].sum()),
        "reused_any_artifacts": reused,
        "software_installation_and_model_download_time_included": False,
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
    }
    runtime.to_csv(
        args.output / "multilayer_embedding_runtime_by_family.csv",
        index=False,
    )
    (
        args.output / "multilayer_embedding_runtime_summary.json"
    ).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
