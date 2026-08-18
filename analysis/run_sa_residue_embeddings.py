from __future__ import annotations

import argparse
import hashlib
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
    embed_family_projected_residues,
    fixed_gaussian_projection,
    install_non_cuda_xformers_compat,
    synchronize,
    torch_dtype,
)
from analysis.esm2_150m import load_family_fasta_in_row_order

LIBRARY_IMPORT_SECONDS = time.perf_counter() - PROCESS_STARTED


def _artifact_paths(output: Path, family_id: str) -> dict[str, Path]:
    family_dir = output / "families"
    return {
        "names": family_dir / f"{family_id}_names.csv",
        "projected_residues": (
            family_dir / f"{family_id}_projected_residues.npy"
        ),
        "offsets": family_dir / f"{family_id}_offsets.npy",
        "summaries": family_dir / f"{family_id}_summaries.npy",
    }


def validate_residue_artifact(
    output: Path,
    family_id: str,
    expected_names: list[str],
    projected_dimension: int,
) -> bool:
    paths = _artifact_paths(output, family_id)
    if not all(path.exists() for path in paths.values()):
        return False
    try:
        names = pd.read_csv(paths["names"])["sequence"].astype(str).tolist()
        offsets = np.load(paths["offsets"], mmap_mode="r")
        residues = np.load(paths["projected_residues"], mmap_mode="r")
        summaries = np.load(paths["summaries"], mmap_mode="r")
    except (KeyError, OSError, ValueError):
        return False
    if names != list(map(str, expected_names)):
        return False
    if offsets.shape != (len(names) + 1,):
        return False
    if (
        int(offsets[0]) != 0
        or np.any(np.diff(offsets) <= 0)
        or int(offsets[-1]) != len(residues)
    ):
        return False
    return (
        residues.shape == (int(offsets[-1]), projected_dimension)
        and residues.dtype == np.float16
        and summaries.shape == (len(names), 5 * projected_dimension)
    )


def _projection_sha256(projection: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(projection).view(np.uint8)
    ).hexdigest()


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
    parser.add_argument("--projection-dimension", type=int, default=128)
    parser.add_argument("--projection-seed", type=int, default=20260729)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=("train", "validation"),
        choices=("train", "validation"),
    )
    parser.add_argument("--limit-families", type=int)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    spec = MODEL_SPECS["sa_amplify_120m"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "families").mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(args.rows)
    rows = rows[rows["split"].isin(args.splits)].reset_index(drop=True)
    if rows["split"].eq("test").any():
        raise AssertionError("The residue development cache must exclude test")
    family_order = rows["FAM"].drop_duplicates()
    if args.limit_families is not None:
        family_order = family_order.iloc[: args.limit_families]
        rows = rows[rows["FAM"].isin(family_order)].reset_index(drop=True)
    if rows.duplicated(["FAM", "sequence"]).any():
        raise AssertionError("Sequences must be unique within family")

    projection = fixed_gaussian_projection(
        spec.embedding_dimension,
        args.projection_dimension,
        args.projection_seed,
    )
    projection_path = args.output / "residue_projection.npy"
    if projection_path.exists():
        saved_projection = np.load(projection_path)
        if not np.array_equal(saved_projection, projection):
            raise AssertionError("Existing residue projection differs")
    else:
        np.save(projection_path, projection)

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
        valid = args.reuse and validate_residue_artifact(
            args.output,
            family_id,
            names,
            args.projection_dimension,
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
                    "projection_dimension": args.projection_dimension,
                    "reused_artifact": True,
                }
            )
            continue
        artifacts, embedding_timing = embed_family_projected_residues(
            model,
            tokenizer,
            sequences,
            projection,
            device,
            token_budget=args.token_budget,
            max_batch_size=args.max_batch_size,
            expected_dimension=spec.embedding_dimension,
        )
        paths = _artifact_paths(args.output, family_id)
        started = time.perf_counter()
        np.save(
            paths["projected_residues"],
            artifacts["projected_residues"],
        )
        np.save(paths["offsets"], artifacts["offsets"])
        np.save(paths["summaries"], artifacts["summaries"])
        pd.DataFrame({"sequence": names}).to_csv(
            paths["names"],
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
                "SaAMPLIFY residue cache: "
                f"{position}/{len(family_order)} families; "
                f"measured compute {sum(measured):.1f}s"
            )

    runtime = pd.DataFrame(timing_rows)
    runtime.to_csv(
        args.output / "residue_embedding_runtime_by_family.csv",
        index=False,
    )
    reused = bool(runtime["reused_artifact"].any())
    summary = {
        "method_name": "sa_amplify_120m_projected_residue_cache",
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "representation": (
            "final normalized layer; amino-acid tokens only; fixed "
            "data-independent Gaussian projection"
        ),
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "included_splits": list(args.splits),
        "test_was_used": False,
        "input_dimension": spec.embedding_dimension,
        "projection_dimension": args.projection_dimension,
        "projection_seed": args.projection_seed,
        "projection_sha256": _projection_sha256(projection),
        "static_summary": (
            "mean, standard deviation, and N/middle/C third means"
        ),
        "projected_residue_dtype": "float16",
        "device": str(device),
        "model_dtype": str(next(model.parameters()).dtype),
        "token_budget": args.token_budget,
        "max_batch_size": args.max_batch_size,
        "used_non_cuda_xformers_compat": used_xformers_compat,
        "patched_non_cuda_attention_reshape": patched_attention,
        "library_import_seconds": LIBRARY_IMPORT_SECONDS,
        "model_and_tokenizer_load_seconds": model_load_seconds,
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
    (args.output / "residue_embedding_runtime_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
