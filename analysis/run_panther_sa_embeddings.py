from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.amplify_models import (
    MODEL_SPECS,
    configure_for_embedding,
    embed_family_pooled_and_projected_summaries,
    fixed_gaussian_projection,
    install_non_cuda_xformers_compat,
    synchronize,
    torch_dtype,
)
from analysis.panther_external_dataset import load_panther_family


ALLOWED_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYBXZOU")


def sanitize_amplify_sequence(sequence: str) -> tuple[str, int]:
    result = []
    replacements = 0
    for residue in sequence.upper():
        if residue in ALLOWED_AMINO_ACIDS:
            result.append(residue)
        else:
            result.append("X")
            replacements += 1
    if not result:
        raise ValueError("A protein sequence cannot be empty")
    return "".join(result), replacements


def _artifact_complete(
    embedding_dir: Path,
    residue_dir: Path,
    family_id: str,
    names: list[str],
    embedding_dim: int,
    projection_dim: int,
) -> bool:
    paths = {
        "embedding_names": embedding_dir / f"{family_id}_names.csv",
        "embedding": embedding_dir / f"{family_id}_embeddings.npy",
        "residue_names": residue_dir / f"{family_id}_names.csv",
        "summaries": residue_dir / f"{family_id}_summaries.npy",
        "offsets": residue_dir / f"{family_id}_offsets.npy",
    }
    if not all(path.exists() for path in paths.values()):
        return False
    try:
        embedding_names = pd.read_csv(paths["embedding_names"])["sequence"].astype(str).tolist()
        residue_names = pd.read_csv(paths["residue_names"])["sequence"].astype(str).tolist()
        embeddings = np.load(paths["embedding"], mmap_mode="r")
        summaries = np.load(paths["summaries"], mmap_mode="r")
        offsets = np.load(paths["offsets"], mmap_mode="r")
    except (KeyError, OSError, ValueError):
        return False
    return (
        embedding_names == names
        and residue_names == names
        and embeddings.shape == (len(names), embedding_dim)
        and summaries.shape == (len(names), 5 * projection_dim)
        and offsets.shape == (len(names) + 1,)
        and int(offsets[0]) == 0
        and np.all(np.diff(offsets) > 0)
    )


def run_panther_sa_embeddings(
    dataset_dir: str | Path,
    output_dir: str | Path,
    cache_dir: str | Path = ".hf-cache-amplify",
    device_name: str = "mps",
    dtype_name: str = "bfloat16",
    token_budget: int = 8192,
    max_batch_size: int = 128,
    projection_dimension: int = 128,
    projection_seed: int = 20260729,
    max_residues_per_chunk: int = 1022,
    reuse: bool = False,
    limit_families: int | None = None,
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    embedding_dir = output_dir / "embeddings"
    residue_dir = output_dir / "residue_summaries" / "families"
    embedding_dir.mkdir(parents=True, exist_ok=True)
    residue_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv").sort_values(
        "sampling_rank"
    )
    if limit_families is not None:
        manifest = manifest.iloc[:limit_families]

    spec = MODEL_SPECS["sa_amplify_120m"]
    projection = fixed_gaussian_projection(
        spec.embedding_dimension,
        projection_dimension,
        projection_seed,
    )
    projection_path = output_dir / "residue_projection.npy"
    if projection_path.exists():
        if not np.array_equal(np.load(projection_path), projection):
            raise AssertionError("Existing residue projection differs")
    else:
        np.save(projection_path, projection)

    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    dtype = torch_dtype(dtype_name)
    used_xformers_compat = install_non_cuda_xformers_compat(device)
    from transformers import AutoModel, AutoTokenizer

    synchronize(device)
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id,
        trust_remote_code=True,
        cache_dir=cache_dir,
        revision=spec.revision,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        spec.model_id,
        trust_remote_code=True,
        cache_dir=cache_dir,
        revision=spec.revision,
        local_files_only=True,
    )
    model = model.to(dtype=dtype, device=device).eval()
    patched_attention = configure_for_embedding(model, device)
    synchronize(device)
    model_load_seconds = time.perf_counter() - load_started

    runtime_rows = []
    for position, family_id in enumerate(manifest["FAM"], start=1):
        family = load_panther_family(dataset_dir / "families", family_id)
        names = list(family["RAW"])
        sanitized = [sanitize_amplify_sequence(family["RAW"][name]) for name in names]
        sequences = [item[0] for item in sanitized]
        replacements = sum(item[1] for item in sanitized)
        if reuse and _artifact_complete(
            embedding_dir,
            residue_dir,
            family_id,
            names,
            spec.embedding_dimension,
            projection_dimension,
        ):
            runtime_rows.append(
                {
                    "FAM": family_id,
                    "ANO": len(names),
                    "raw_residues": sum(map(len, sequences)),
                    "sanitized_residues": replacements,
                    "embedding_seconds": np.nan,
                    "n_batches": np.nan,
                    "model_chunks": np.nan,
                    "reused_artifact": True,
                }
            )
            continue
        artifacts, timing = embed_family_pooled_and_projected_summaries(
            model,
            tokenizer,
            sequences,
            projection,
            device,
            token_budget=token_budget,
            max_batch_size=max_batch_size,
            expected_dimension=spec.embedding_dimension,
            max_residues_per_chunk=max_residues_per_chunk,
        )
        save_started = time.perf_counter()
        np.save(
            embedding_dir / f"{family_id}_embeddings.npy",
            artifacts["embeddings"],
        )
        np.save(
            residue_dir / f"{family_id}_summaries.npy",
            artifacts["summaries"],
        )
        np.save(
            residue_dir / f"{family_id}_offsets.npy",
            artifacts["offsets"],
        )
        names_frame = pd.DataFrame({"sequence": names})
        names_frame.to_csv(embedding_dir / f"{family_id}_names.csv", index=False)
        names_frame.to_csv(residue_dir / f"{family_id}_names.csv", index=False)
        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": len(names),
                "raw_residues": sum(map(len, sequences)),
                "sanitized_residues": replacements,
                **timing,
                "save_seconds": time.perf_counter() - save_started,
                "reused_artifact": False,
            }
        )
        if position % 10 == 0 or position == len(manifest):
            measured = [
                row["embedding_seconds"]
                for row in runtime_rows
                if np.isfinite(row["embedding_seconds"])
            ]
            print(
                f"PANTHER SaAMPLIFY: {position}/{len(manifest)} families; "
                f"measured compute {sum(measured):.1f}s",
                flush=True,
            )

    runtime = pd.DataFrame(runtime_rows)
    runtime.to_csv(output_dir / "embedding_runtime_by_family.csv", index=False)
    summary = {
        "method_name": "panther_sa_amplify_120m_pooled_and_residue_summaries",
        "model_id": spec.model_id,
        "model_revision": spec.revision,
        "n_families": int(runtime["FAM"].nunique()),
        "n_sequences": int(runtime["ANO"].sum()),
        "n_residues": int(runtime["raw_residues"].sum()),
        "sanitized_residues": int(runtime["sanitized_residues"].sum()),
        "embedding_dimension": spec.embedding_dimension,
        "projection_dimension": projection_dimension,
        "projection_seed": projection_seed,
        "max_residues_per_chunk": max_residues_per_chunk,
        "long_sequence_policy": "non-overlapping full-coverage chunks; length-weighted pooled mean and full-sequence projected summaries",
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "model_load_seconds": model_load_seconds,
        "embedding_compute_seconds": float(runtime["embedding_seconds"].sum(skipna=True)),
        "reused_any_artifacts": bool(runtime["reused_artifact"].any()),
        "used_non_cuda_xformers_compat": used_xformers_compat,
        "patched_non_cuda_attention_reshape": patched_attention,
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
        "software_installation_and_model_download_time_included": False,
    }
    (output_dir / "embedding_runtime_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    return runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed PANTHER with SaAMPLIFY-120M")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf-cache-amplify"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=128)
    parser.add_argument("--projection-dimension", type=int, default=128)
    parser.add_argument("--projection-seed", type=int, default=20260729)
    parser.add_argument("--max-residues-per-chunk", type=int, default=1022)
    parser.add_argument("--limit-families", type=int)
    parser.add_argument("--reuse", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_panther_sa_embeddings(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        device_name=args.device,
        dtype_name=args.dtype,
        token_budget=args.token_budget,
        max_batch_size=args.max_batch_size,
        projection_dimension=args.projection_dimension,
        projection_seed=args.projection_seed,
        max_residues_per_chunk=args.max_residues_per_chunk,
        reuse=args.reuse,
        limit_families=args.limit_families,
    )


if __name__ == "__main__":
    main()
