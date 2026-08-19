from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist, squareform

from analysis.embedding_feature_study import (
    GEOMETRY_BASE_NAMES,
    distance_geometry_features,
)
from analysis.end_to_end_benchmark import read_fasta
from analysis.phylo_local import DENSITY_FEATURE_NAMES, cosine_distance_features
from analysis.run_esmc_end_to_end import token_budget_batches


MODEL_ID = "facebookresearch/esm:esm2_t30_150M_UR50D"
MODEL_NAME = "esm2_t30_150M_UR50D"
EMBEDDING_DIMENSION = 640
REPRESENTATION_LAYER = 30


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def torch_dtype(name: str) -> torch.dtype:
    choices = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return choices[name]
    except KeyError as error:
        raise ValueError(
            f"Unknown dtype {name!r}; expected one of {sorted(choices)}"
        ) from error


def residue_mean_pool(
    hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    special_tokens_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean-pool residues while excluding padding, BOS, EOS and other specials."""
    if hidden_state.ndim != 3:
        raise ValueError("hidden_state must have shape [batch, tokens, channels]")
    expected = hidden_state.shape[:2]
    if attention_mask.shape != expected or special_tokens_mask.shape != expected:
        raise ValueError("Token masks must match the first two hidden dimensions")
    residue_mask = attention_mask.bool() & ~special_tokens_mask.bool()
    residue_count = residue_mask.sum(dim=1)
    if (residue_count == 0).any():
        raise ValueError("Every sequence must contain at least one residue token")
    weighted = hidden_state * residue_mask.unsqueeze(-1)
    return weighted.sum(dim=1) / residue_count.unsqueeze(-1)


def embed_family(
    model,
    batch_converter,
    sequences: list[str],
    device: torch.device,
    token_budget: int,
    max_batch_size: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Compute last-layer, residue-only mean embeddings for one family."""
    if not sequences:
        raise ValueError("A family must contain at least one sequence")
    batches = token_budget_batches(
        sequences,
        token_budget=token_budget,
        max_batch_size=max_batch_size,
    )
    embedding_dimension = int(model.embed_dim)
    embeddings = np.empty(
        (len(sequences), embedding_dimension),
        dtype=np.float32,
    )
    padded_tokens = 0
    residue_tokens = 0
    synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for indices in batches:
            batch_sequences = [sequences[index] for index in indices]
            _, _, tokens = batch_converter(
                [
                    (str(index), sequence)
                    for index, sequence in zip(
                        indices,
                        batch_sequences,
                        strict=True,
                    )
                ]
            )
            tokens = tokens.to(device)
            padded_tokens += int(tokens.numel())
            residue_tokens += sum(map(len, batch_sequences))
            output = model(
                tokens,
                repr_layers=[REPRESENTATION_LAYER],
                return_contacts=False,
            )
            representation = output["representations"][REPRESENTATION_LAYER]
            pooled = torch.stack(
                [
                    representation[position, 1 : len(sequence) + 1].mean(0)
                    for position, sequence in enumerate(batch_sequences)
                ]
            )
            pooled_cpu = pooled.float().cpu().numpy()
            embeddings[indices] = pooled_cpu
            del output, representation, pooled, pooled_cpu, tokens
    synchronize(device)
    return embeddings, {
        "embedding_seconds": time.perf_counter() - started,
        "n_batches": len(batches),
        "padded_tokens": padded_tokens,
        "residue_tokens": residue_tokens,
    }


def validate_embedding_artifact(
    names_path: str | Path,
    embedding_path: str | Path,
    expected_names: list[str],
    expected_dimension: int = EMBEDDING_DIMENSION,
) -> bool:
    names_path = Path(names_path)
    embedding_path = Path(embedding_path)
    if not names_path.exists() or not embedding_path.exists():
        return False
    stored_names = pd.read_csv(names_path)["sequence"].astype(str).tolist()
    if stored_names != expected_names:
        return False
    embedding = np.load(embedding_path, mmap_mode="r")
    return (
        embedding.shape == (len(expected_names), expected_dimension)
        and embedding.dtype == np.float32
    )


def prepare_nested_inputs(
    rows: pd.DataFrame,
    embedding_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, pd.DataFrame | np.ndarray]:
    """Build ESM-2 density and fixed geometry without fitting any labels."""
    embedding_dir = Path(embedding_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if set(rows["split"]) != {"train"}:
        raise AssertionError("ESM-2 nested inputs must contain train families only")
    density = np.empty(
        (len(rows), len(DENSITY_FEATURE_NAMES)),
        dtype=np.float32,
    )
    fixed_geometry = np.empty(
        (len(rows), 2 * len(GEOMETRY_BASE_NAMES)),
        dtype=np.float32,
    )
    runtime_rows = []
    for family_id, group in rows.groupby("FAM", sort=False):
        names = pd.read_csv(
            embedding_dir / f"{family_id}_names.csv"
        )["sequence"].astype(str).tolist()
        embedding = np.load(
            embedding_dir / f"{family_id}_embeddings.npy"
        ).astype(np.float32)
        name_to_index = {name: index for index, name in enumerate(names)}
        expected_names = group["sequence"].astype(str).tolist()
        missing = set(expected_names) - set(name_to_index)
        if missing:
            raise KeyError(
                f"Missing ESM-2 embeddings for {family_id}: "
                f"{sorted(missing)[:3]}"
            )
        embedding = embedding[
            [name_to_index[name] for name in expected_names]
        ]
        index = group.index.to_numpy()
        started = time.perf_counter()
        density[index] = cosine_distance_features(embedding)
        cosine = squareform(
            pdist(embedding, metric="cosine")
        ).astype(np.float32)
        cosine = np.nan_to_num(cosine, nan=0.0, posinf=2.0, neginf=0.0)
        euclidean = squareform(
            pdist(embedding, metric="euclidean")
        ).astype(np.float32)
        fixed_geometry[index] = np.hstack(
            [
                distance_geometry_features(cosine),
                distance_geometry_features(euclidean),
            ]
        )
        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": len(group),
                "fixed_geometry_seconds": time.perf_counter() - started,
            }
        )
    runtime = pd.DataFrame(runtime_rows)
    np.savez_compressed(
        output_dir / "nested_inputs.npz",
        density=density,
        family_order=rows["FAM"].drop_duplicates().to_numpy(),
        n_rows=np.asarray([len(rows)], dtype=np.int64),
    )
    np.savez_compressed(
        output_dir / "embedding_fixed_geometry_features.npz",
        version=np.asarray([1], dtype=np.int64),
        n_rows=np.asarray([len(rows)], dtype=np.int64),
        top_indices=np.asarray([], dtype=np.int64),
        geometry=fixed_geometry,
        feature_names=np.asarray(
            [
                f"{metric}__{name}"
                for metric in ("cosine", "euclidean")
                for name in GEOMETRY_BASE_NAMES
            ]
        ),
    )
    runtime.to_csv(
        output_dir / "embedding_fixed_geometry_runtime_by_family.csv",
        index=False,
    )
    return {
        "density": density,
        "fixed_geometry": fixed_geometry,
        "runtime": runtime,
    }


def load_family_fasta_in_row_order(
    family_id: str,
    group: pd.DataFrame,
    raw_fasta_dir: str | Path,
) -> tuple[list[str], list[str], float]:
    started = time.perf_counter()
    names, sequences = read_fasta(Path(raw_fasta_dir) / f"{family_id}.fasta")
    read_seconds = time.perf_counter() - started
    expected_names = group["sequence"].astype(str).tolist()
    if names != expected_names:
        raise ValueError(f"Raw FASTA order mismatch for {family_id}")
    return names, sequences, read_seconds
