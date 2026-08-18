from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import load_deepsets_checkpoint
from analysis.embedding_feature_study import (
    GEOMETRY_FEATURE_NAMES,
    build_feature_variant,
    family_geometry_features,
)
from analysis.phylo_local import cosine_distance_features


def predict_embedding_family(
    checkpoint_path: str | Path,
    probe_path: str | Path,
    embedding_path: str | Path,
    names_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, float | str]]:
    """Predict normalized GSC94-like weights from one family's full embeddings."""
    model, mean, scale, checkpoint = load_deepsets_checkpoint(checkpoint_path)
    variant = checkpoint.get("feature_variant")
    if not variant:
        raise ValueError("Checkpoint does not record its feature variant")

    embeddings = np.load(embedding_path).astype(np.float32)
    if embeddings.ndim != 2:
        raise ValueError(f"Expected embedding matrix [N, D], got {embeddings.shape}")
    names = pd.read_csv(names_path)
    if "sequence" not in names:
        raise ValueError("Names CSV must contain a 'sequence' column")
    if len(names) != len(embeddings):
        raise ValueError("Embedding and sequence counts differ")
    if len(embeddings) < 2:
        raise ValueError("At least two family sequences are required")

    probe = np.load(probe_path)
    top_indices = probe["top_indices"].astype(np.int64)
    raw_coefficient = probe["raw_coefficient"].astype(np.float32)
    if embeddings.shape[1] != len(raw_coefficient):
        raise ValueError(
            "Embedding dimension differs from the evolutionary-distance probe"
        )

    started = time.perf_counter()
    centered = embeddings - embeddings.mean(axis=0, dtype=np.float64)
    density = (
        cosine_distance_features(embeddings)
        if "density" in variant
        else np.zeros((len(embeddings), 16), dtype=np.float32)
    )
    geometry = (
        family_geometry_features(
            embeddings,
            top_indices,
            raw_coefficient,
        )
        if "geometry" in variant
        else np.zeros(
            (len(embeddings), len(GEOMETRY_FEATURE_NAMES)),
            dtype=np.float32,
        )
    )
    features = build_feature_variant(
        variant,
        embeddings,
        centered.astype(np.float32),
        density,
        geometry,
        top_indices,
    )
    if features.shape[1] != len(mean):
        raise ValueError(
            f"Checkpoint expects {len(mean)} features, built {features.shape[1]}"
        )
    standardized = ((features - mean) / scale).astype(np.float32)
    feature_seconds = time.perf_counter() - started

    tensor = torch.from_numpy(standardized)
    model.eval()
    with torch.inference_mode():
        for _ in range(10):
            model(tensor)
        started = time.perf_counter()
        output = model(tensor)
        model_seconds = time.perf_counter() - started
    result = names[["sequence"]].copy()
    result["prediction_weight"] = output["weight"].numpy()
    result["zero_probability"] = torch.sigmoid(
        output["zero_logit"]
    ).numpy()
    result["family_temperature"] = float(output["temperature"])
    result["predicted_neff"] = float(output["neff"])
    timings: dict[str, float | str] = {
        "feature_variant": variant,
        "feature_seconds": feature_seconds,
        "model_seconds": model_seconds,
        "total_downstream_seconds": feature_seconds + model_seconds,
    }
    return result, timings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result, timings = predict_embedding_family(
        args.checkpoint,
        args.probe,
        args.embeddings,
        args.names,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"feature variant: {timings['feature_variant']}")
    print(f"sequences: {len(result)}")
    print(f"weight sum: {result['prediction_weight'].sum():.6f}")
    print(
        "downstream latency: "
        f"{1000 * float(timings['total_downstream_seconds']):.3f} ms"
    )
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
