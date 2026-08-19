from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import load_deepsets_checkpoint


def predict_family(
    checkpoint_path: str | Path,
    feature_path: str | Path,
    names_path: str | Path,
) -> tuple[pd.DataFrame, float]:
    model, mean, scale, _ = load_deepsets_checkpoint(checkpoint_path)
    features = np.load(feature_path).astype(np.float32)
    if features.ndim != 2 or features.shape[1] != len(mean):
        raise ValueError(
            f"Expected feature matrix [N, {len(mean)}], got {features.shape}"
        )
    names = pd.read_csv(names_path)
    if "sequence" not in names:
        raise ValueError("Names CSV must contain a 'sequence' column")
    if len(names) != len(features):
        raise ValueError("Feature and sequence counts differ")

    standardized = ((features - mean) / scale).astype(np.float32)
    tensor = torch.from_numpy(standardized)
    model.eval()
    with torch.inference_mode():
        for _ in range(10):
            model(tensor)
        started = time.perf_counter()
        output = model(tensor)
        elapsed = time.perf_counter() - started
    result = names[["sequence"]].copy()
    result["prediction_weight"] = output["weight"].numpy()
    result["zero_probability"] = torch.sigmoid(
        output["zero_logit"]
    ).numpy()
    result["family_temperature"] = float(output["temperature"])
    result["predicted_neff"] = float(output["neff"])
    return result, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--names", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result, elapsed = predict_family(
        args.checkpoint,
        args.features,
        args.names,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"sequences: {len(result)}")
    print(f"weight sum: {result['prediction_weight'].sum():.6f}")
    print(f"model latency: {1000 * elapsed:.3f} ms")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
