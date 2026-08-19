from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.deepsets_model import TrainingConfig
from analysis.embedding_feature_study import FeatureStudyConfig
from analysis.esm2_150m import prepare_nested_inputs
from analysis.nested_grouped_cv import NestedCVConfig, run_nested_grouped_cv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--pandit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--limit-families", type=int, default=80)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(args.rows)
    rows = rows[rows["split"].eq("train")].reset_index(drop=True)
    if args.limit_families is not None:
        family_order = (
            rows["FAM"].drop_duplicates().iloc[: args.limit_families]
        )
        rows = rows[rows["FAM"].isin(family_order)].reset_index(drop=True)
    input_dir = args.output / "inputs"
    input_path = input_dir / "nested_inputs.npz"
    geometry_path = input_dir / "embedding_fixed_geometry_features.npz"
    if args.reuse and input_path.exists() and geometry_path.exists():
        density = np.load(input_path)["density"].astype(np.float32)
    else:
        inputs = prepare_nested_inputs(
            rows,
            args.embedding_dir,
            input_dir,
        )
        density = inputs["density"]

    study = run_nested_grouped_cv(
        all_rows=rows,
        all_density=density,
        embedding_dir=args.embedding_dir,
        pandit_path=args.pandit,
        geometry_cache_path=geometry_path,
        output_dir=args.output / "nested_cv",
        cv_config=NestedCVConfig(
            seed=42,
            outer_folds=5,
            inner_validation_fraction=0.20,
            size_bins=5,
            pca_components=64,
            expected_families=rows["FAM"].nunique(),
        ),
        feature_config=FeatureStudyConfig(
            seed=42,
            probe_pairs_per_family=128,
            saliency_fraction=0.10,
            elastic_net_alpha=1e-4,
            elastic_net_l1_ratio=0.50,
        ),
        training_config=TrainingConfig(
            seed=42,
            max_epochs=180,
            patience=30,
            learning_rate=8e-4,
            weight_decay=2e-4,
            family_batch_size=8,
            pairs_per_family=768,
        ),
        device_name=args.device,
        reuse_artifacts=args.reuse,
    )
    print(study["overall_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
