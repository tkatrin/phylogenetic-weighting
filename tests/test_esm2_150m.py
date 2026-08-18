import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.esm2_150m import (
    residue_mean_pool,
    torch_dtype,
    validate_embedding_artifact,
)
from analysis.summarize_esm2_150m import (
    CLUSTERING_METHOD,
    ESM2_METHOD,
    summarize,
)


class Esm2EmbeddingTest(unittest.TestCase):
    def test_residue_pool_excludes_specials_and_padding(self):
        hidden = torch.tensor(
            [
                [[100.0], [2.0], [4.0], [200.0], [300.0]],
                [[100.0], [3.0], [9.0], [200.0], [300.0]],
            ]
        )
        attention = torch.tensor(
            [
                [1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
            ]
        )
        special = torch.tensor(
            [
                [1, 0, 0, 1, 1],
                [1, 0, 0, 1, 1],
            ]
        )
        pooled = residue_mean_pool(hidden, attention, special)
        np.testing.assert_allclose(pooled.numpy().ravel(), [3.0, 6.0])

    def test_residue_pool_rejects_empty_sequence(self):
        with self.assertRaisesRegex(ValueError, "at least one residue"):
            residue_mean_pool(
                torch.zeros((1, 2, 3)),
                torch.ones((1, 2), dtype=torch.long),
                torch.ones((1, 2), dtype=torch.long),
            )

    def test_validate_embedding_artifact_checks_order_shape_and_dtype(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names_path = root / "names.csv"
            embedding_path = root / "embedding.npy"
            pd.DataFrame({"sequence": ["a", "b"]}).to_csv(
                names_path,
                index=False,
            )
            np.save(
                embedding_path,
                np.zeros((2, 640), dtype=np.float32),
            )
            self.assertTrue(
                validate_embedding_artifact(
                    names_path,
                    embedding_path,
                    ["a", "b"],
                )
            )
            self.assertFalse(
                validate_embedding_artifact(
                    names_path,
                    embedding_path,
                    ["b", "a"],
                )
            )

    def test_dtype_mapping_is_explicit(self):
        self.assertEqual(torch_dtype("bfloat16"), torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "Unknown dtype"):
            torch_dtype("automatic")

    def test_summary_uses_paired_families_and_identical_folds(self):
        metric_values = {
            "kendall": 0.1,
            "mae": 0.2,
            "rmse": 0.3,
            "ndcg_k": 0.4,
            "topk": 0.5,
            "neff_err": 0.6,
            "js": 0.7,
        }

        def evaluation(method, spearman_values):
            return pd.DataFrame(
                [
                    {
                        "FAM": family,
                        "method_name": method,
                        "spearman": spearman,
                        **metric_values,
                    }
                    for family, spearman in zip(
                        ["F1", "F2"],
                        spearman_values,
                        strict=True,
                    )
                ]
            )

        folds = pd.DataFrame(
            {
                "outer_fold": [0, 1],
                "FAM": ["F1", "F2"],
                "role": ["outer_test", "outer_test"],
            }
        )
        classical_runtime = pd.DataFrame(
            [
                {
                    "method_name": CLUSTERING_METHOD,
                    "n_families": 2,
                    "n_sequences": 20,
                    "n_residues": 200,
                    "warm_total_seconds": 10.0,
                    "cold_total_seconds": 10.0,
                    "process_cold_total_seconds": 10.0,
                    "median_family_seconds": 5.0,
                    "p95_family_seconds": 6.0,
                    "max_family_seconds": 6.0,
                }
            ]
        )
        common_runtime = {
            "model_id": "test-model",
            "embedding_dimension": 640,
            "n_families": 2,
            "n_sequences": 20,
            "n_residues": 200,
            "warm_total_seconds": 20.0,
            "cold_total_seconds": 21.0,
            "process_cold_total_seconds": 22.0,
            "median_family_seconds": 10.0,
            "p95_family_seconds": 12.0,
            "max_family_seconds": 12.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            result = summarize(
                esm2_evaluation=evaluation(
                    "nested_full_geometry",
                    [0.8, 0.7],
                ),
                esm2_folds=folds,
                reference_folds=folds.copy(),
                classical_evaluation=evaluation(
                    CLUSTERING_METHOD,
                    [0.5, 0.4],
                ),
                esmc_evaluation=evaluation(
                    "nested_full_geometry",
                    [0.9, 0.8],
                ),
                classical_runtime=classical_runtime,
                esm2_runtime=common_runtime,
                esmc_runtime=common_runtime,
                output_dir=directory,
            )
        comparison = result["comparisons"]
        primary = comparison[
            comparison["first"].eq(ESM2_METHOD)
            & comparison["second"].eq(CLUSTERING_METHOD)
            & comparison["metric"].eq("spearman")
        ].iloc[0]
        self.assertAlmostEqual(primary["mean_delta"], 0.3)
        runtime = result["runtime"].set_index("method_name")
        self.assertAlmostEqual(
            runtime.loc[ESM2_METHOD, "relative_to_clustering"],
            2.0,
        )


if __name__ == "__main__":
    unittest.main()
