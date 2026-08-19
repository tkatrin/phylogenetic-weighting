from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.benchmark_panther_alignment_scaling import (
    alignment_sha256,
    classical_prediction_artifact_complete,
    save_classical_predictions,
)
from analysis.evaluate_mafft_end_to_end_quality import (
    MAFFT_CLUSTERING,
    MAFFT_HENIKOFF,
    MODEL,
    confirmation_criterion,
    paired_runtime_comparisons,
)


class MafftEndToEndQualityTests(unittest.TestCase):
    def test_alignment_hash_is_deterministic_and_order_sensitive(self):
        alignment = {"a": "AC-", "b": "A.C"}
        first = alignment_sha256(alignment, ["a", "b"])
        self.assertEqual(first, alignment_sha256(alignment, ["a", "b"]))
        self.assertNotEqual(first, alignment_sha256(alignment, ["b", "a"]))

    def test_saved_predictions_are_validated_with_alignment_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "family.csv.gz"
            save_classical_predictions(
                path,
                ["a", "b", "c"],
                np.array([0.5, 1.0, 1.5]),
                np.array([1.2, 0.8, 1.0]),
                "abc123",
            )
            self.assertTrue(
                classical_prediction_artifact_complete(path, 3, "abc123")
            )
            self.assertFalse(
                classical_prediction_artifact_complete(path, 3, "different")
            )

    def test_joint_confirmation_requires_speed_quality_and_z2(self):
        values = {
            MODEL: {
                "representation_weighted_rmse": 0.8,
                "quantile_balanced_mae": 0.4,
                "log_neff_error": 0.1,
                "phylogenetic_z2": 0.021,
            },
            MAFFT_HENIKOFF: {
                "representation_weighted_rmse": 1.0,
                "quantile_balanced_mae": 0.5,
                "log_neff_error": 0.2,
                "phylogenetic_z2": 0.020,
            },
            MAFFT_CLUSTERING: {
                "representation_weighted_rmse": 1.1,
                "quantile_balanced_mae": 0.6,
                "log_neff_error": 0.3,
                "phylogenetic_z2": 0.023,
            },
        }
        metrics = pd.DataFrame(
            [
                {"method_name": method, "metric": metric, "mean": value}
                for method, method_values in values.items()
                for metric, value in method_values.items()
            ]
        )
        runtime = pd.DataFrame(
            {
                "method_name": [MODEL, MAFFT_HENIKOFF, MAFFT_CLUSTERING],
                "total_seconds": [10.0, 15.0, 16.0],
            }
        )
        result = confirmation_criterion(metrics, runtime)
        self.assertTrue(result["quality_success"])
        self.assertTrue(result["speed_success"])
        self.assertTrue(result["joint_success"])

    def test_runtime_comparison_includes_both_classical_pipelines(self):
        runtime = pd.DataFrame(
            {
                "FAM": ["a", "b", "c"],
                "sa_end_to_end_seconds": [5.0, 5.0, 5.0],
                "henikoff_end_to_end_seconds": [3.0, 3.0, 3.0],
                "clustering_end_to_end_seconds": [7.0, 7.0, 7.0],
            }
        )
        result = paired_runtime_comparisons(runtime, n_resamples=100)
        self.assertEqual(
            result["second"].tolist(), [MAFFT_HENIKOFF, MAFFT_CLUSTERING]
        )
        self.assertEqual(
            result["first_minus_second_total_seconds"].tolist(), [6.0, -6.0]
        )
        self.assertEqual(result["first_faster_family_rate"].tolist(), [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
