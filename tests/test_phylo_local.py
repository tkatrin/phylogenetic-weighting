import math
import unittest

import numpy as np
import pandas as pd

from analysis.expanded_models import (
    expanded_model_registry,
    run_expanded_model_sweep,
)
from analysis.phylo_local import (
    aligned_identity_matrix,
    component_weights,
    evaluate_family,
    henikoff_weights,
    identity_neighbor_weights,
    normalize_prediction_by_family,
    run_model_sweep,
    similarity_adjusted_weights,
)


class ClassicalWeightingTest(unittest.TestCase):
    def setUp(self):
        self.alignment = np.frombuffer(
            b"AAAAAB",
            dtype=np.uint8,
        ).reshape(3, 2)

    def test_henikoff_toy_alignment(self):
        np.testing.assert_allclose(
            henikoff_weights(self.alignment),
            [0.875, 0.875, 1.25],
        )

    def test_identity_neighbor_and_component_weights(self):
        identity = aligned_identity_matrix(self.alignment)
        np.testing.assert_allclose(
            identity,
            [
                [1.0, 1.0, 0.5],
                [1.0, 1.0, 0.5],
                [0.5, 0.5, 1.0],
            ],
        )
        expected = [0.75, 0.75, 1.5]
        np.testing.assert_allclose(
            identity_neighbor_weights(identity, 0.8),
            expected,
        )
        np.testing.assert_allclose(
            similarity_adjusted_weights(identity, 0.8),
            expected,
        )
        np.testing.assert_allclose(
            component_weights(identity, 0.8),
            expected,
        )

    def test_constant_prediction_keeps_calibration_metrics(self):
        result = evaluate_family(
            np.asarray([0.5, 1.0, 1.5]),
            np.ones(3),
        )
        self.assertTrue(math.isnan(result["spearman"]))
        self.assertTrue(math.isnan(result["kendall"]))
        self.assertAlmostEqual(result["mae"], 1 / 3)
        self.assertTrue(np.isfinite(result["neff_err"]))
        self.assertTrue(np.isfinite(result["js"]))

    def test_family_normalization(self):
        frame = pd.DataFrame(
            {
                "FAM": ["A", "A", "B", "B", "B"],
            }
        )
        prediction = normalize_prediction_by_family(
            frame,
            np.asarray([1.0, 3.0, 2.0, 2.0, 4.0]),
        )
        np.testing.assert_allclose(prediction[:2].sum(), 2.0)
        np.testing.assert_allclose(prediction[2:].sum(), 3.0)
        self.assertTrue((prediction >= 0).all())

    def test_model_sweep_rejects_test_rows(self):
        rows = pd.DataFrame(
            {
                "FAM": (
                    [f"train_{index}" for index in range(180)]
                    + [f"validation_{index}" for index in range(60)]
                    + ["test_0"]
                ),
                "split": ["train"] * 180 + ["validation"] * 60 + ["test"],
                "sequence": ["sequence"] * 241,
                "ANO": [1] * 241,
                "phylo_weight": [1.0] * 241,
            }
        )
        features = {"density": np.zeros((241, 1), dtype=np.float32)}
        with self.assertRaisesRegex(AssertionError, "Test rows"):
            run_model_sweep(rows, features, {}, "unused-test-output")

    def test_expanded_registry_covers_distinct_nonlinear_hypotheses(self):
        hypotheses = {
            hypothesis
            for _, hypothesis, _ in expanded_model_registry().values()
        }
        self.assertEqual(len(expanded_model_registry()), 10)
        self.assertTrue(
            {
                "smooth_additive",
                "pairwise_interactions",
                "smooth_kernel",
                "boosted_trees",
                "bagged_trees",
            }.issubset(hypotheses)
        )

    def test_expanded_sweep_rejects_test_rows(self):
        rows = pd.DataFrame(
            {
                "FAM": (
                    [f"train_{index}" for index in range(180)]
                    + [f"validation_{index}" for index in range(60)]
                    + ["test_0"]
                ),
                "split": ["train"] * 180 + ["validation"] * 60 + ["test"],
                "sequence": ["sequence"] * 241,
                "ANO": [1] * 241,
                "phylo_weight": [1.0] * 241,
            }
        )
        features = {
            "density": np.zeros((241, 1), dtype=np.float32),
            "pca_density": np.zeros((241, 1), dtype=np.float32),
        }
        with self.assertRaisesRegex(AssertionError, "Test rows"):
            run_expanded_model_sweep(
                rows,
                features,
                pd.DataFrame(),
                pd.DataFrame(),
                "unused-expanded-output",
            )


if __name__ == "__main__":
    unittest.main()
