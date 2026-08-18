from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from analysis.panther_robust_balancing_experiment import robust_selection_score
from analysis.refit_panther_multiscale_final import validate_development_selection


class PantherRobustBalancingTests(unittest.TestCase):
    def test_selection_prioritizes_tail_quality_below_z2_gate(self):
        better = {
            "representation_weighted_rmse": 0.8,
            "quantile_balanced_mae": 0.4,
            "log_neff_error": 0.1,
            "phylogenetic_z2": 0.030,
        }
        worse = {**better, "representation_weighted_rmse": 0.9}
        self.assertLess(
            robust_selection_score(better, 0.031),
            robust_selection_score(worse, 0.031),
        )

    def test_selection_strongly_penalizes_z2_gate_violation(self):
        valid = {
            "representation_weighted_rmse": 1.0,
            "quantile_balanced_mae": 0.5,
            "log_neff_error": 0.2,
            "phylogenetic_z2": 0.030,
        }
        invalid = {
            "representation_weighted_rmse": 0.9,
            "quantile_balanced_mae": 0.4,
            "log_neff_error": 0.1,
            "phylogenetic_z2": 0.035,
        }
        self.assertLess(
            robust_selection_score(valid, 0.031),
            robust_selection_score(invalid, 0.031),
        )

    def test_seed_average_can_be_restored_to_family_row_order(self):
        predictions = pd.DataFrame(
            {
                "sequence": ["b", "a", "b", "a"],
                "prediction_weight": [2.0, 1.0, 4.0, 2.0],
                "seed": [1, 1, 2, 2],
            }
        )
        averaged = predictions.groupby("sequence", sort=False)[
            "prediction_weight"
        ].mean()
        np.testing.assert_allclose(averaged.loc[["a", "b"]], [1.5, 3.0])

    def test_final_refit_requires_frozen_multiscale_selection(self):
        valid = {
            "selected_variant": "multiscale_arch__balanced_loss",
            "selected_epochs": 5,
            "confirmation_required": (
                "new PANTHER families with sampling_rank > 1258"
            ),
        }
        validate_development_selection(valid)
        with self.assertRaises(AssertionError):
            validate_development_selection(
                {**valid, "selected_variant": "current_arch__robust_loss"}
            )


if __name__ == "__main__":
    unittest.main()
