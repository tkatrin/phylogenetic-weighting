from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from analysis.weight_first_models import (
    WEIGHT_FIRST_PROFILES,
    absolute_error_diagnostics,
    fit_power_calibrator,
    power_calibrate_family,
    power_calibrate_predictions,
)


class WeightFirstModelTests(unittest.TestCase):
    def _predictions(self) -> pd.DataFrame:
        records = []
        for family_id, target, prediction in (
            ("a", [0.0, 0.5, 2.5], [0.2, 0.8, 2.0]),
            ("b", [0.4, 0.8, 1.2, 1.6], [0.7, 0.9, 1.1, 1.3]),
        ):
            for index, (truth, value) in enumerate(
                zip(target, prediction, strict=True)
            ):
                records.append(
                    {
                        "FAM": family_id,
                        "ANO": len(target),
                        "sequence": f"{family_id}_{index}",
                        "phylo_weight": truth,
                        "prediction_weight": value,
                        "zero_probability": 0.8 if truth == 0 else 0.1,
                    }
                )
        return pd.DataFrame(records)

    def test_power_calibration_is_normalized_and_order_preserving(self):
        weights = np.asarray([0.1, 0.4, 1.0, 2.5])
        calibrated = power_calibrate_family(weights, alpha=1.7)
        self.assertAlmostEqual(float(calibrated.sum()), 4.0)
        np.testing.assert_array_equal(
            np.argsort(weights),
            np.argsort(calibrated),
        )

    def test_alpha_one_preserves_already_normalized_weights(self):
        predictions = self._predictions()
        calibrated = power_calibrate_predictions(
            predictions,
            alpha=1.0,
            method_name="calibrated",
        )
        np.testing.assert_allclose(
            calibrated["prediction_weight"],
            predictions["prediction_weight"],
        )
        self.assertTrue(calibrated["method_name"].eq("calibrated").all())

    def test_fit_power_calibrator_never_worse_than_identity_on_fit_data(self):
        predictions = self._predictions()
        fit = fit_power_calibrator(predictions)
        self.assertGreater(fit["alpha"], 0)
        self.assertLessEqual(
            fit["validation_macro_mae"],
            fit["uncalibrated_validation_macro_mae"] + 1e-12,
        )

    def test_absolute_diagnostics_cover_tails_and_zeros(self):
        diagnostics = absolute_error_diagnostics(
            self._predictions(),
            "candidate",
        )
        self.assertEqual(len(diagnostics), 2)
        self.assertTrue(
            np.isfinite(
                diagnostics[
                    ["mae_low10", "mae_mid80", "mae_high10"]
                ]
            ).to_numpy().all()
        )
        self.assertTrue(
            diagnostics.loc[
                diagnostics["FAM"].eq("a"),
                "mae_zero",
            ].notna().all()
        )

    def test_weight_first_profiles_select_by_mae(self):
        self.assertEqual(len(WEIGHT_FIRST_PROFILES), 3)
        for profile in WEIGHT_FIRST_PROFILES:
            config = profile.training_config(
                seed=42,
                max_epochs=5,
                patience=2,
            )
            self.assertEqual(config.selection_metric, "mae")
            self.assertEqual(config.weight_weight, 1.0)


if __name__ == "__main__":
    unittest.main()
