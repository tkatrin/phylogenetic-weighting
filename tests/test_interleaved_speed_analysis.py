from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from analysis.analyze_interleaved_speed import (
    family_runtime_medians,
    hierarchical_paired_total_ci,
    order_effect_summary,
)


class InterleavedSpeedAnalysisTests(unittest.TestCase):
    def _runtime(self) -> pd.DataFrame:
        rows = []
        for family_id, base in (("a", 1.0), ("b", 3.0)):
            for repeat in range(3):
                rows.append(
                    {
                        "FAM": family_id,
                        "repeat": repeat,
                        "ANO": 10,
                        "raw_residues": 100,
                        "raw_length_median": 10.0,
                        "raw_length_max": 10,
                        "mafft_auto_strategy": "test",
                        "pipeline_order": (
                            "sa_amplify->mafft"
                            if repeat % 2 == 0
                            else "mafft->sa_amplify"
                        ),
                        "sa_end_to_end_seconds": base + repeat,
                        "henikoff_end_to_end_seconds": base + repeat + 2.0,
                        "clustering_end_to_end_seconds": base + repeat + 3.0,
                    }
                )
        return pd.DataFrame(rows)

    def test_family_estimator_uses_repeat_medians(self):
        medians = family_runtime_medians(self._runtime()).set_index("FAM")
        self.assertEqual(medians.loc["a", "sa_end_to_end_seconds"], 2.0)
        self.assertEqual(medians.loc["b", "henikoff_end_to_end_seconds"], 6.0)

    def test_hierarchical_ci_is_exact_for_constant_paired_difference(self):
        estimate, low, high = hierarchical_paired_total_ci(
            self._runtime(),
            "sa_end_to_end_seconds",
            "henikoff_end_to_end_seconds",
            n_resamples=200,
            batch_size=50,
        )
        np.testing.assert_allclose([estimate, low, high], [-4.0, -4.0, -4.0])

    def test_order_effect_contains_both_methods_and_orders(self):
        summary = order_effect_summary(self._runtime())
        self.assertEqual(summary["method_name"].nunique(), 3)
        self.assertEqual(set(summary["ran_first"]), {False, True})


if __name__ == "__main__":
    unittest.main()
