from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from analysis.benchmark_panther_alignment_scaling import mafft_auto_strategy
from analysis.summarize_panther_alignment_scaling import (
    cross_validated_selector,
    paired_mean_ci,
)


class PantherAlignmentScalingTests(unittest.TestCase):
    def test_mafft_auto_strategy_matches_installed_7526_thresholds(self):
        self.assertTrue(mafft_auto_strategy(99, 2999).startswith("L-INS-i"))
        self.assertTrue(mafft_auto_strategy(100, 999).startswith("L-INS-i"))
        self.assertTrue(mafft_auto_strategy(499, 9999).startswith("FFT-NS-i"))
        self.assertEqual(mafft_auto_strategy(500, 400), "FFT-NS-2")
        self.assertEqual(mafft_auto_strategy(20000, 400), "FFT-large-NS-2")
        self.assertEqual(mafft_auto_strategy(100000, 400), "FFT-large-NS-1")
        self.assertEqual(mafft_auto_strategy(200000, 400), "DPPartTree-1")
        self.assertEqual(mafft_auto_strategy(200000, 4000), "PartTree-1")

    def test_paired_mean_ci_is_exact_for_constant_delta(self):
        mean, low, high = paired_mean_ci(np.full(20, 3.5))
        self.assertEqual((mean, low, high), (3.5, 3.5, 3.5))

    def test_selector_produces_one_outer_prediction_per_family(self):
        n = 40
        runtime = pd.DataFrame(
            {
                "FAM": [f"f{i}" for i in range(n)],
                "ANO": np.arange(10, 10 + n),
                "raw_residues": np.arange(10_000, 10_000 + 100 * n, 100),
                "raw_length_median": np.linspace(200, 800, n),
                "raw_length_max": np.linspace(300, 2_000, n),
                "henikoff_end_to_end_seconds": np.linspace(1, 20, n),
                "clustering_end_to_end_seconds": np.linspace(1.2, 21, n),
                "sa_end_to_end_seconds": np.linspace(2, 10, n),
            }
        )
        manifest = pd.DataFrame(
            {
                "FAM": runtime["FAM"],
                "raw_length_min": np.linspace(100, 300, n),
                "raw_length_mean": np.linspace(220, 900, n),
            }
        )
        result = cross_validated_selector(runtime, manifest)
        self.assertEqual(len(result), n)
        self.assertEqual(set(result["outer_fold"]), set(range(5)))
        self.assertTrue(np.isfinite(result["selected_seconds"]).all())


if __name__ == "__main__":
    unittest.main()
