from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from analysis.summarize_alignment_rule_confirmation import (
    evaluate_frozen_rule,
    frozen_rule,
    paired_total_ci,
)


class AlignmentRuleConfirmationTests(unittest.TestCase):
    def test_frozen_rule_has_exact_boundaries(self):
        runtime = pd.DataFrame(
            {
                "ANO": [589, 590, 589, 100],
                "raw_length_max": [1746, 1746, 1745, 5000],
            }
        )
        self.assertEqual(frozen_rule(runtime).tolist(), [True, False, False, True])

    def test_evaluation_uses_only_frozen_choices(self):
        runtime = pd.DataFrame(
            {
                "FAM": ["selected", "mafft"],
                "ANO": [100, 600],
                "raw_length_max": [2000, 2000],
                "sa_end_to_end_seconds": [2.0, 20.0],
                "henikoff_end_to_end_seconds": [10.0, 3.0],
                "clustering_end_to_end_seconds": [11.0, 4.0],
            }
        )
        decisions, summary = evaluate_frozen_rule(
            runtime, expected_families=2, expected_sa_choices=1
        )
        self.assertEqual(
            decisions["frozen_hybrid_henikoff_seconds"].tolist(), [2.0, 3.0]
        )
        self.assertEqual(summary["frozen_hybrid_henikoff_total_seconds"], 5.0)
        self.assertTrue(summary["primary_success"])

    def test_primary_criterion_requires_beating_both_baselines(self):
        runtime = pd.DataFrame(
            {
                "FAM": ["selected", "missed"],
                "ANO": [100, 600],
                "raw_length_max": [2000, 2000],
                "sa_end_to_end_seconds": [1.0, 1.0],
                "henikoff_end_to_end_seconds": [10.0, 5.0],
                "clustering_end_to_end_seconds": [11.0, 6.0],
            }
        )
        _, summary = evaluate_frozen_rule(
            runtime, expected_families=2, expected_sa_choices=1
        )
        self.assertFalse(summary["primary_success"])
        self.assertLess(summary["frozen_hybrid_henikoff_total_seconds"], 15.0)
        self.assertGreater(summary["frozen_hybrid_henikoff_total_seconds"], 2.0)

    def test_paired_total_ci_is_exact_for_constant_delta(self):
        estimate, low, high = paired_total_ci(
            np.full(10, 5.0), np.full(10, 3.0), n_resamples=100
        )
        self.assertEqual((estimate, low, high), (20.0, 20.0, 20.0))


if __name__ == "__main__":
    unittest.main()
