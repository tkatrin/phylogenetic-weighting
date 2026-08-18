from __future__ import annotations

import unittest

import pandas as pd

from analysis.benchmark_sa_batching_variants import BUDGETED, EXACT
from analysis.evaluate_mafft_end_to_end_quality import (
    BALANCING_METRICS,
    MAFFT_CLUSTERING,
    MAFFT_HENIKOFF,
    MODEL,
)
from analysis.evaluate_sa_batching_variants import (
    budget_coverage_summary,
    optimization_criterion,
)


class SaBatchingEvaluationTests(unittest.TestCase):
    def test_budget_coverage_summary(self):
        predictions = pd.DataFrame(
            {
                "variant": [EXACT, EXACT, BUDGETED, BUDGETED],
                "FAM": ["a", "b", "a", "b"],
                "raw_residues": [100, 3000, 100, 3000],
                "embedded_residues": [100, 3000, 100, 2044],
            }
        )
        summary = budget_coverage_summary(predictions)
        self.assertEqual(summary["affected_sequences"], 1)
        self.assertEqual(summary["affected_families"], 1)
        self.assertEqual(summary["removed_residues"], 956)
        self.assertAlmostEqual(summary["affected_sequence_percent"], 50.0)

    def test_criterion_requires_speed_and_quality(self):
        values = {MODEL: 1.0, EXACT: 1.01, BUDGETED: 1.03}
        metrics = pd.DataFrame(
            [
                {"method_name": method, "metric": metric, "mean": value}
                for method, value in values.items()
                for metric in BALANCING_METRICS
            ]
        )
        variant_runtime = pd.DataFrame(
            {
                "variant": [EXACT, BUDGETED],
                "sum_cohort_median_seconds": [80.0, 70.0],
            }
        )
        family_runtime = pd.DataFrame(
            {
                "henikoff_end_to_end_seconds": [50.0, 50.0],
                "clustering_end_to_end_seconds": [55.0, 55.0],
            }
        )
        result = optimization_criterion(metrics, variant_runtime, family_runtime)
        self.assertTrue(result["variants"][EXACT]["joint_success"])
        self.assertTrue(result["variants"][BUDGETED]["speed_success"])
        self.assertFalse(result["variants"][BUDGETED]["quality_success"])
        self.assertFalse(result["variants"][BUDGETED]["joint_success"])


if __name__ == "__main__":
    unittest.main()
