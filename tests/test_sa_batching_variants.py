from __future__ import annotations

import unittest

import pandas as pd

from analysis.benchmark_sa_batching_variants import (
    aggregate_variant_runtime,
    build_family_cohorts,
)


class SaBatchingVariantTests(unittest.TestCase):
    def test_cohorts_preserve_order_and_do_not_split_families(self):
        manifest = pd.DataFrame(
            {
                "FAM": ["a", "b", "c", "d"],
                "raw_residues": [40, 50, 120, 20],
            }
        )
        self.assertEqual(
            build_family_cohorts(manifest, residue_budget=100),
            [["a", "b"], ["c"], ["d"]],
        )

    def test_variant_summary_aggregates_cohorts_before_repeats(self):
        runtime = pd.DataFrame(
            {
                "variant": ["a", "a", "a", "a"],
                "repeat": [0, 0, 1, 1],
                "cohort": [0, 1, 0, 1],
                "cohort_seconds": [2.0, 3.0, 4.0, 5.0],
            }
        )
        summary = aggregate_variant_runtime(runtime).iloc[0]
        self.assertEqual(summary["repeats"], 2)
        self.assertEqual(summary["median"], 7.0)
        self.assertEqual(summary["sum_cohort_median_seconds"], 7.0)


if __name__ == "__main__":
    unittest.main()
