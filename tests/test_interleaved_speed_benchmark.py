from __future__ import annotations

import unittest

import pandas as pd

from analysis.benchmark_interleaved_end_to_end import (
    aggregate_interleaved_runtime,
    scheduled_families,
    scheduled_pipeline_order,
)


class InterleavedSpeedBenchmarkTests(unittest.TestCase):
    def test_schedule_is_reproducible_and_changes_between_repeats(self):
        manifest = pd.DataFrame({"FAM": [f"f{i}" for i in range(20)]})
        first = scheduled_families(manifest, 0)
        self.assertEqual(first, scheduled_families(manifest, 0))
        self.assertNotEqual(first, scheduled_families(manifest, 1))
        self.assertEqual(set(first), set(manifest["FAM"]))
        self.assertEqual(
            scheduled_pipeline_order(123, 2),
            scheduled_pipeline_order(123, 2),
        )

    def test_summary_uses_sum_of_within_family_medians(self):
        runtime = pd.DataFrame(
            {
                "FAM": ["a", "a", "a", "b", "b", "b"],
                "repeat": [0, 1, 2, 0, 1, 2],
                "sa_end_to_end_seconds": [1.0, 100.0, 2.0, 4.0, 6.0, 5.0],
                "henikoff_end_to_end_seconds": [8.0, 7.0, 9.0, 3.0, 2.0, 4.0],
                "clustering_end_to_end_seconds": [9.0, 8.0, 10.0, 4.0, 3.0, 5.0],
            }
        )
        summary = aggregate_interleaved_runtime(runtime).set_index("method_name")
        self.assertEqual(
            summary.loc[
                "sa_multiscale_density__panther_development800__seed_ensemble",
                "sum_family_median_seconds",
            ],
            7.0,
        )
        self.assertEqual(
            summary.loc[
                "mafft_henikoff_end_to_end", "sum_family_median_seconds"
            ],
            11.0,
        )


if __name__ == "__main__":
    unittest.main()
