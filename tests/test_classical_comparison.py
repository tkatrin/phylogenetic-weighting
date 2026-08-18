import unittest

import numpy as np
import pandas as pd

from analysis.classical_comparison import (
    coarse_taxon_group,
    clustering_component_weights,
    extract_organism_code,
    gap_ignored_identity_matrix,
    inverse_group_size_weights,
    select_nested_clustering_thresholds,
)


class ClassicalComparisonTest(unittest.TestCase):
    def test_taxonomic_helpers_reproduce_course_notebook(self):
        self.assertEqual(
            extract_organism_code("P12345_HUMAN/10-90"),
            "HUMAN",
        )
        self.assertEqual(coarse_taxon_group("HUMAN"), "animal")
        self.assertEqual(coarse_taxon_group("ARATH"), "plant")
        self.assertEqual(coarse_taxon_group("ECOLI"), "bacteria_or_other")

    def test_inverse_group_weights_are_normalized(self):
        weights = inverse_group_size_weights(["a", "a", "b", "c", "c"])
        np.testing.assert_allclose(weights.sum(), 5.0)
        self.assertAlmostEqual(weights[0], weights[1])
        self.assertGreater(weights[2], weights[0])
        self.assertAlmostEqual(weights[3], weights[4])

    def test_identity_excludes_gap_sites(self):
        encoded = np.asarray(
            [
                list(b"AC-D"),
                list(b"ATGD"),
                list(b"--GD"),
            ],
            dtype=np.uint8,
        )
        identity = gap_ignored_identity_matrix(
            encoded,
            target_block_elements=8,
        )
        expected = np.asarray(
            [
                [1.0, 2 / 3, 1.0],
                [2 / 3, 1.0, 1.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(identity, expected)

    def test_component_weights_use_transitive_components(self):
        identity = np.asarray(
            [
                [1.0, 0.8, 0.2, 0.1],
                [0.8, 1.0, 0.8, 0.1],
                [0.2, 0.8, 1.0, 0.1],
                [0.1, 0.1, 0.1, 1.0],
            ]
        )
        weights = clustering_component_weights(identity, 0.7)
        np.testing.assert_allclose(weights.sum(), 4.0)
        np.testing.assert_allclose(weights[:3], weights[0])
        self.assertGreater(weights[3], weights[0])

    def test_threshold_selection_uses_only_inner_validation(self):
        folds = pd.DataFrame(
            [
                {"outer_fold": 0, "FAM": "A", "role": "inner_validation"},
                {"outer_fold": 0, "FAM": "B", "role": "outer_test"},
                {"outer_fold": 0, "FAM": "C", "role": "inner_train"},
            ]
        )
        rows = []
        for family, scores in {
            "A": {0.4: 0.8, 0.6: 0.2},
            "B": {0.4: -1.0, 0.6: 1.0},
            "C": {0.4: -1.0, 0.6: 1.0},
        }.items():
            for threshold, score in scores.items():
                row = {
                    "FAM": family,
                    "threshold": threshold,
                    "spearman": score,
                }
                for metric in [
                    "kendall",
                    "mae",
                    "rmse",
                    "ndcg_k",
                    "topk",
                    "neff_err",
                    "js",
                ]:
                    row[metric] = score
                rows.append(row)
        selected, scores = select_nested_clustering_thresholds(
            pd.DataFrame(rows),
            folds,
        )
        self.assertEqual(selected.loc[0, "selected_threshold"], 0.4)
        self.assertEqual(
            set(scores["n_inner_validation_families"]),
            {1},
        )


if __name__ == "__main__":
    unittest.main()
