from __future__ import annotations

import unittest

import numpy as np
from ete3 import Tree

from analysis.phylogenetic_weight_metrics import (
    evaluate_phylogenetic_family,
    log_neff_error,
    phylogenetic_zp,
    quantile_balanced_absolute_error,
    representation_weighted_rmse,
    tree_wasserstein,
)


class PhylogeneticWeightMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = Tree("((a:1,b:1):1,c:1);", format=1)
        self.names = ["a", "b", "c"]

    def test_tree_wasserstein_is_zero_for_identical_distribution(self):
        target = np.asarray([3.0, 0.0, 0.0])
        result = tree_wasserstein(
            self.tree,
            self.names,
            target,
            target,
        )
        self.assertAlmostEqual(result["tree_wasserstein"], 0.0)
        self.assertAlmostEqual(result["normalized_tree_wasserstein"], 0.0)

    def test_tree_wasserstein_penalizes_distant_mass_more(self):
        target = np.asarray([3.0, 0.0, 0.0])
        close = tree_wasserstein(
            self.tree,
            self.names,
            target,
            np.asarray([0.0, 3.0, 0.0]),
        )
        distant = tree_wasserstein(
            self.tree,
            self.names,
            target,
            np.asarray([0.0, 0.0, 3.0]),
        )
        self.assertLess(
            close["tree_wasserstein"],
            distant["tree_wasserstein"],
        )
        self.assertLessEqual(
            distant["normalized_tree_wasserstein"],
            1.0,
        )

    def test_tree_wasserstein_rejects_misaligned_leaf_names(self):
        with self.assertRaisesRegex(ValueError, "do not match"):
            tree_wasserstein(
                self.tree,
                ["a", "b", "wrong"],
                np.ones(3),
                np.ones(3),
            )

    def test_phylogenetic_z2_is_zero_for_identical_distribution(self):
        target = np.asarray([0.2, 0.8, 2.0])
        self.assertAlmostEqual(
            phylogenetic_zp(self.tree, self.names, target, target, p=2),
            0.0,
        )

    def test_phylogenetic_z2_penalizes_distant_mass_more(self):
        target = np.asarray([3.0, 0.0, 0.0])
        close = phylogenetic_zp(
            self.tree,
            self.names,
            target,
            np.asarray([0.0, 3.0, 0.0]),
            p=2,
        )
        distant = phylogenetic_zp(
            self.tree,
            self.names,
            target,
            np.asarray([0.0, 0.0, 3.0]),
            p=2,
        )
        self.assertLess(close, distant)

    def test_phylogenetic_z2_emphasizes_one_large_clade_error(self):
        tree = Tree("(a:1,b:1,c:1,d:1);", format=1)
        names = ["a", "b", "c", "d"]
        target = np.ones(4)
        concentrated = np.asarray([1.6, 0.4, 1.0, 1.0])
        dispersed = np.asarray([1.3, 1.3, 0.7, 0.7])
        concentrated_l1 = phylogenetic_zp(
            tree, names, target, concentrated, p=1
        )
        dispersed_l1 = phylogenetic_zp(
            tree, names, target, dispersed, p=1
        )
        self.assertAlmostEqual(concentrated_l1, dispersed_l1)
        self.assertGreater(
            phylogenetic_zp(tree, names, target, concentrated, p=2),
            phylogenetic_zp(tree, names, target, dispersed, p=2),
        )

    def test_representation_weighted_rmse_emphasizes_high_target_weight(self):
        target = np.asarray([0.2, 0.8, 2.0])
        high_error = np.asarray([0.2, 0.8, 1.0])
        low_error = np.asarray([1.2, 0.8, 2.0])
        self.assertGreater(
            representation_weighted_rmse(target, high_error),
            representation_weighted_rmse(target, low_error),
        )

    def test_macro_mae_equals_l1_distance_between_normalized_weights(self):
        target = np.asarray([0.5, 1.0, 1.5])
        predicted = np.asarray([0.8, 0.7, 1.5])
        mae = np.mean(np.abs(target - predicted))
        probability_l1 = np.abs(target / 3 - predicted / 3).sum()
        self.assertAlmostEqual(mae, probability_l1)

    def test_quantile_balanced_mae_gives_each_available_stratum_equal_weight(self):
        target = np.asarray([0.0, 0.1, 0.2, 1.0, 2.0, 3.0])
        predicted = np.asarray([1.0, 0.1, 0.2, 1.0, 2.0, 2.0])
        result = quantile_balanced_absolute_error(target, predicted)
        expected = np.mean(
            [
                result["mae_zero"],
                result["mae_low_positive"],
                result["mae_middle_positive"],
                result["mae_high_positive"],
            ]
        )
        self.assertAlmostEqual(result["quantile_balanced_mae"], expected)

    def test_log_neff_error_is_symmetric(self):
        first = np.asarray([0.2, 0.8, 2.0])
        second = np.ones(3)
        self.assertAlmostEqual(
            log_neff_error(first, second),
            log_neff_error(second, first),
        )

    def test_uniform_prediction_has_zero_mae_skill(self):
        target = np.asarray([0.2, 0.8, 2.0])
        result = evaluate_phylogenetic_family(
            self.tree,
            self.names,
            target,
            np.ones(3),
        )
        self.assertAlmostEqual(result["mae_skill"], 0.0)
        self.assertAlmostEqual(result["tree_wasserstein_skill"], 0.0)
        self.assertAlmostEqual(result["phylogenetic_z2_skill"], 0.0)
        self.assertAlmostEqual(result["rmse_skill"], 0.0)
        self.assertAlmostEqual(
            result["representation_weighted_rmse_skill"],
            0.0,
        )
        self.assertAlmostEqual(
            result["quantile_balanced_mae_skill"],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
