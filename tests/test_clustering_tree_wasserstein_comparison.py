import unittest

import numpy as np
import pandas as pd
from ete3 import Tree

from analysis.phylogenetic_weight_metrics import tree_wasserstein
from analysis.run_clustering_tree_wasserstein_comparison import (
    batch_tree_wasserstein,
    clustering_config_id,
    clustering_weights,
    select_nested_clustering_configs,
)


class ClusteringTreeWassersteinComparisonTest(unittest.TestCase):
    def test_batch_tree_wasserstein_matches_scalar_implementation(self):
        tree = Tree("((a:1,b:1):2,c:3);", format=1)
        names = ["a", "b", "c"]
        target = np.asarray([2.0, 1.0, 0.5])
        predictions = np.asarray(
            [
                [2.0, 1.0, 0.5],
                [0.5, 1.0, 2.0],
            ]
        )
        raw, normalized = batch_tree_wasserstein(
            tree,
            names,
            target,
            predictions,
        )
        for index, prediction in enumerate(predictions):
            expected = tree_wasserstein(
                tree,
                names,
                target,
                prediction,
            )
            self.assertAlmostEqual(raw[index], expected["tree_wasserstein"])
            self.assertAlmostEqual(
                normalized[index],
                expected["normalized_tree_wasserstein"],
            )

    def test_clustering_weights_are_positive_and_normalized(self):
        identity = np.asarray(
            [
                [1.0, 0.8, 0.2],
                [0.8, 1.0, 0.2],
                [0.2, 0.2, 1.0],
            ]
        )
        for mode in ("identity_neighbors", "similarity_adjusted", "components"):
            weights = clustering_weights(identity, mode, 0.7)
            self.assertTrue((weights > 0).all())
            self.assertAlmostEqual(float(weights.sum()), 3.0)
            self.assertGreater(weights[2], weights[0])

    def test_nested_selection_uses_only_inner_validation(self):
        folds = pd.DataFrame(
            [
                {"outer_fold": 0, "FAM": "inner", "role": "inner_validation"},
                {"outer_fold": 0, "FAM": "train", "role": "inner_train"},
                {"outer_fold": 0, "FAM": "outer", "role": "outer_test"},
            ]
        )
        rows = []
        configurations = [
            ("gap_ignored", "components", 0.4),
            ("gap_ignored", "components", 0.8),
        ]
        for family, first_error, second_error in (
            ("inner", 0.1, 0.9),
            ("train", 0.9, 0.1),
            ("outer", 0.9, 0.1),
        ):
            for configuration, error in zip(
                configurations,
                (first_error, second_error),
                strict=True,
            ):
                identity_mode, weighting_mode, threshold = configuration
                rows.append(
                    {
                        "FAM": family,
                        "config_id": clustering_config_id(*configuration),
                        "identity_mode": identity_mode,
                        "weighting_mode": weighting_mode,
                        "threshold": threshold,
                        "power": 1.0,
                        "normalized_tree_wasserstein": error,
                        "quantile_balanced_mae": error,
                        "log_neff_error": error,
                    }
                )
        selected, scores = select_nested_clustering_configs(
            pd.DataFrame(rows),
            folds,
        )
        self.assertEqual(float(selected.loc[0, "threshold"]), 0.4)
        self.assertEqual(set(scores["n_inner_validation_families"]), {1})


if __name__ == "__main__":
    unittest.main()
