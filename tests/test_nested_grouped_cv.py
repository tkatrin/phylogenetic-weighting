import unittest

import numpy as np
import pandas as pd

from analysis.nested_grouped_cv import (
    NestedCVConfig,
    make_nested_family_folds,
    pca_density_features_for_fold,
)


class NestedGroupedCVTest(unittest.TestCase):
    def setUp(self):
        rows = []
        for family_index in range(30):
            size = 5 + family_index
            family_id = f"F{family_index:02d}"
            for sequence_index in range(size):
                rows.append(
                    {
                        "FAM": family_id,
                        "ANO": size,
                        "sequence": f"{family_id}_{sequence_index}",
                    }
                )
        self.rows = pd.DataFrame(rows)

    def test_every_family_is_outer_test_once(self):
        config = NestedCVConfig(
            seed=42,
            outer_folds=5,
            size_bins=5,
            inner_validation_fraction=0.20,
        )
        folds = make_nested_family_folds(self.rows, config)
        outer = folds[folds["role"].eq("outer_test")]
        self.assertEqual(outer["FAM"].nunique(), 30)
        self.assertTrue(outer.groupby("FAM").size().eq(1).all())
        for _, part in folds.groupby("outer_fold"):
            self.assertEqual(set(part["role"]), {
                "inner_train",
                "inner_validation",
                "outer_test",
            })
            self.assertEqual(part["FAM"].nunique(), 30)

    def test_fold_assignment_is_deterministic(self):
        config = NestedCVConfig()
        first = make_nested_family_folds(self.rows, config)
        second = make_nested_family_folds(self.rows, config)
        pd.testing.assert_frame_equal(first, second)

    def test_expected_population_is_configurable(self):
        config = NestedCVConfig(expected_families=30)
        self.assertEqual(config.expected_families, 30)

    def test_pca_features_have_expected_shape_and_are_finite(self):
        rng = np.random.default_rng(42)
        embeddings = rng.normal(size=(100, 12)).astype(np.float32)
        density = rng.normal(size=(100, 16)).astype(np.float32)
        fit_mask = np.arange(100) < 70
        features = pca_density_features_for_fold(
            embeddings,
            density,
            fit_mask,
            components=5,
            seed=42,
        )
        self.assertEqual(features.shape, (100, 21))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
