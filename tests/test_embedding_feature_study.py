import unittest

import numpy as np
import pandas as pd

from analysis.embedding_feature_study import (
    GEOMETRY_FEATURE_NAMES,
    build_feature_variant,
    center_embeddings_within_family,
    distance_geometry_features,
)


class EmbeddingFeatureStudyTest(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(
            {
                "FAM": ["A", "A", "A", "B", "B"],
                "ANO": [3, 3, 3, 2, 2],
                "sequence": ["a1", "a2", "a3", "b1", "b2"],
                "phylo_weight": [1.0] * 5,
                "split": ["train", "train", "train", "validation", "validation"],
            }
        )
        self.embedding = np.asarray(
            [
                [1.0, 2.0, 0.0],
                [2.0, 4.0, 1.0],
                [3.0, 3.0, 2.0],
                [10.0, 2.0, 1.0],
                [12.0, 4.0, 3.0],
            ],
            dtype=np.float32,
        )

    def test_centering_is_within_family(self):
        centered = center_embeddings_within_family(
            self.rows,
            self.embedding,
        )
        for _, group in self.rows.groupby("FAM"):
            np.testing.assert_allclose(
                centered[group.index].mean(axis=0),
                0.0,
                atol=1e-6,
            )

    def test_geometry_features_are_permutation_equivariant(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(12, 5))
        delta = points[:, None, :] - points[None, :, :]
        distance = np.sqrt(np.sum(delta**2, axis=2))
        permutation = rng.permutation(len(points))
        original = distance_geometry_features(distance)
        permuted = distance_geometry_features(
            distance[np.ix_(permutation, permutation)]
        )
        np.testing.assert_allclose(
            permuted,
            original[permutation],
            rtol=1e-5,
            atol=1e-6,
        )

    def test_feature_variants_have_expected_dimensions(self):
        centered = center_embeddings_within_family(
            self.rows,
            self.embedding,
        )
        density = np.ones((5, 16), dtype=np.float32)
        geometry = np.ones(
            (5, len(GEOMETRY_FEATURE_NAMES)),
            dtype=np.float32,
        )
        top_indices = np.asarray([0, 2])
        expected = {
            "full_embedding": 3,
            "full_embedding_density": 19,
            "centered_embedding_density": 19,
            "geometry_only": len(GEOMETRY_FEATURE_NAMES),
            "saliency_geometry": 4 + len(GEOMETRY_FEATURE_NAMES),
            "full_cosine_geometry": 3 + len(GEOMETRY_FEATURE_NAMES) // 3,
            "full_euclidean_geometry": 3 + len(GEOMETRY_FEATURE_NAMES) // 3,
            "full_saliency_l1_geometry": (
                3 + len(GEOMETRY_FEATURE_NAMES) // 3
            ),
            "full_geometry": 3 + len(GEOMETRY_FEATURE_NAMES),
            "centered_geometry": 3 + len(GEOMETRY_FEATURE_NAMES),
            "full_centered_density": 22,
            "full_centered_geometry": 6 + len(GEOMETRY_FEATURE_NAMES),
        }
        for name, dimension in expected.items():
            with self.subTest(name=name):
                features = build_feature_variant(
                    name,
                    self.embedding,
                    centered,
                    density,
                    geometry,
                    top_indices,
                )
                self.assertEqual(features.shape, (5, dimension))
                self.assertEqual(features.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
