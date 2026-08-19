from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from analysis.embedding_feature_study import GEOMETRY_BASE_NAMES
from analysis.sa_feature_search import (
    FEATURE_SELECTED_METHOD,
    FEATURE_VARIANTS,
    build_sa_feature_variant,
    copy_selected_outer_rows,
    pca_components_for_variant,
    select_inner_candidate,
)


class SaFeatureSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(4)
        self.embeddings = rng.normal(size=(6, 640)).astype(np.float32)
        self.centered = self.embeddings - self.embeddings.mean(axis=0)
        self.density = rng.normal(size=(6, 16)).astype(np.float32)
        self.geometry = rng.normal(
            size=(6, 3 * len(GEOMETRY_BASE_NAMES))
        ).astype(np.float32)
        self.top_indices = np.arange(64)
        self.latents = {
            component_count: rng.normal(
                size=(6, component_count)
            ).astype(np.float32)
            for component_count in (32, 64, 128, 256)
        }
        self.latent_geometry = {
            component_count: rng.normal(
                size=(6, 2 * len(GEOMETRY_BASE_NAMES))
            ).astype(np.float32)
            for component_count in (32, 64, 128, 256)
        }

    def build(self, variant: str) -> np.ndarray:
        return build_sa_feature_variant(
            variant,
            self.embeddings,
            self.centered,
            self.density,
            self.geometry,
            self.top_indices,
            self.latents,
            self.latent_geometry,
        )

    def test_all_declared_variants_are_finite_and_aligned(self) -> None:
        for variant in FEATURE_VARIANTS:
            with self.subTest(variant=variant):
                result = self.build(variant)
                self.assertEqual(result.shape[0], len(self.embeddings))
                self.assertTrue(np.isfinite(result).all())

    def test_expected_feature_dimensions(self) -> None:
        expected = {
            "full_embedding": 640,
            "centered_embedding": 640,
            "full_embedding_density": 656,
            "centered_embedding_density": 656,
            "geometry_only": 96,
            "saliency_geometry": 224,
            "full_cosine_geometry": 672,
            "full_euclidean_geometry": 672,
            "full_saliency_l1_geometry": 672,
            "full_geometry": 736,
            "centered_geometry": 736,
            "full_centered_density": 1296,
            "full_centered_geometry": 1376,
            "centered_pca_32_augmented": 832,
            "centered_pca_64_augmented": 864,
            "centered_pca_128_augmented": 928,
            "centered_pca_256_augmented": 1056,
            "centered_pca_128_geometry_only": 192,
        }
        self.assertEqual(set(expected), set(FEATURE_VARIANTS))
        for variant, dimension in expected.items():
            with self.subTest(variant=variant):
                self.assertEqual(self.build(variant).shape[1], dimension)

    def test_pca_variant_parser(self) -> None:
        self.assertEqual(
            pca_components_for_variant("centered_pca_32_augmented"),
            32,
        )
        self.assertEqual(
            pca_components_for_variant(
                "centered_pca_128_geometry_only"
            ),
            128,
        )
        self.assertIsNone(pca_components_for_variant("full_geometry"))

    def test_inner_selection_never_uses_outer_score(self) -> None:
        candidates = pd.DataFrame(
            {
                "outer_fold": [0, 0],
                "feature_variant": ["a", "b"],
                "method_name": ["method_a", "method_b"],
                "inner_validation_spearman": [0.70, 0.60],
                "outer_test_spearman": [0.10, 0.99],
            }
        )
        selected = select_inner_candidate(candidates)
        self.assertEqual(selected["method_name"], "method_a")

    def test_selected_outer_rows_follow_fold_mapping(self) -> None:
        frame = pd.DataFrame(
            {
                "outer_fold": [0, 0, 1, 1],
                "method_name": ["a", "b", "a", "b"],
                "FAM": ["f0", "f0", "f1", "f1"],
                "spearman": [0.1, 0.2, 0.3, 0.4],
            }
        )
        selections = pd.DataFrame(
            {
                "outer_fold": [0, 1],
                "selected_source_method": ["a", "b"],
            }
        )
        selected = copy_selected_outer_rows(
            frame,
            selections,
            FEATURE_SELECTED_METHOD,
        )
        self.assertEqual(selected["spearman"].tolist(), [0.1, 0.4])
        self.assertEqual(
            set(selected["method_name"]),
            {FEATURE_SELECTED_METHOD},
        )


if __name__ == "__main__":
    unittest.main()
