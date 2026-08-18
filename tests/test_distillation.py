from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.distillation import (
    LinearDistillationAdapter,
    build_augmented_features,
    center_embeddings_within_families,
    fit_distillation_adapter,
    fit_student_pca_control,
    geometry_fidelity,
    latent_geometry_features,
)
from analysis.summarize_distillation import (
    assert_identical_folds,
    candidate_runtime_record,
)


class DistillationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = pd.DataFrame(
            {
                "FAM": ["A"] * 4 + ["B"] * 4,
                "sequence": [f"s{index}" for index in range(8)],
            }
        )
        rng = np.random.default_rng(12)
        self.student = rng.normal(size=(8, 6)).astype(np.float32)
        projection = rng.normal(size=(6, 8)).astype(np.float32)
        self.teacher = (self.student @ projection).astype(np.float32)
        self.fit_mask = np.asarray(
            [True, True, True, True, False, False, False, False]
        )

    def test_centering_is_family_local(self) -> None:
        centered = center_embeddings_within_families(
            self.rows,
            self.student,
        )
        for _, group in self.rows.groupby("FAM"):
            index = group.index.to_numpy()
            np.testing.assert_allclose(
                centered[index].mean(axis=0),
                0.0,
                atol=1e-6,
            )

    def test_adapter_never_fits_non_fit_teacher_rows(self) -> None:
        centered_student = center_embeddings_within_families(
            self.rows,
            self.student,
        )
        centered_teacher = center_embeddings_within_families(
            self.rows,
            self.teacher,
        )
        first = fit_distillation_adapter(
            centered_student,
            centered_teacher,
            self.fit_mask,
            components=3,
            alpha=10.0,
            seed=4,
        )
        changed_teacher = centered_teacher.copy()
        changed_teacher[~self.fit_mask] += 10_000
        second = fit_distillation_adapter(
            centered_student,
            changed_teacher,
            self.fit_mask,
            components=3,
            alpha=10.0,
            seed=4,
        )
        np.testing.assert_allclose(
            first.transform(centered_student),
            second.transform(centered_student),
            atol=1e-6,
        )

    def test_adapter_and_control_round_trip(self) -> None:
        centered_student = center_embeddings_within_families(
            self.rows,
            self.student,
        )
        centered_teacher = center_embeddings_within_families(
            self.rows,
            self.teacher,
        )
        adapter = fit_distillation_adapter(
            centered_student,
            centered_teacher,
            self.fit_mask,
            components=3,
            alpha=10.0,
            seed=4,
        )
        control = fit_student_pca_control(
            centered_student,
            self.fit_mask,
            components=3,
            seed=4,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            adapter.save(root / "adapter.npz")
            control.save(root / "control.npz")
            loaded_adapter = LinearDistillationAdapter.load(
                root / "adapter.npz"
            )
            np.testing.assert_allclose(
                adapter.transform(centered_student),
                loaded_adapter.transform(centered_student),
                atol=1e-6,
            )

    def test_geometry_features_and_fidelity(self) -> None:
        centered_student = center_embeddings_within_families(
            self.rows,
            self.student,
        )
        geometry, runtime = latent_geometry_features(
            self.rows,
            centered_student,
        )
        self.assertEqual(geometry.shape, (8, 64))
        self.assertTrue(np.isfinite(geometry).all())
        self.assertEqual(len(runtime), 2)
        summary, per_family = geometry_fidelity(
            self.rows,
            centered_student,
            centered_student,
            np.ones(8, dtype=bool),
            pairs_per_family=100,
            seed=4,
        )
        self.assertAlmostEqual(summary["selection_score"], 1.0)
        self.assertEqual(len(per_family), 2)

    def test_feature_blocks_must_align(self) -> None:
        good = build_augmented_features(
            np.zeros((8, 6), dtype=np.float32),
            np.zeros((8, 96), dtype=np.float32),
            np.zeros((8, 3), dtype=np.float32),
            np.zeros((8, 64), dtype=np.float32),
        )
        self.assertEqual(good.shape, (8, 169))
        with self.assertRaises(ValueError):
            build_augmented_features(
                np.zeros((8, 6), dtype=np.float32),
                np.zeros((7, 96), dtype=np.float32),
                np.zeros((8, 3), dtype=np.float32),
                np.zeros((8, 64), dtype=np.float32),
            )

    def test_fold_and_runtime_audits(self) -> None:
        folds = pd.DataFrame(
            {
                "outer_fold": [0, 0],
                "FAM": ["A", "B"],
                "ANO": [4, 4],
                "size_bin": [0, 1],
                "role": ["outer_test", "inner_train"],
            }
        )
        assert_identical_folds(folds, folds.copy())
        changed = folds.copy()
        changed.loc[0, "role"] = "inner_train"
        with self.assertRaises(AssertionError):
            assert_identical_folds(folds, changed)

        sa_runtime = pd.Series(
            {
                "n_families": 2,
                "n_sequences": 8,
                "n_residues": 100,
                "embedding_seconds": 10.0,
                "fasta_read_seconds": 1.0,
                "model_load_seconds": 2.0,
            }
        )
        downstream = pd.DataFrame(
            {
                "FAM": ["A", "B"],
                "method_name": ["candidate", "candidate"],
                "downstream_seconds": [2.0, 3.0],
            }
        )
        result = candidate_runtime_record(
            "candidate",
            sa_runtime,
            downstream,
        )
        self.assertEqual(
            result["warm_raw_fasta_to_weights_seconds"],
            16.0,
        )


if __name__ == "__main__":
    unittest.main()
