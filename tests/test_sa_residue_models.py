from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.amplify_models import (
    fixed_gaussian_projection,
    projected_residue_summary,
)
from analysis.sa_advanced_models import _one_family_knn_graph
from analysis.sa_residue_models import (
    ListwiseTrainingConfig,
    ResidualGraphConfig,
    ResidueAttentionPool,
    ResidueAwareConfig,
    ResidueAwareMLP,
    ResidueResidualGraph,
    ensemble_seed_predictions,
    listwise_family_loss,
    load_residue_static_features,
    residue_static_features_from_arrays,
    soft_rank,
    soft_spearman_loss,
)


class SaResidueModelTests(unittest.TestCase):
    def test_fixed_projection_is_deterministic_and_data_independent(self):
        first = fixed_gaussian_projection(12, 5, 17)
        second = fixed_gaussian_projection(12, 5, 17)
        different = fixed_gaussian_projection(12, 5, 18)
        self.assertEqual(first.shape, (12, 5))
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, different))

    def test_projected_summary_contains_mean_std_and_three_segments(self):
        residues = np.arange(24, dtype=np.float32).reshape(6, 4)
        summary = projected_residue_summary(residues)
        self.assertEqual(summary.shape, (20,))
        np.testing.assert_allclose(summary[:4], residues.mean(axis=0))
        np.testing.assert_allclose(summary[4:8], residues.std(axis=0))
        np.testing.assert_allclose(summary[8:12], residues[:2].mean(axis=0))
        np.testing.assert_allclose(
            summary[12:16],
            residues[2:4].mean(axis=0),
        )
        np.testing.assert_allclose(
            summary[16:20],
            residues[4:].mean(axis=0),
        )

    def test_attention_pool_preserves_sequence_partition_and_gradients(self):
        torch.manual_seed(3)
        residues = torch.randn(12, 6, requires_grad=True)
        lengths = torch.tensor([3, 5, 4])
        pool = ResidueAttentionPool(projection_dim=6, heads=4)
        output = pool(residues, lengths)
        self.assertEqual(output.shape, (3, 24))
        torch.testing.assert_close(
            output.reshape(3, 4, 6).mean(dim=0),
            torch.zeros((4, 6)),
            atol=1e-6,
            rtol=1e-6,
        )
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(residues.grad).all())
        self.assertTrue(torch.isfinite(pool.queries.grad).all())

    def test_soft_rank_orders_values_and_spearman_has_gradient(self):
        values = torch.tensor([0.1, 2.0, -1.0, 0.7], requires_grad=True)
        ranks = soft_rank(values, temperature=0.1)
        self.assertEqual(int(ranks.argmax()), 1)
        target_rank = torch.tensor([2.0, 4.0, 1.0, 3.0])
        loss = soft_spearman_loss(values, target_rank, temperature=0.1)
        loss.backward()
        self.assertLess(float(loss.detach()), 0.1)
        self.assertTrue(torch.isfinite(values.grad).all())

    def test_residue_models_normalize_weights_and_freeze_base(self):
        torch.manual_seed(7)
        static = torch.randn(8, 11)
        lengths = torch.tensor([2, 3, 1, 4, 2, 2, 3, 2])
        residues = torch.randn(int(lengths.sum()), 6)
        base = ResidueAwareMLP(
            ResidueAwareConfig(
                static_dim=11,
                projection_dim=6,
                attention_heads=4,
                hidden_dim=16,
                dropout=0.0,
            )
        ).eval()
        base_output = base(static, residues, lengths)
        self.assertAlmostEqual(
            float(base_output["weight"].sum().detach()),
            8.0,
            places=5,
        )
        graph = _one_family_knn_graph(
            np.random.default_rng(5).normal(size=(8, 5)).astype(np.float32),
            3,
        )
        residual = ResidueResidualGraph(
            base,
            ResidualGraphConfig(
                k=3,
                message_layers=1,
                hidden_dim=16,
                dropout=0.0,
            ),
        )
        output = residual(
            static,
            residues,
            lengths,
            torch.from_numpy(graph.neighbors),
            torch.from_numpy(graph.edge_features),
        )
        self.assertAlmostEqual(
            float(output["weight"].sum().detach()),
            8.0,
            places=5,
        )
        self.assertTrue(
            all(
                not parameter.requires_grad
                for parameter in residual.base_model.parameters()
            )
        )
        self.assertAlmostEqual(
            float(output["score_correction"].mean().detach()),
            0.0,
            places=6,
        )

    def test_listwise_loss_is_finite(self):
        torch.manual_seed(11)
        model = ResidueAwareMLP(
            ResidueAwareConfig(
                static_dim=5,
                projection_dim=4,
                attention_heads=2,
                hidden_dim=12,
                dropout=0.0,
            )
        )
        lengths = torch.tensor([2, 3, 2, 4])
        output = model(
            torch.randn(4, 5),
            torch.randn(int(lengths.sum()), 4),
            lengths,
        )
        target = torch.tensor([0.3, 1.1, 0.6, 2.0])
        target_rank = torch.tensor([1.0, 3.0, 2.0, 4.0])
        loss, components = listwise_family_loss(
            output,
            target,
            target_rank,
            ListwiseTrainingConfig(),
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(np.isfinite(value) for value in components.values()))

    def test_static_residue_features_are_family_centered(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            family_dir = root / "families"
            family_dir.mkdir()
            names = ["s1", "s2", "s3"]
            pd.DataFrame({"sequence": names}).to_csv(
                family_dir / "fam_names.csv",
                index=False,
            )
            offsets = np.asarray([0, 2, 5, 9], dtype=np.int64)
            np.save(family_dir / "fam_offsets.npy", offsets)
            summaries = np.arange(45, dtype=np.float32).reshape(3, 15)
            np.save(family_dir / "fam_summaries.npy", summaries)
            rows = pd.DataFrame(
                {
                    "FAM": ["fam"] * 3,
                    "sequence": names,
                }
            )
            features = load_residue_static_features(
                rows,
                root,
                projection_dim=3,
            )
            self.assertEqual(features.shape, (3, 33))
            np.testing.assert_allclose(
                features[:, :15].mean(axis=0),
                0.0,
                atol=1e-6,
            )
            self.assertTrue(np.isfinite(features).all())
            direct = residue_static_features_from_arrays(
                summaries,
                np.diff(offsets),
                projection_dim=3,
            )
            np.testing.assert_allclose(features, direct)

    def test_seed_ensemble_preserves_family_normalization(self):
        records = []
        for seed, prediction in (
            (42, [0.5, 1.5]),
            (43, [0.8, 1.2]),
        ):
            for sequence, target, value in zip(
                ("a", "b"),
                (0.6, 1.4),
                prediction,
                strict=True,
            ):
                records.append(
                    {
                        "seed": seed,
                        "FAM": "fam",
                        "ANO": 2,
                        "sequence": sequence,
                        "phylo_weight": target,
                        "prediction_weight": value,
                        "zero_probability": 0.0,
                    }
                )
        prediction, evaluation = ensemble_seed_predictions(
            pd.DataFrame(records),
            "ensemble",
        )
        self.assertAlmostEqual(prediction["prediction_weight"].sum(), 2.0)
        self.assertEqual(evaluation["method_name"].iloc[0], "ensemble")


if __name__ == "__main__":
    unittest.main()
