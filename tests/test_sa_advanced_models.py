from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from analysis.amplify_models import embed_family_layers
from analysis.sa_advanced_models import (
    GraphSpec,
    LocalKNNGraphNetwork,
    RankingObjective,
    _one_family_knn_graph,
    predict_library_model,
    sampled_ranking_loss,
)
from analysis.run_sa_multilayer_study import (
    LAYER_CANDIDATES,
    build_layer_latent_candidates,
)
from analysis.prepare_full_300_split import EXPECTED_FAMILIES
from analysis.run_sa_multilayer_full_split import _restore_and_refit_rows
from analysis.run_sa_seed_stability import hierarchical_paired_bootstrap


class _FakeRegressor:
    def predict(self, features):
        return np.linspace(-1.0, 2.0, len(features))


class _FakeBlock(nn.Module):
    def __init__(self, increment: float):
        super().__init__()
        self.increment = increment

    def forward(self, hidden, *_args, **_kwargs):
        return hidden + self.increment, None


class _FakeAmplify(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.tensor(0.0))
        self.transformer_encoder = nn.ModuleList(
            [_FakeBlock(1.0), _FakeBlock(2.0), _FakeBlock(3.0)]
        )
        self.layer_norm_2 = nn.Sequential(
            nn.Identity(),
        )

    def forward(self, input_ids, attention_mask=None):
        hidden = input_ids.float().unsqueeze(-1).repeat(1, 1, 4)
        for block in self.transformer_encoder:
            hidden, _ = block(hidden, attention_mask, None, False)
        return SimpleNamespace(logits=hidden)


class _FakeTokenizer:
    def __call__(self, sequences, **_kwargs):
        lengths = [len(sequence) + 2 for sequence in sequences]
        width = max(lengths)
        input_ids = torch.zeros((len(sequences), width), dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        special = torch.ones_like(input_ids)
        for row, sequence in enumerate(sequences):
            length = len(sequence)
            input_ids[row, 1 : length + 1] = torch.arange(1, length + 1)
            attention[row, : length + 2] = 1
            special[row, 1 : length + 1] = 0
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "special_tokens_mask": special,
        }


class SaAdvancedModelTests(unittest.TestCase):
    def test_full_split_counts_are_frozen(self) -> None:
        self.assertEqual(
            EXPECTED_FAMILIES,
            {"train": 180, "validation": 60, "test": 60},
        )

    def test_full_split_restores_test_targets_after_selection(self) -> None:
        rows = pd.DataFrame(
            {
                "FAM": ["train", "validation", "test"],
                "sequence": ["a", "b", "c"],
                "split": ["train", "validation", "test"],
                "phylo_weight": [1.0, 2.0, np.nan],
            }
        )
        sealed = pd.DataFrame(
            {
                "FAM": ["test"],
                "sequence": ["c"],
                "phylo_weight": [3.0],
            }
        )
        restored = _restore_and_refit_rows(rows, sealed)
        self.assertEqual(restored["split"].tolist(), ["train", "train", "test"])
        self.assertEqual(restored["phylo_weight"].tolist(), [1.0, 2.0, 3.0])

    def test_hierarchical_bootstrap_resamples_seeds_and_families(self) -> None:
        records = []
        for seed in (1, 2, 3):
            for family in ("a", "b", "c", "d"):
                records.extend(
                    [
                        {
                            "seed": seed,
                            "FAM": family,
                            "method_name": "first",
                            "spearman": 2.0,
                        },
                        {
                            "seed": seed,
                            "FAM": family,
                            "method_name": "second",
                            "spearman": 1.0,
                        },
                    ]
                )
        result = hierarchical_paired_bootstrap(
            pd.DataFrame(records),
            "first",
            "second",
            "spearman",
            n_boot=100,
        )
        self.assertEqual(result["n_seeds"], 3)
        self.assertEqual(result["n_families"], 4)
        self.assertAlmostEqual(result["mean_delta"], 1.0)
        self.assertAlmostEqual(result["ci_2.5"], 1.0)
        self.assertAlmostEqual(result["ci_97.5"], 1.0)

    def test_multilayer_candidates_have_equal_width(self) -> None:
        rng = np.random.default_rng(17)
        layers = {
            layer: rng.normal(size=(11, 128)).astype(np.float32)
            for layer in (6, 12, 18, 24)
        }
        candidates = build_layer_latent_candidates(
            layers,
            rng.normal(size=(11, 128)).astype(np.float32),
            rng.normal(size=(11, 128)).astype(np.float32),
        )
        self.assertEqual(set(candidates), set(LAYER_CANDIDATES))
        self.assertTrue(
            all(value.shape == (11, 128) for value in candidates.values())
        )

    def test_python_seed_conversion_is_supported(self) -> None:
        import random

        random.seed(int(np.int64(42)))

    def test_library_predictions_are_positive_and_family_normalized(self):
        rows = pd.DataFrame(
            {
                "FAM": ["a"] * 4,
                "ANO": [4] * 4,
                "sequence": [f"s{i}" for i in range(4)],
                "phylo_weight": np.ones(4),
                "split": ["validation"] * 4,
            }
        )
        spec = SimpleNamespace(target_transform="raw")
        predictions, _ = predict_library_model(
            _FakeRegressor(),
            rows,
            np.zeros((4, 2), dtype=np.float32),
            "validation",
            spec,
            "fake",
        )
        self.assertTrue((predictions["prediction_weight"] >= 0).all())
        self.assertAlmostEqual(
            predictions["prediction_weight"].sum(),
            4.0,
        )

    def test_weighted_ranknet_has_finite_gradient(self):
        logits = torch.tensor([0.2, -0.1, 0.8, 0.0], requires_grad=True)
        target = torch.tensor([1.0, 0.0, 2.0, 0.5])
        loss = sampled_ranking_loss(
            logits,
            target,
            128,
            RankingObjective(
                name="weighted",
                kind="weighted_ranknet",
            ),
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_knn_graph_shapes_and_values(self):
        rng = np.random.default_rng(3)
        graph = _one_family_knn_graph(
            rng.normal(size=(12, 8)).astype(np.float32),
            5,
        )
        self.assertEqual(graph.neighbors.shape, (12, 5))
        self.assertEqual(graph.edge_features.shape, (12, 5, 3))
        self.assertTrue(np.isfinite(graph.edge_features).all())

    def test_graph_network_is_permutation_equivariant(self):
        rng = np.random.default_rng(5)
        latent = rng.normal(size=(10, 6)).astype(np.float32)
        features = rng.normal(size=(10, 9)).astype(np.float32)
        graph = _one_family_knn_graph(latent, 4)
        model = LocalKNNGraphNetwork(
            9,
            GraphSpec("test", k=4, message_layers=2, dropout=0.0),
        ).eval()
        with torch.inference_mode():
            original = model(
                torch.from_numpy(features),
                torch.from_numpy(graph.neighbors),
                torch.from_numpy(graph.edge_features),
            )["weight"].numpy()
        permutation = rng.permutation(10)
        permuted_graph = _one_family_knn_graph(latent[permutation], 4)
        with torch.inference_mode():
            permuted = model(
                torch.from_numpy(features[permutation]),
                torch.from_numpy(permuted_graph.neighbors),
                torch.from_numpy(permuted_graph.edge_features),
            )["weight"].numpy()
        restored = np.empty_like(permuted)
        restored[permutation] = permuted
        np.testing.assert_allclose(original, restored, atol=1e-5)

    def test_multilayer_extraction_uses_one_forward_pass(self):
        embeddings, timing = embed_family_layers(
            _FakeAmplify(),
            _FakeTokenizer(),
            ["ACD", "AAAA"],
            torch.device("cpu"),
            token_budget=64,
            max_batch_size=8,
            layer_numbers=(1, 3),
            expected_dimension=4,
        )
        self.assertEqual(set(embeddings), {1, 3})
        self.assertEqual(embeddings[1].shape, (2, 4))
        self.assertEqual(timing["n_batches"], 1)
        self.assertTrue((embeddings[3] > embeddings[1]).all())
        self.assertFalse(timing["normalized_intermediate_layers"])


if __name__ == "__main__":
    unittest.main()
