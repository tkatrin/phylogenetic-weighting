import unittest

import numpy as np
import torch

from analysis.amplify_models import (
    MODEL_SPECS,
    SwiGLU,
    _embedding_hidden_state,
    configure_for_embedding,
    embed_family_pooled_and_projected_summaries,
    install_non_cuda_xformers_compat,
    projected_residue_summary,
    residue_mean_pool,
    sequence_chunk_windows,
    torch_dtype,
)


class _FakeTokenizer:
    def __call__(self, sequences, **kwargs):
        values = {"A": 1, "C": 2, "D": 3, "E": 4}
        width = max(map(len, sequences)) + 2
        input_ids = torch.zeros((len(sequences), width), dtype=torch.long)
        attention = torch.zeros_like(input_ids)
        special = torch.ones_like(input_ids)
        for row, sequence in enumerate(sequences):
            encoded = [9, *(values[residue] for residue in sequence), 8]
            input_ids[row, : len(encoded)] = torch.tensor(encoded)
            attention[row, : len(encoded)] = 1
            special[row, 1 : len(encoded) - 1] = 0
        return {
            "input_ids": input_ids,
            "attention_mask": attention,
            "special_tokens_mask": special,
        }


class _FakeEmbeddingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, attention_mask):
        values = input_ids.float()
        hidden = torch.stack([values, values.square()], dim=-1)
        return type("Output", (), {"last_hidden_state": hidden})()


class AmplifyModelsTest(unittest.TestCase):
    def test_specs_use_distinct_checkpoints_with_same_hidden_size(self):
        self.assertEqual(set(MODEL_SPECS), {"amplify_120m", "sa_amplify_120m"})
        self.assertNotEqual(
            MODEL_SPECS["amplify_120m"].model_id,
            MODEL_SPECS["sa_amplify_120m"].model_id,
        )
        self.assertTrue(
            all(spec.embedding_dimension == 640 for spec in MODEL_SPECS.values())
        )
        self.assertTrue(
            all(len(spec.revision) == 40 for spec in MODEL_SPECS.values())
        )

    def test_residue_pool_excludes_specials_and_padding(self):
        hidden = torch.tensor(
            [
                [[100.0], [2.0], [4.0], [200.0], [300.0]],
                [[100.0], [3.0], [9.0], [200.0], [300.0]],
            ]
        )
        attention = torch.tensor(
            [
                [1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
            ]
        )
        special = torch.tensor(
            [
                [1, 0, 0, 1, 1],
                [1, 0, 0, 1, 1],
            ]
        )
        pooled = residue_mean_pool(hidden, attention, special)
        np.testing.assert_allclose(pooled.numpy().ravel(), [3.0, 6.0])

    def test_residue_pool_rejects_empty_sequence(self):
        with self.assertRaisesRegex(ValueError, "at least one residue"):
            residue_mean_pool(
                torch.zeros((1, 2, 3)),
                torch.ones((1, 2), dtype=torch.long),
                torch.ones((1, 2), dtype=torch.long),
            )

    def test_chunked_pooled_summaries_cover_every_residue_once(self):
        artifacts, timing = embed_family_pooled_and_projected_summaries(
            _FakeEmbeddingModel(),
            _FakeTokenizer(),
            ["ACDE", "DA"],
            np.eye(2, dtype=np.float32),
            torch.device("cpu"),
            token_budget=10,
            max_batch_size=4,
            expected_dimension=2,
            max_residues_per_chunk=2,
        )
        first = np.asarray([[1, 1], [2, 4], [3, 9], [4, 16]], dtype=np.float32)
        second = np.asarray([[3, 9], [1, 1]], dtype=np.float32)
        np.testing.assert_allclose(artifacts["embeddings"][0], first.mean(axis=0))
        np.testing.assert_allclose(artifacts["embeddings"][1], second.mean(axis=0))
        np.testing.assert_allclose(
            artifacts["summaries"][0], projected_residue_summary(first)
        )
        np.testing.assert_allclose(
            artifacts["summaries"][1], projected_residue_summary(second)
        )
        np.testing.assert_array_equal(artifacts["offsets"], [0, 4, 6])
        np.testing.assert_array_equal(artifacts["embedded_lengths"], [4, 2])
        self.assertEqual(timing["model_chunks"], 3)

    def test_budgeted_windows_cover_termini_and_keep_original_length(self):
        self.assertEqual(
            sequence_chunk_windows("ABCDEFGHIJ", 4),
            ["ABCD", "EFGH", "IJ"],
        )
        self.assertEqual(
            sequence_chunk_windows("ABCDEFGHIJ", 4, max_chunks=2),
            ["ABCD", "GHIJ"],
        )
        artifacts, timing = embed_family_pooled_and_projected_summaries(
            _FakeEmbeddingModel(),
            _FakeTokenizer(),
            ["ACDEACDE"],
            np.eye(2, dtype=np.float32),
            torch.device("cpu"),
            token_budget=10,
            max_batch_size=4,
            expected_dimension=2,
            max_residues_per_chunk=2,
            max_chunks_per_sequence=2,
        )
        np.testing.assert_array_equal(artifacts["lengths"], [8])
        np.testing.assert_array_equal(artifacts["embedded_lengths"], [4])
        self.assertEqual(timing["model_chunks"], 2)
        self.assertEqual(timing["residue_tokens"], 4)

    def test_embedding_hidden_state_supports_attribute_logits_and_tuple(self):
        output = type(
            "Output",
            (),
            {"last_hidden_state": torch.ones((1, 2, 3))},
        )()
        self.assertEqual(_embedding_hidden_state(output).shape, (1, 2, 3))
        logits_output = type(
            "Output",
            (),
            {"last_hidden_state": None, "logits": torch.ones((1, 2, 4))},
        )()
        self.assertEqual(_embedding_hidden_state(logits_output).shape, (1, 2, 4))
        self.assertEqual(
            _embedding_hidden_state((torch.ones((2, 3, 4)),)).shape,
            (2, 3, 4),
        )
        with self.assertRaisesRegex(TypeError, "embedding hidden state"):
            _embedding_hidden_state(object())

    def test_configure_for_embedding_replaces_only_linear_decoder(self):
        model = torch.nn.Module()
        model.decoder = torch.nn.Linear(3, 2)
        model.transformer_encoder = torch.nn.ModuleList()
        patched = configure_for_embedding(model, torch.device("cpu"))
        self.assertIsInstance(model.decoder, torch.nn.Identity)
        self.assertTrue(patched)
        with self.assertRaisesRegex(TypeError, "linear layer"):
            configure_for_embedding(model, torch.device("cpu"))

    def test_portable_swiglu_uses_packed_xformers_parameter_names(self):
        module = SwiGLU(2, 3, 2, bias=False)
        self.assertEqual(
            set(module.state_dict()),
            {"w12.weight", "w3.weight"},
        )
        with torch.no_grad():
            module.w12.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [1.0, 1.0],
                        [2.0, 0.0],
                        [0.0, 3.0],
                        [1.0, -1.0],
                    ]
                )
            )
            module.w3.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                    ]
                )
            )
        inputs = torch.tensor([[2.0, 1.0]])
        gate = torch.tensor([[2.0, 1.0, 3.0]])
        value = torch.tensor([[4.0, 3.0, 1.0]])
        expected = torch.nn.functional.silu(gate) * value
        torch.testing.assert_close(module(inputs), expected[:, :2])

    def test_non_cuda_compat_installs_only_when_xformers_is_missing(self):
        installed = install_non_cuda_xformers_compat(torch.device("cpu"))
        self.assertIn(installed, {True, False})
        import xformers.ops

        self.assertTrue(hasattr(xformers.ops, "SwiGLU"))

    def test_dtype_mapping_is_explicit(self):
        self.assertEqual(torch_dtype("bfloat16"), torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "Unknown dtype"):
            torch_dtype("automatic")


if __name__ == "__main__":
    unittest.main()
