from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import TrainingConfig
from analysis.set_architectures import (
    ArchitectureSpec,
    build_architecture,
    load_architecture_checkpoint,
    model_parameter_count,
    save_architecture_checkpoint,
)
from analysis.summarize_sa_architectures import (
    assemble_selected_evaluation,
    choose_architecture_on_inner,
)


class SetArchitectureTests(unittest.TestCase):
    def _specs(self) -> list[ArchitectureSpec]:
        return [
            ArchitectureSpec(
                method_name="context",
                kind="contextual_deepsets",
                hidden_dim=16,
                set_dim=12,
                context_dim=12,
                dropout=0.0,
            ),
            ArchitectureSpec(
                method_name="gated",
                kind="gated_deepsets",
                hidden_dim=16,
                set_dim=12,
                context_dim=12,
                dropout=0.0,
            ),
            ArchitectureSpec(
                method_name="attention",
                kind="induced_attention",
                hidden_dim=16,
                set_dim=12,
                context_dim=12,
                dropout=0.0,
                attention_heads=3,
                attention_slots=4,
            ),
        ]

    def test_outputs_are_normalized_and_permutation_equivariant(self) -> None:
        torch.manual_seed(3)
        features = torch.randn(7, 10)
        permutation = torch.tensor([3, 0, 6, 2, 5, 1, 4])
        inverse = torch.argsort(permutation)
        for spec in self._specs():
            model = build_architecture(10, spec).eval()
            first = model(features)
            second = model(features[permutation])
            self.assertAlmostEqual(
                float(first["weight"].sum().detach()),
                7.0,
                places=5,
            )
            self.assertTrue(torch.isfinite(first["weight"]).all())
            self.assertTrue((first["weight"] > 0).all())
            torch.testing.assert_close(
                first["weight"],
                second["weight"][inverse],
                atol=1e-5,
                rtol=1e-5,
            )

    def test_architectures_support_gradients(self) -> None:
        features = torch.randn(5, 10)
        for spec in self._specs():
            model = build_architecture(10, spec)
            loss = model(features)["weight"].square().sum()
            loss.backward()
            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.requires_grad
            ]
            self.assertTrue(any(gradient is not None for gradient in gradients))
            self.assertGreater(model_parameter_count(model), 0)

    def test_checkpoint_round_trip(self) -> None:
        spec = self._specs()[2]
        model = build_architecture(10, spec).eval()
        features = torch.randn(6, 10)
        expected = model(features)["weight"].detach()
        result = {"model": model}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            save_architecture_checkpoint(
                path,
                result,
                spec,
                TrainingConfig(max_epochs=2),
                np.zeros(10, dtype=np.float32),
                np.ones(10, dtype=np.float32),
                selected_epochs=2,
                outer_fold=0,
            )
            loaded, mean, scale, checkpoint = (
                load_architecture_checkpoint(path)
            )
            actual = loaded(features)["weight"].detach()
            torch.testing.assert_close(expected, actual)
            np.testing.assert_array_equal(mean, np.zeros(10))
            np.testing.assert_array_equal(scale, np.ones(10))
            self.assertFalse(
                checkpoint["teacher_required_at_inference"]
            )

    def test_attention_dimension_validation(self) -> None:
        spec = ArchitectureSpec(
            method_name="bad",
            kind="induced_attention",
            set_dim=10,
            attention_heads=3,
        )
        with self.assertRaises(ValueError):
            build_architecture(4, spec)

    def test_architecture_choice_uses_inner_scores(self) -> None:
        architecture = pd.DataFrame(
            {
                "outer_fold": [0, 0, 1, 1],
                "method_name": ["a", "b", "a", "b"],
                "selected_epochs": [2, 3, 4, 5],
                "inner_validation_spearman": [0.7, 0.6, 0.5, 0.8],
            }
        )
        independent = pd.DataFrame(
            {
                "outer_fold": [0, 1],
                "method_name": [
                    "sa_amplify_120m_student_pca_control",
                    "sa_amplify_120m_student_pca_control",
                ],
                "selected_epochs": [1, 1],
                "inner_validation_spearman": [0.65, 0.55],
            }
        )
        choices = choose_architecture_on_inner(
            architecture,
            independent,
        )
        self.assertEqual(
            choices["selected_method_name"].tolist(),
            ["a", "b"],
        )

        evaluation = pd.DataFrame(
            {
                "outer_fold": [0, 0, 1, 1],
                "FAM": ["F0", "F0", "F1", "F1"],
                "method_name": ["a", "b", "a", "b"],
                "spearman": [0.1, 0.2, 0.3, 0.4],
            }
        )
        selected = assemble_selected_evaluation(evaluation, choices)
        self.assertEqual(selected["spearman"].tolist(), [0.1, 0.4])
        self.assertEqual(
            selected["selected_architecture"].tolist(),
            ["a", "b"],
        )


if __name__ == "__main__":
    unittest.main()
