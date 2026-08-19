import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from analysis.deepsets_model import (
    DeepSetsConfig,
    FamilyDeepSets,
    TrainingConfig,
    family_loss,
    load_deepsets_checkpoint,
)


class FamilyDeepSetsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = FamilyDeepSets(
            DeepSetsConfig(
                input_dim=5,
                hidden_dim=16,
                set_dim=12,
                context_dim=10,
                dropout=0.0,
                contextual=True,
            )
        ).eval()
        self.features = torch.randn(7, 5)

    def test_predictions_are_positive_and_normalized(self):
        with torch.inference_mode():
            output = self.model(self.features)
        self.assertTrue(torch.all(output["weight"] > 0))
        self.assertAlmostEqual(float(output["weight"].sum()), 7.0, places=5)
        self.assertTrue(torch.isfinite(output["neff"]))

    def test_permutation_equivariance(self):
        permutation = torch.tensor([3, 0, 6, 1, 5, 2, 4])
        with torch.inference_mode():
            original = self.model(self.features)
            permuted = self.model(self.features[permutation])
        np.testing.assert_allclose(
            permuted["weight"].numpy(),
            original["weight"].numpy()[permutation],
            atol=1e-6,
        )
        self.assertAlmostEqual(
            float(permuted["temperature"]),
            float(original["temperature"]),
            places=6,
        )

    def test_multitask_loss_is_finite_with_zero_targets(self):
        output = self.model(self.features)
        target = torch.tensor([0.0, 0.4, 0.6, 0.8, 1.0, 1.4, 2.8])
        loss, components = family_loss(
            output,
            target,
            TrainingConfig(pairs_per_family=32),
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(np.isfinite(value) for value in components.values()))

    def test_checkpoint_round_trip_preserves_predictions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(
                {
                    "state_dict": self.model.state_dict(),
                    "model_config": asdict(self.model.config),
                    "training_config": asdict(TrainingConfig()),
                    "feature_mean": np.zeros(5, dtype=np.float32),
                    "feature_scale": np.ones(5, dtype=np.float32),
                    "best_epoch": 1,
                },
                path,
            )
            loaded, mean, scale, checkpoint = load_deepsets_checkpoint(path)
            with torch.inference_mode():
                expected = self.model(self.features)["weight"]
                observed = loaded(self.features)["weight"]
            torch.testing.assert_close(observed, expected)
            np.testing.assert_array_equal(mean, np.zeros(5))
            np.testing.assert_array_equal(scale, np.ones(5))
            self.assertEqual(checkpoint["best_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
