import unittest

import numpy as np
import torch

from analysis.analyze_gsc_hierarchy_signals import gsc_hierarchy_components
from analysis.multiscale_hierarchy_models import (
    MultiscaleHierarchyConfig,
    MultiscaleHierarchyWeighting,
)


class MultiscaleHierarchyModelTests(unittest.TestCase):
    def _inputs(self):
        torch.manual_seed(7)
        features = torch.randn(7, 9)
        latent = torch.randn(7, 5)
        latent = latent / latent.norm(dim=1, keepdim=True)
        distances = (1.0 - latent @ latent.T).clamp(0.0, 2.0)
        distances.fill_diagonal_(0.0)
        off_diagonal = distances[
            torch.triu_indices(7, 7, offset=1).unbind()
        ].numpy()
        statistics = torch.tensor(
            np.concatenate(
                [
                    np.quantile(off_diagonal, [0.10, 0.25, 0.50, 0.75, 0.90]),
                    [off_diagonal.mean(), off_diagonal.std(), np.log1p(7)],
                ]
            ),
            dtype=torch.float32,
        )
        return features, distances, statistics

    def test_weights_are_positive_and_normalized(self):
        features, distances, statistics = self._inputs()
        model = MultiscaleHierarchyWeighting(
            MultiscaleHierarchyConfig(input_dim=features.shape[1])
        ).eval()
        output = model(features, distances, statistics)
        self.assertTrue(torch.all(output["weight"] > 0))
        self.assertAlmostEqual(
            float(output["weight"].sum().detach()), 7.0, places=5
        )
        fractions = output["terminal_mass_fraction"] + sum(
            output[f"scale_{index}_fraction"] for index in range(5)
        )
        self.assertAlmostEqual(float(fractions.detach()), 1.0, places=5)

    def test_permutation_equivariance(self):
        features, distances, statistics = self._inputs()
        model = MultiscaleHierarchyWeighting(
            MultiscaleHierarchyConfig(input_dim=features.shape[1])
        ).eval()
        permutation = torch.tensor([4, 0, 6, 2, 1, 5, 3])
        inverse = torch.argsort(permutation)
        original = model(features, distances, statistics)["weight"]
        permuted = model(
            features[permutation],
            distances[permutation][:, permutation],
            statistics,
        )["weight"]
        torch.testing.assert_close(original, permuted[inverse])

    def test_symmetric_family_has_uniform_weights(self):
        features = torch.zeros(6, 9)
        distances = torch.ones(6, 6) * 0.4
        distances.fill_diagonal_(0.0)
        statistics = torch.tensor(
            [0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.0, np.log1p(6)],
            dtype=torch.float32,
        )
        model = MultiscaleHierarchyWeighting(
            MultiscaleHierarchyConfig(input_dim=9)
        ).eval()
        output = model(features, distances, statistics)
        torch.testing.assert_close(output["weight"], torch.ones(6))

    def test_gradients_are_finite(self):
        features, distances, statistics = self._inputs()
        model = MultiscaleHierarchyWeighting(
            MultiscaleHierarchyConfig(input_dim=features.shape[1])
        )
        output = model(features, distances, statistics)
        loss = output["weight"].square().mean() + output["neff"] * 0.01
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))

    def test_gsc_component_decomposition_is_exact(self):
        components = gsc_hierarchy_components(
            "((A:1,B:1):2,(C:1,D:1):2);",
            ["A", "B", "C", "D"],
            total=4,
        )
        np.testing.assert_allclose(components["reconstructed_weight"], 1.0)
        self.assertAlmostEqual(
            float(
                components[
                    [
                        "terminal",
                        "internal_2",
                        "internal_3_4",
                        "internal_5_16",
                        "internal_17_64",
                        "internal_65_plus",
                    ]
                ].to_numpy().sum()
            ),
            4.0,
        )


if __name__ == "__main__":
    unittest.main()
