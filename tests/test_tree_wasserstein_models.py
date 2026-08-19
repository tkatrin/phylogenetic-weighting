import unittest

import numpy as np
import pandas as pd
import torch

from analysis.phylo_local import prepare_tree
from analysis.phylogenetic_weight_metrics import tree_wasserstein
from analysis.tree_wasserstein_models import (
    AdaptiveKernelConfig,
    AdaptiveKernelWeighting,
    FamilyKernelStore,
    MultiScaleAdaptiveWeighting,
    MultiScaleKernelConfig,
    RobustBalancingObjective,
    TREE_OBJECTIVES,
    build_tree_geometry,
    build_tree_geometries,
    tree_objective_loss,
    robust_balancing_loss,
    tree_wasserstein_tensor,
)


class TreeWassersteinModelsTest(unittest.TestCase):
    def setUp(self):
        self.newick = "((a:1,b:1):2,c:3);"
        self.names = ["a", "b", "c"]
        self.target = np.asarray([2.0, 1.0, 0.5], dtype=np.float32)
        self.geometry = build_tree_geometry(
            self.newick,
            self.names,
            self.target,
        )

    def test_tensor_tree_wasserstein_matches_evaluation_metric(self):
        prediction = np.asarray([0.5, 1.0, 2.0], dtype=np.float32)
        probability = torch.from_numpy(prediction / prediction.sum())
        raw, normalized = tree_wasserstein_tensor(
            probability,
            self.geometry,
            torch.device("cpu"),
        )
        expected = tree_wasserstein(
            tree=prepare_tree(self.newick, "midpoint"),
            names=self.names,
            target_weights=self.target,
            predicted_weights=prediction,
        )
        self.assertAlmostEqual(float(raw), expected["tree_wasserstein"], places=6)
        self.assertAlmostEqual(
            float(normalized),
            expected["normalized_tree_wasserstein"],
            places=6,
        )

    def test_adaptive_kernel_is_permutation_equivariant(self):
        torch.manual_seed(7)
        model = AdaptiveKernelWeighting(
            AdaptiveKernelConfig(input_dim=5, dropout=0.0)
        ).eval()
        features = torch.randn(4, 5)
        latent = torch.randn(4, 3)
        latent = torch.nn.functional.normalize(latent, dim=1)
        distances = (1.0 - latent @ latent.T).clamp(0.0, 2.0)
        statistics = torch.tensor([0.1, 0.2, 0.4, 0.6, 0.8, 0.4, 0.2, 1.6])
        original = model(features, distances, statistics)["weight"]
        permutation = torch.tensor([2, 0, 3, 1])
        permuted = model(
            features[permutation],
            distances[permutation][:, permutation],
            statistics,
        )["weight"]
        torch.testing.assert_close(permuted, original[permutation])
        self.assertAlmostEqual(float(original.sum().detach()), 4.0, places=5)

    def test_tree_objective_has_finite_gradients(self):
        model = AdaptiveKernelWeighting(
            AdaptiveKernelConfig(input_dim=4, dropout=0.0)
        )
        features = torch.randn(3, 4)
        distances = torch.asarray(
            [[0.0, 0.2, 0.8], [0.2, 0.0, 0.7], [0.8, 0.7, 0.0]]
        )
        statistics = torch.tensor([0.1, 0.2, 0.4, 0.6, 0.8, 0.4, 0.2, 1.4])
        output = model(features, distances, statistics)
        loss, components = tree_objective_loss(
            output,
            self.geometry,
            TREE_OBJECTIVES[1],
            torch.device("cpu"),
        )
        loss.backward()
        self.assertTrue(np.isfinite(list(components.values())).all())
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))

    def test_multiscale_kernel_is_normalized_and_permutation_equivariant(self):
        torch.manual_seed(11)
        model = MultiScaleAdaptiveWeighting(
            MultiScaleKernelConfig(input_dim=5, dropout=0.0)
        ).eval()
        features = torch.randn(4, 5)
        latent = torch.nn.functional.normalize(torch.randn(4, 3), dim=1)
        distances = (1.0 - latent @ latent.T).clamp(0.0, 2.0)
        statistics = torch.tensor([0.1, 0.2, 0.4, 0.6, 0.8, 0.4, 0.2, 1.6])
        original = model(features, distances, statistics)["weight"]
        permutation = torch.tensor([2, 0, 3, 1])
        permuted = model(
            features[permutation],
            distances[permutation][:, permutation],
            statistics,
        )["weight"]
        torch.testing.assert_close(permuted, original[permutation])
        self.assertAlmostEqual(float(original.sum().detach()), 4.0, places=5)
        self.assertTrue((original > 0).all())

    def test_robust_balancing_loss_has_finite_gradients(self):
        model = MultiScaleAdaptiveWeighting(
            MultiScaleKernelConfig(input_dim=4, dropout=0.0)
        )
        features = torch.randn(3, 4)
        distances = torch.asarray(
            [[0.0, 0.2, 0.8], [0.2, 0.0, 0.7], [0.8, 0.7, 0.0]]
        )
        statistics = torch.tensor([0.1, 0.2, 0.4, 0.6, 0.8, 0.4, 0.2, 1.4])
        output = model(features, distances, statistics)
        loss, components = robust_balancing_loss(
            output,
            self.geometry,
            RobustBalancingObjective(),
            torch.device("cpu"),
        )
        loss.backward()
        self.assertTrue(np.isfinite(list(components.values())).all())
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(value).all() for value in gradients))

    def test_kernel_store_produces_symmetric_distances(self):
        rows = pd.DataFrame(
            {
                "FAM": ["A", "A", "A"],
                "sequence": self.names,
            }
        )
        latent = np.asarray(
            [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
            dtype=np.float32,
        )
        store = FamilyKernelStore(rows, latent)
        distances, statistics = store.tensors("A", torch.device("cpu"))
        torch.testing.assert_close(distances, distances.T)
        torch.testing.assert_close(torch.diag(distances), torch.zeros(3))
        self.assertEqual(tuple(statistics.shape), (8,))

    def test_geometry_collection_accepts_explicit_as_is_rooting(self):
        rows = pd.DataFrame(
            {
                "FAM": ["A", "A", "A"],
                "sequence": self.names,
                "phylo_weight": self.target,
            }
        )
        geometries = build_tree_geometries(
            rows,
            {"A": {"APH": self.newick}},
            rooting="as_is",
        )
        self.assertEqual(set(geometries), {"A"})
        np.testing.assert_allclose(geometries["A"].target_weights, self.target)


if __name__ == "__main__":
    unittest.main()
