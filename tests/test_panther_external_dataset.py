from __future__ import annotations

import unittest

import pandas as pd
import numpy as np
from ete3 import Tree

from analysis.panther_external_dataset import (
    frozen_catalog_order,
    panther_raw_sequence,
    panther_tree_alignment,
    parse_panther_family,
    stratified_family_split,
)
from analysis.train_panther_adaptive_final import validate_development_split
from analysis.run_panther_external_study import (
    batch_phylogenetic_z2,
    pandit_frozen_clustering_prediction,
)
from analysis.phylogenetic_weight_metrics import phylogenetic_zp
from analysis.run_panther_sa_embeddings import sanitize_amplify_sequence


def _tree_payload():
    return {
        "search": {
            "tree_topology": {
                "annotation_node": {
                    "persistent_id": "PTNROOT",
                    "tree_node_type": "ROOT",
                    "branch_length": 0,
                    "children": {
                        "annotation_node": [
                            {
                                "persistent_id": "PTN1",
                                "tree_node_type": "LEAF",
                                "branch_length": 0.25,
                            },
                            {
                                "persistent_id": "PTNI",
                                "tree_node_type": "INTERNAL",
                                "branch_length": 0.5,
                                "children": {
                                    "annotation_node": [
                                        {
                                            "persistent_id": "PTN2",
                                            "tree_node_type": "LEAF",
                                            "branch_length": 0.1,
                                        },
                                        {
                                            "persistent_id": "PTN3",
                                            "tree_node_type": "LEAF",
                                            "branch_length": 0.2,
                                        },
                                    ]
                                },
                            },
                        ]
                    },
                }
            }
        }
    }


def _msa_payload():
    return {
        "search": {
            "MSA_list": {
                "sequence_info": [
                    {"persistent_id": "PTNROOT", "sequence": "Aac.-D"},
                    {"persistent_id": "PTN1", "sequence": "AAc.-D"},
                    {"persistent_id": "PTNI", "sequence": "Aac.-D"},
                    {"persistent_id": "PTN2", "sequence": "A-Cx.D"},
                    {"persistent_id": "PTN3", "sequence": "ATC--D"},
                ]
            }
        }
    }


class PantherExternalDatasetTests(unittest.TestCase):
    def test_frozen_catalog_continuation_is_disjoint_and_reproducible(self):
        first = frozen_catalog_order(100, seed=17)
        second = frozen_catalog_order(100, seed=17)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(set(first[:40]) & set(first[40:60]))

    def test_panther_development_split_rejects_disclosed_test(self):
        valid = pd.DataFrame(
            {
                "FAM": ["a", "b", "c"],
                "split": ["train", "train", "validation"],
            }
        )
        validate_development_split(valid, expected_train=2, expected_validation=1)
        invalid = pd.concat(
            [valid, pd.DataFrame({"FAM": ["d"], "split": ["test"]})],
            ignore_index=True,
        )
        with self.assertRaises(AssertionError):
            validate_development_split(
                invalid, expected_train=2, expected_validation=1
            )
    def test_alignment_and_raw_sequence_policies(self):
        self.assertEqual(panther_tree_alignment("AAc.-D"), "AA---D")
        self.assertEqual(panther_raw_sequence("AAc.-D"), "AACD")

    def test_parse_family_keeps_only_tree_leaves(self):
        family = parse_panther_family(
            "PTHRTEST", "test", _tree_payload(), _msa_payload()
        )
        self.assertEqual(list(family["ASQ"]), ["PTN1", "PTN2", "PTN3"])
        self.assertEqual(family["ASQ"]["PTN1"], "AA---D")
        self.assertEqual(family["RAW"]["PTN2"], "ACXD")
        self.assertEqual(family["ancestral_msa_records"], 2)
        tree = Tree(family["APH"], format=1)
        self.assertAlmostEqual(sum(node.dist for node in tree.iter_descendants()), 1.05)

    def test_family_split_is_grouped_complete_and_reproducible(self):
        manifest = pd.DataFrame(
            {"FAM": [f"F{i:03d}" for i in range(100)], "ANO": range(2, 102)}
        )
        first = stratified_family_split(manifest, seed=17)
        second = stratified_family_split(manifest, seed=17)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(set(first["FAM"]), set(manifest["FAM"]))
        self.assertEqual(first["FAM"].nunique(), len(first))
        counts = first["split"].value_counts()
        self.assertEqual(counts.to_dict(), {"train": 60, "validation": 20, "test": 20})

    def test_frozen_clustering_prediction_is_positive_and_normalized(self):
        identity = pd.DataFrame(
            [[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]]
        ).to_numpy()
        prediction = pandit_frozen_clustering_prediction(identity)
        self.assertTrue((prediction > 0).all())
        self.assertAlmostEqual(prediction.sum(), 3.0)
        self.assertGreater(prediction[2], prediction[0])

    def test_amplify_sequence_sanitization_is_explicit(self):
        sequence, replacements = sanitize_amplify_sequence("AcD-*?")
        self.assertEqual(sequence, "ACDXXX")
        self.assertEqual(replacements, 3)

    def test_batch_z2_matches_single_prediction_metric(self):
        tree = Tree("(A:1,(B:0.5,C:0.5):0.5);", format=1)
        names = ["A", "B", "C"]
        target = np.asarray([0.5, 1.0, 1.5])
        predictions = np.asarray([[1.0, 1.0, 1.0], [0.2, 0.8, 2.0]])
        observed = batch_phylogenetic_z2(tree, names, target, predictions)
        expected = np.asarray(
            [
                phylogenetic_zp(tree, names, target, prediction, p=2)
                for prediction in predictions
            ]
        )
        np.testing.assert_allclose(observed, expected)


if __name__ == "__main__":
    unittest.main()
