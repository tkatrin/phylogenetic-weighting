from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from analysis.evaluate_panther_fresh_holdout import (
    load_frozen_clustering_config,
    parse_args,
    validate_fresh_holdout,
)


class PantherFinalEvaluationTests(unittest.TestCase):
    def _frames(self):
        manifest = pd.DataFrame(
            {
                "FAM": ["fresh_a", "fresh_b"],
                "ANO": [3, 5],
                "sampling_rank": [1047, 1048],
                "exact_sequence_overlap_count": [0, 0],
            }
        )
        split = pd.DataFrame(
            {"FAM": ["fresh_a", "fresh_b"], "split": ["test", "test"]}
        )
        return manifest, split

    def test_fresh_holdout_accepts_only_unseen_test_families(self):
        manifest, split = self._frames()
        validate_fresh_holdout(
            manifest,
            split,
            expected_families=2,
            minimum_sampling_rank=1047,
        )

    def test_fresh_holdout_rejects_old_rank_or_exact_sequence(self):
        manifest, split = self._frames()
        manifest.loc[0, "sampling_rank"] = 1046
        with self.assertRaises(AssertionError):
            validate_fresh_holdout(
                manifest,
                split,
                expected_families=2,
                minimum_sampling_rank=1047,
            )
        manifest.loc[0, "sampling_rank"] = 1047
        manifest.loc[0, "exact_sequence_overlap_count"] = 1
        with self.assertRaises(AssertionError):
            validate_fresh_holdout(
                manifest,
                split,
                expected_families=2,
                minimum_sampling_rank=1047,
            )

    def test_clustering_config_is_loaded_without_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "protocol.json"
            path.write_text(
                json.dumps(
                    {
                        "panther_selected_clustering": {
                            "config_id": "frozen",
                            "identity_mode": "gap_ignored",
                            "weighting_mode": "similarity_adjusted",
                            "threshold": 0.55,
                            "power": 0.75,
                        }
                    }
                )
            )
            config = load_frozen_clustering_config(path)
            self.assertEqual(config["config_id"], "frozen")
            self.assertEqual(config["threshold"], 0.55)

    def test_primary_metric_description_is_explicitly_configurable(self):
        required = [
            "--dataset-dir", "dataset",
            "--embedding-root", "embeddings",
            "--checkpoint-root", "checkpoints",
            "--classical-protocol-path", "classical.json",
            "--output-dir", "results",
            "--primary-metric-description", "tail error; Z2 is a constraint",
        ]
        with patch.object(sys, "argv", ["evaluate"] + required):
            args = parse_args()
        self.assertEqual(
            args.primary_metric_description,
            "tail error; Z2 is a constraint",
        )


if __name__ == "__main__":
    unittest.main()
