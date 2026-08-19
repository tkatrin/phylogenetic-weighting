import unittest

import pandas as pd

from analysis.summarize_amplify_comparison import _assert_identical_folds


class AmplifySummaryTest(unittest.TestCase):
    def test_identical_fold_check_detects_changed_roles(self):
        reference = pd.DataFrame(
            {
                "outer_fold": [0, 0],
                "FAM": ["F1", "F2"],
                "role": ["outer_test", "outer_train"],
                "size_bin": [0, 1],
            }
        )
        _assert_identical_folds(reference, reference.copy())
        changed = reference.copy()
        changed.loc[1, "role"] = "outer_test"
        with self.assertRaises(AssertionError):
            _assert_identical_folds(reference, changed)


if __name__ == "__main__":
    unittest.main()
