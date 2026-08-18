import ast
import json
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/research/notebook23c6780c64-7-gsc-corrected.ipynb"


class MockNode:
    def __init__(self, name="", dist=0.0, children=None):
        self.name = name
        self.dist = dist
        self.children = list(children or [])
        self.parent = None
        for child in self.children:
            child.parent = self

    def is_leaf(self):
        return not self.children

    def is_root(self):
        return self.parent is None

    def get_leaves(self):
        if self.is_leaf():
            return [self]
        return [
            leaf
            for child in self.children
            for leaf in child.get_leaves()
        ]

    def iter_leaves(self):
        return iter(self.get_leaves())

    def traverse(self, strategy):
        if strategy != "postorder":
            raise ValueError(strategy)
        for child in self.children:
            yield from child.traverse(strategy)
        yield self


def load_notebook():
    with NOTEBOOK.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_gsc_functions():
    notebook = load_notebook()
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    tree = ast.parse(source)
    wanted = {
        "_normalize_weight_dict",
        "_gsc94_raw_from_tree",
    }
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    if {node.name for node in definitions} != wanted:
        raise AssertionError("Could not find the GSC helper functions")
    module = ast.Module(body=definitions, type_ignores=[])
    namespace = {"np": np}
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    return namespace


class CorrectedNotebookTest(unittest.TestCase):
    def test_notebook_is_clean_and_uses_strict_protocol(self):
        notebook = load_notebook()
        code_cells = [
            cell for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        ]
        self.assertTrue(all(cell["execution_count"] is None for cell in code_cells))
        self.assertTrue(all(not cell["outputs"] for cell in code_cells))

        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
        )
        self.assertIn('PRIMARY_TARGET = "gsc94_midpoint"', source)
        self.assertIn('MODEL_KEYS_TO_RUN = ["esmc_300m"]', source)
        self.assertIn("pca.fit_transform(train_scaled)", source)
        self.assertIn("pca.transform(eval_scaled)", source)
        self.assertIn("selected on validation", source)
        self.assertNotIn("train_valid =", source)

    def test_gsc_terminal_branch_initialization(self):
        namespace = load_gsc_functions()
        raw = namespace["_gsc94_raw_from_tree"](
            MockNode(children=[
                MockNode("A", 1.0),
                MockNode("B", 2.0),
            ])
        )
        self.assertEqual(raw, {"A": 1.0, "B": 2.0})

    def test_gsc_internal_branch_is_shared_proportionally(self):
        namespace = load_gsc_functions()
        tree = MockNode(children=[
            MockNode(
                dist=2.0,
                children=[
                    MockNode("A", 1.0),
                    MockNode("B", 1.0),
                ],
            ),
            MockNode("C", 1.0),
        ])
        raw = namespace["_gsc94_raw_from_tree"](tree)
        self.assertEqual(raw, {"A": 2.0, "B": 2.0, "C": 1.0})
        self.assertAlmostEqual(sum(raw.values()), 5.0)

        normalized = namespace["_normalize_weight_dict"](raw, 3)
        np.testing.assert_allclose(
            [normalized["A"], normalized["B"], normalized["C"]],
            [1.2, 1.2, 0.6],
        )

    def test_gsc_zero_descendant_weights_use_equal_fallback(self):
        namespace = load_gsc_functions()
        tree = MockNode(children=[
            MockNode(
                dist=2.0,
                children=[
                    MockNode("A", 0.0),
                    MockNode("B", 0.0),
                ],
            ),
            MockNode("C", 1.0),
        ])
        raw = namespace["_gsc94_raw_from_tree"](tree)
        self.assertEqual(raw, {"A": 1.0, "B": 1.0, "C": 1.0})


if __name__ == "__main__":
    unittest.main()
