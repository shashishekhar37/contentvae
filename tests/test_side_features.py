"""Tests for the extra item-feature blocks."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from side_features import _parse_ml100k_item, l2_rows, stack_side


class TestSideFeatures(unittest.TestCase):
    def test_ml100k_parser_reads_genres_and_year(self):
        flags = ["0"] * 19
        flags[1] = "1"
        flags[2] = "1"
        line = "17|Toy Story (1995)|01-Jan-1995||http://x|" + "|".join(flags) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "u.item")
            with open(path, "w", encoding="latin-1") as handle:
                handle.write(line)
            table = _parse_ml100k_item(path)
        vec = table["17"]
        self.assertEqual(vec.shape, (20,))
        self.assertEqual(float(vec[1]), 1.0)
        self.assertEqual(float(vec[2]), 1.0)
        self.assertAlmostEqual(float(vec[-1]), (1995 - 1920) / 100.0)

    def test_stack_and_l2_keep_blocks_separate(self):
        side = stack_side(["a", "b"], {"a": np.array([3.0, 4.0], dtype=np.float32)})
        matrix, matched = side
        self.assertEqual(matched, 1)
        self.assertEqual(float(matrix[1].sum()), 0.0)
        blocks = np.concatenate(
            [l2_rows(np.array([[3.0, 4.0]], dtype=np.float32)), l2_rows(matrix[:1])],
            axis=1,
        )
        self.assertAlmostEqual(float(np.linalg.norm(blocks[0, :2])), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(blocks[0, 2:])), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
