"""Verify the SM100 two-repair clock encoding and its per-call routed metric."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sm100"))
from glm53_peak_repair import routed_balance, unpack_repairs


class TestPeakRepair(unittest.TestCase):
    def test_decode(self):
        c = np.zeros((4, 21), dtype=np.int64)
        first = np.array([0, 9, 1, 402])
        tag = np.array([0, 0, 1, 403])
        c[:, 19] = (1 << 52) | (tag << 42) | (first << 32) | 11832
        np.testing.assert_array_equal(unpack_repairs(c), np.column_stack([first, tag]))
        np.testing.assert_array_equal(c[:, 19], np.full(4, 11832))
        for malformed in [11832, (1 << 52) | (1 << 42), (1 << 52) | (7 << 42) | (8 << 32)]:
            c[0, 19] = malformed
            with self.assertRaises(ValueError):
                unpack_repairs(c[0])

    def test_routed_excess_averages_each_call(self):
        c = np.full((1000, 75, 8), 1000)
        c[:500, :, -1] = 2000
        c[500:] = 5000
        row = routed_balance(c)
        self.assertAlmostEqual(row["routed_peak_rank_us"], 3.5)
        self.assertAlmostEqual(row["routed_mean_call_excess_pct"], 50 * (2 / 1.125 - 1))


if __name__ == "__main__":
    unittest.main()
