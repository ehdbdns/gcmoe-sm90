"""Check the residual whole-block move against physical quota edits."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sm90"))
from live_headroom import clock_metrics, costs, placement_headroom


class TestHeadroom(unittest.TestCase):
    def test_whole_move_and_tied_peaks(self):
        m = 32
        layout = np.arange(392).reshape(8, 49).copy()
        layout[:, :48] = np.arange(384).reshape(8, 48)
        layout[:, 48] = [0, 0, 0, 48, 48, 96, 96, 96]
        rng = np.random.default_rng(912)
        q = rng.integers(0, 70, size=(30, 8, 49), dtype=np.int32)
        q[:, :, 48] = 0
        q[:, 0, 0] = 65  # donor has a tail, a full move is also legal
        q[0] = 0
        q[0, 0, 0] = q[0, 1, 0] = 65
        got = placement_headroom(q, layout, m, True)
        for row, expected, floor in zip(q, got["available_one_move_gain"], got["placement_lower_price"]):
            price = costs(row, m)[3]
            best = price.max()
            for expert in (0, 48, 96):
                slots = [int(np.where(x == expert)[0][0]) if expert in x else -1 for x in layout]
                for r, src in enumerate(slots):
                    if src < 0:
                        continue
                    for dest, ds in enumerate(slots):
                        if ds < 0 or dest == r:
                            continue
                        for amount in (m, row[r, src] % m):
                            if amount <= 0 or amount > row[r, src]:
                                continue
                            candidate = row.copy()
                            candidate[r, src] -= amount
                            candidate[dest, ds] += amount
                            new = costs(candidate, m)[3]
                            if (new[dest] - (m+27))*8 <= price.sum():
                                best = min(best, new.max())
            self.assertEqual(expected, price.max()-best)
            self.assertGreaterEqual(best, floor)
        self.assertEqual(got["available_one_move_gain"][0], 0)
        self.assertTrue(got["calls_with_move"].any())

    def test_second_move_clock_encoding(self):
        q = np.full((3, 8, 56), 32, np.int32)
        c = np.zeros((3, 8, 6), np.int64)
        c[..., :4] = [1, 2, 4, 10]
        ready = np.zeros_like(c)
        ready[..., :3] = [5, 6, 7]
        final = costs(q, 64)[3].max(1)
        # No search, a search below threshold, and a gain exactly at the threshold.
        ready[..., 3] = np.array([13, (1 << 32) | 13, (8 << 32) | 13])[:, None]
        ready[..., 5] = (final + [13, 13, 20])[:, None]
        values, _ = clock_metrics(c, q, 64, ready, 7)
        np.testing.assert_array_equal(values["second_scanned"], [False, True, True])
        np.testing.assert_array_equal(values["second_gain"], [0, 0, 7])
        np.testing.assert_array_equal(values["repair_gain"], [13, 13, 13])
        with self.assertRaises(ValueError):
            clock_metrics(c, q, 64, ready)
        ready[2, :, 3] -= 1 << 32
        ready[2, :, 5] -= 1
        with self.assertRaises(ValueError):
            clock_metrics(c, q, 64, ready, 7)

    def test_clocks_use_local_intervals(self):
        c = np.zeros((2, 8, 6), dtype=np.int64)
        c[..., 0] = 1_000_000 + np.arange(8)*100_000
        q = np.full((2, 8, 56), 32, np.int32)
        g = c[..., 0]
        c[..., 1] = g + 100
        c[..., 2] = g + 510 + 100*np.arange(8)
        c[..., 3] = g + 2200 - 100*np.arange(8)
        ready = np.zeros_like(c)
        ready[..., 0] = c[..., 2] + 1
        ready[..., 1] = c[..., 2] + 2
        ready[..., 2] = c[..., 2] + 260
        ready[..., 3] = 7
        ready[..., 5] = costs(q, 32)[3].max(1)[:, None]+7
        metrics, _ = clock_metrics(c, q, 32, ready)
        np.testing.assert_allclose(metrics["routed_gap_us"], 0.35)
        np.testing.assert_allclose(metrics["graph_slow_ready_wait_us"], 0.258)
        self.assertFalse(metrics["graph_slow_is_routed_slow"].any())
        ready[0, 3, 5] += 1
        with self.assertRaises(ValueError):
            clock_metrics(c, q, 32, ready)


if __name__ == "__main__":
    unittest.main()
