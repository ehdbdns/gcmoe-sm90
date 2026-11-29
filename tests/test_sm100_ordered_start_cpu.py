import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sm100"))
from glm53_launch_compare import phase_summary
from glm53_ordered_start import check_order, report


class OrderedStartTest(unittest.TestCase):
    def setUp(self):
        self.c = np.zeros((2, 3, 8, 21), dtype=np.int64)
        origin = 100 + 100 * np.arange(6).reshape(2, 3, 1) + np.arange(8)
        for col, delta in {0: 1, 1: 2, 3: 25, 4: 19, 7: 30, 8: 6, 9: 15,
                           13: 40, 15: 8, 16: 17}.items():
            self.c[..., col] = origin + delta
        self.gate = origin - 2

    def test_real_mma_and_complete_span(self):
        self.assertEqual(check_order(self.c, self.gate)["inversions"], 0)
        self.assertAlmostEqual(phase_summary(self.c, True, self.gate)["moe_us"], .042)
        self.c[0, 0, 0, 15] = self.c[0, 0, 0, 8] - 1
        with self.assertRaisesRegex(ValueError, "device start order"):
            check_order(self.c, self.gate)
        self.assertEqual(check_order(self.c, self.gate, fail=False)["shared_mma_after_plan"], 1)

    def test_replay_epoch(self):
        self.gate[1, 0, 0] = self.gate[0, 0, 0]
        with self.assertRaisesRegex(ValueError, "stale"):
            check_order(self.c, self.gate)

    def test_historical_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = {"moe_us": 157.27317802666667, "start_order": check_order(self.c, self.gate),
                   "shared_l1_dispatch_plan_overlap_us": 11}
            (root / "pair-phases.json").write_text(json.dumps({"eco8_peak2": row}))
            report(root, "eco8_peak2")
            refs = json.loads((root / "start-order.json").read_text())["references"]
            self.assertAlmostEqual(refs["formal.peak2-3e20c07"]["delta_us"], 0)
            self.assertAlmostEqual(refs["formal.b128kv-qA0BJQCg"]["change_pct"], -2.39458493)
