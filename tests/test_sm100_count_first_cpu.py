import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sm100"))
from eco_trace import export
from glm53_count_first import check, summarize


class CountFirstTest(unittest.TestCase):
    def setUp(self):
        self.c = np.zeros((4, 21), dtype=np.int64)
        base = 100 + np.arange(4) * 100
        for col, delta in ((0, 6), (1, 5), (15, 4), (13, 50)):
            self.c[:, col] = base + delta
        self.t = np.stack([base, base + 2], axis=-1)

    def test_strict_with_independent_consumers(self):
        result = check(self.c, self.t)
        self.assertEqual(result["violations"], 0)
        self.assertEqual(result["strict_first"], 4)
        self.c[2, 1] = self.t[2, 0]
        self.assertEqual(check(self.c, self.t)["tied_first"], 1)
        self.c[2, 1] -= 1
        result = check(self.c, self.t)
        self.assertEqual((result["strict_first"], result["first_bad_call"]), (3, 2))

    def test_stale_or_incomplete_publication(self):
        self.t[2] = self.t[1]
        self.assertEqual(check(self.c, self.t)["stale_ticks"], 1)
        self.t[3, 1] = self.c[3, 1]
        self.assertEqual(check(self.c, self.t)["consumer_before_posts"], 1)
        with self.assertRaises(ValueError):
            summarize(self.c, self.t)

    def test_perfetto_preserves_idle_gap_after_actual_posts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            anchors = [{"ph": "X", "cat": "kernel", "name": "sm100_phase_clock_anchor",
                        "ts": t, "dur": 0.02} for t in (1, 21)]
            clocks = np.array([5000, 4200, 6000, 9000, 8000, 9100, 9400, 12000, 4500, 5500,
                               6000, 7000, 12500, 13500, 7500, 4000, 6600, 1, 2, 7, 0])
            for rank in range(8):
                (path / f"step0002-rank{rank}.kineto.json").write_text(json.dumps({
                    "baseTimeNanoseconds": 1000, "traceEvents": anchors}))
                np.savez(path / f"step0002-layer08-rank{rank}.npz", clocks=clocks, counts=[1],
                         quota=[1], ticks=[1000, 21000], step=2, layer=8, rank=rank, block_m=64,
                         count_row_ticks=[2000, 3000])
            ranks = export(path, "step0002-layer08")
            self.assertEqual([r["moe_ns"] for r in ranks], [11500] * 8)
            events = json.loads((path / "step0002-layer08.perfetto.json").read_text())["traceEvents"]
            for rank in range(8):
                local = {e["name"]: e for e in events if e["pid"] == rank and e["ph"] in ("X", "i")}
                first = local["count exchange"]
                self.assertEqual(first["ts"], min(e["ts"] for e in local.values()))
                for name in ("ECO plan", "compute kernel entry", "source index exchange"):
                    self.assertLess(first["ts"] + first["dur"], local[name]["ts"])
