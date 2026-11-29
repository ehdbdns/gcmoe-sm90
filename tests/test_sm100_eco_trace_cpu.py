"""Check the sampled EP8 export, including separate CTA completions and real ready events."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sm100"))
from eco_trace import absolute, export, metrics
from glm53_split_index import sample_times, verify_pulls, verify_slot_totals


class TestTrace(unittest.TestCase):
    def test_first_singleton_pull_uses_its_own_warp_timestamp(self):
        def event(t, kind, warp):
            return [t, 0, kind, 1, warp, warp, 2, 0, 0, 0, 0, 0]

        rows = np.array([event(120, 16, 0), event(160, 16, 1), event(180, 10, 0),
                         event(170, 10, 1), event(200, 12, 0)], np.uint32)
        marks = absolute(rows[:2], 0, float, {})
        self.assertEqual([e["name"] for e in marks], ["singleton counts acquired"] * 2)
        clocks = np.zeros(21, np.int64)
        clocks[[0, 1, 15, 2, 3, 4, 13]] = [100, 105, 110, 170, 280, 230, 440]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(8):
                np.savez(root / f"step0002-layer08-rank{rank}.npz", clocks=clocks, events=rows)
            for row in sample_times(root, 8):
                self.assertEqual(row["fixed_counts_seen_to_its_pull_us"], 0.010)
                self.assertEqual(row["dispatch_to_first_fixed_pull_us"], 0.070)

    def test_slot_totals_and_first_routed_ticket(self):
        # Expert 0 has a passive duplicate, expert 2 has two active owners,
        # and expert 1 gets zero routes but still has a completed publication.
        placement = np.array([[0, 2, 0], [1, 2, 2]])
        routes = np.array([0, 0])
        ranks = [dict(rank=0, slot_counts=[2, 0, 0], block_m=64),
                 dict(rank=1, slot_counts=[0, 0, 0], block_m=64)]
        encoded = np.array([[10, 0, 17, 0, 0, 0, 0, 0, 0, 2, 0, 0],
                            [11, 0, 17, 0, 0, 0, 0, 0, 1, 0, 0, 0]], np.uint32)
        events = absolute(encoded, 1, float, {})
        for phase, clusters in (("routed L1", 16), ("routed L2 incl. push", 24)):
            for n in range(clusters):
                for cta in (4, 5):
                    events.append(dict(ph="X", pid=0, name=phase, args=dict(
                        slot=0, m_block=0, n_cluster=n, cta=cta, valid_m=2)))
        expected = {"singleton_slots": 2, "two_cta_tiles": 40}
        self.assertEqual(verify_slot_totals(events, placement, routes, ranks), expected)
        for broken in (events[1:], events + [events[0]], events[:-1], events + [events[2]]):
            with self.assertRaises(ValueError):
                verify_slot_totals(broken, placement, routes, ranks)

    def test_absolute(self):
        # The leader issues one cluster MMA, and two CTAs complete the two N tiles.
        rows = np.array([[15, 0, 1, 0, 2, 3, 4, 5, 6, 7, 30, 0],
                         [25, 0, 5, 0, 4, 3, 4, 5, 6, 7, 30, 0],
                         [28, 0, 5, 1, 4, 3, 4, 5, 6, 7, 31, 0],
                         [12, 0, 12, 2, 3, 4, 5, 6, 7, 8, 32, 0]], np.int32)
        ev = absolute(rows, 0, float, {})
        self.assertEqual(sorted(e["dur"] for e in ev if e["ph"] == "X"), [10, 13])
        self.assertEqual(ev[0]["name"], "M block ready")
        with self.assertRaises(ValueError):
            absolute(rows[[0, 2]], 0, float, {})

    def test_split_source_indices(self):
        layout = np.arange(8)[:, None]
        ids = np.repeat(layout, 2, axis=1)
        events = []
        for rank in range(8):
            for index in range(2):
                pair = np.array([[t, 0, kind, 0, 0, index, 0, 0, rank, index, 0, index]
                                 for t, kind in ((10, 10), (12, 11))], dtype=np.int32)
                events += absolute(pair, rank, float, {"rank": rank}, split_index=True)
        self.assertEqual(verify_pulls(events, layout, ids), 16)
        events[1]["args"]["source_token_topk"] = 0
        with self.assertRaises(ValueError):
            verify_pulls(events, layout, ids)

    def test_rank_and_layer_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for r in range(8):
                prof = dict(baseTimeNanoseconds=1000+r, traceEvents=[
                    dict(name="sm100_phase_clock_anchor", ph="X", cat="kernel", ts=t, dur=.2)
                    for t in (2, 22)])
                (root/f"step0002-rank{r}.kineto.json").write_text(json.dumps(prof))
                end = 17000 + r
                clocks = [3000, 3500, 5000, 7200, 7100, 9000, 9200, 15000,
                          3600, 6200, 6500, 8700, 15200, end, 6800, 2500, 5200, 3, 7, 1, 0]
                np.savez(root/f"step0002-layer20-rank{r}.npz", clocks=clocks, counts=[1, 2],
                         quota=[1, 2], ticks=[1000, 21000], split_index_ticks=[4100, 5300, 6200],
                         step=2, layer=20, rank=r, block_m=16)
            ranks = export(root, "step0002-layer20")
            row = metrics(ranks)
            self.assertEqual(row["moe_us"], 14.507)
            self.assertEqual(row["total_m"], 16)
            self.assertEqual(row["accepted"], 3)
            self.assertEqual(row["routed_mae_pp"], 0)
            trace = json.loads((root/"step0002-layer20.perfetto.json").read_text())
            disp = [e for e in trace["traceEvents"] if e.get("pid") == 0 and
                    e["name"] in ("count exchange", "pull token")]
            self.assertEqual(len(disp), 2)
            self.assertEqual(disp[0]["tid"], disp[1]["tid"])
            entry, = [e for e in trace["traceEvents"] if e.get("pid") == 0 and e["name"] == "compute kernel entry"]
            mma, = [e for e in trace["traceEvents"] if e.get("pid") == 0 and e["name"] == "shared expert L1"]
            split = next(e for e in trace["traceEvents"] if e["name"] == "replica index push")
            self.assertAlmostEqual(split["dur"], 0.9)
            self.assertEqual(entry["ph"], "i")
            self.assertAlmostEqual(mma["ts"] - entry["ts"], 0.1)


if __name__ == "__main__":
    unittest.main()
