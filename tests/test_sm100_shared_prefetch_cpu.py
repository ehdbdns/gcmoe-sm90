import copy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/sm100"
sys.path.insert(0, str(SCRIPTS))
import glm53_shared_prefetch as timing


def checks():
    return [dict(rank=i, layer=77, elements=128*6144, cubins=["a", "a", "b"],
                 nonfinite=[0, 0, 0], output_diff=[0, 0], counts_match=True, routes_match=True,
                 plan_state_match=True) for i in range(8)]


class SharedPrefetchTest(unittest.TestCase):
    def setUp(self):
        self.old = json.loads((timing.BASE / "pair-phases.json").read_text())["eco8_peak2"]

    def test_speedup_cannot_hide_a_delayed_dispatch(self):
        new = copy.deepcopy(self.old)
        new["moe_us"] -= 1
        new["first_shared_mma_minus_first_role_us"] -= .1
        for r in new["replay2_rank_timings"]["20"]:
            r["graph_to_dispatch_us"] += .4
            r["dispatch_to_first_singleton_pull_us"] -= .2
        out = timing.comparison(self.old, new)
        self.assertFalse(out["met_all_performance_goals"])
        self.assertAlmostEqual(out["singleton_replay2"]["20"]["mean_graph_delta_us"], .2)
        self.assertAlmostEqual(out["singleton_replay2"]["20"]["mean_dispatch_delta_us"], -.2)

    def test_control_identity_output_and_coverage(self):
        timing.check_outputs(checks())
        for key, bad in [("cubins", ["a", "a", "a"]), ("output_diff", [1, 0]),
                         ("output_diff", [0, 1]), ("nonfinite", [0, 0, 1]), ("counts_match", False)]:
            rows = checks()
            rows[2][key] = bad
            with self.assertRaises(ValueError):
                timing.check_outputs(rows)
        rows = self.old["replay2_rank_timings"]["8"]
        rows[0]["rank"] = rows[1]["rank"]
        with self.assertRaises(ValueError):
            timing.comparison(self.old, self.old)

    def test_archived_result_and_disjoint_arm(self):
        # Starting the old arm with a new label must not count as an improvement.
        arm = "eco8_prefetch"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/arm).mkdir()
            (root/arm/"prefetch-output.json").write_text(json.dumps(checks()))
            (root/"pair-phases.json").write_text(json.dumps({arm: self.old}))
            row = timing.read_row(timing.BASE, "eco8_peak2")
            row["arm"] = arm
            with (root/"main.csv").open("w") as f:
                w = csv.DictWriter(f, list(row))
                w.writeheader()
                w.writerow(row)
            timing.report(root, arm)
            out = json.loads((root/"prefetch-comparison.json").read_text())
            self.assertFalse(out["met_all_performance_goals"])
            self.assertEqual(out["faster_windows"], 0)
            self.assertAlmostEqual(out["references"]["formal.b128kv-qA0BJQCg"]["change_pct"], -2.39458493)
