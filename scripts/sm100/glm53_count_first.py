"""Validate the local count publisher against the original, independent role clocks."""
import json

import numpy as np

from glm53_shared_prefetch import ARCHIVE, check_outputs, comparison, read_row

BASE = ARCHIVE / "formal.prefetch-ae66687"


def baseline():
    return float(read_row(BASE, "eco8_prefetch")["moe_us"])


def check(clocks, ticks):
    """One GPU, in replay order. Count ties as failures of strict precedence."""
    if ticks.shape != (*clocks.shape[:-1], 2) or clocks.shape[-1] < 16 or not ticks.size:
        raise ValueError("missing count row or role clocks")
    start, posted = (ticks[..., k].reshape(-1) for k in (0, 1))
    dispatch, compute, plan, finish = (clocks[..., k].reshape(-1) for k in (0, 1, 15, 13))
    first_child = np.minimum(np.minimum(dispatch, compute), plan)
    stale = np.zeros(start.shape, dtype=bool)
    stale[1:] = start[1:] < finish[:-1]
    bad = ((start <= 0) | (posted <= start) | (first_child <= start) | (first_child < posted)
           | (np.maximum(np.maximum(dispatch, compute), plan) >= finish) | stale)
    return dict(rank_calls=int(start.size), strict_first=int((start < first_child).sum()),
                violations=int(bad.sum()), tied_first=int((start == first_child).sum()),
                stale_ticks=int(stale.sum()), consumer_before_posts=int((first_child < posted).sum()),
                min_lead_ns=int((first_child - start).min()),
                mean_publish_us=float((posted - start).mean()/1000),
                mean_to_compute_us=float((compute - start).mean()/1000),
                mean_to_plan_us=float((plan - start).mean()/1000),
                mean_to_index_dispatch_us=float((dispatch - start).mean()/1000),
                first_bad_call=int(np.flatnonzero(bad)[0]) if bad.any() else None)


def summarize(clocks, ticks):
    if clocks.shape != (1000, 75, 8, 21) or ticks.shape != (1000, 75, 8, 2):
        raise ValueError("expected complete measurements for 8 GPUs, 1000 steps, 75 layers")
    ranks = [dict(rank=r, **check(clocks[:, :, r], ticks[:, :, r])) for r in range(8)]
    return dict(ranks=ranks, **{k: sum(row[k] for row in ranks) for k in
                                ("rank_calls", "strict_first", "violations", "tied_first")})


def report(root, arm):
    check_outputs(json.loads((root / arm / "count-first-output.json").read_text()))
    old = json.loads((BASE / "pair-phases.json").read_text())["eco8_prefetch"]
    new = json.loads((root / "pair-phases.json").read_text())[arm]
    before, after = read_row(BASE, "eco8_prefetch"), read_row(root, arm)
    rr = read_row(ARCHIVE / "formal.b128kv-qA0BJQCg", "rr")
    mismatched = [k for k in ("extra_slots_per_rank", "bm", "wa", "wb", "slack", "offered", "accepted",
                              "first_moves", "second_moves", "second_scans", "token_ir", "total_m", "peak_m")
                  if before[k] != after[k]]
    if abs(new["moe_us"] - float(after["moe_us"])) > 1e-7:
        raise ValueError("main table and phase report disagree on publisher-inclusive MoE")
    order = new["start_order"]
    passed = order["strict_first"] == order["rank_calls"] == 600000 and order["violations"] == 0
    perf = comparison(old, new)
    result = dict(order=order, order_passed=passed, workload_differences=mismatched,
                  references={label: dict(moe_us=float(row["moe_us"]), change_pct=100*(
                      new["moe_us"]/float(row["moe_us"])-1)) for label, row in (("eco8_prefetch", before),
                                                                                ("eplb_rr1", rr))},
                  publisher_inclusive_moe_us=new["moe_us"], singleton_replay2=perf["singleton_replay2"],
                  window_deltas_us=perf["window_delta_us"], faster_windows=perf["faster_windows"],
                  three_role_overlap_us=new["shared_l1_dispatch_plan_overlap_us"])
    (root / "count-first.json").write_text(json.dumps(result, indent=2) + "\n")
    if not passed or mismatched:
        raise ValueError("count-first validation failed; see count-first.json")
