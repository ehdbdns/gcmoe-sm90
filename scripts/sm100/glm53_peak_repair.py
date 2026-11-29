"""Decode the two warm peak repairs and compare a single run with archived ECO8."""
import csv
import json
from pathlib import Path

import numpy as np


HISTORY = (Path(__file__).resolve().parents[2] / "docs/sm100_megamoe/glm53_formal_results"
           / "formal.dispatchpair-WpTafy5p")
ARM = "eco8_peak2"


def historical_row():
    with (HISTORY / "main.csv").open() as f:
        row, = (r for r in csv.DictReader(f) if r["arm"] == "eco8")
    return row


def unpack_repairs(clocks, slack=402):
    """Restore the normal price column; called on host copies after timing."""
    raw = clocks[..., 19].copy()
    if not np.all(raw >> 52 == 1):
        raise ValueError("missing two-repair planner signature")
    first = (raw >> 32) & 1023
    second = (raw >> 42) & 1023  # 0 skipped; 1 scanned, no move; 1+gain moved
    if (np.any((second != 0) & (first == 0)) or np.any((second > 1) & (second < 8))
            or np.any(first > slack) or np.any(second > slack + 1)):
        raise ValueError("invalid per-call peak repair gains")
    clocks[..., 19] = raw & 0xffffffff
    return np.stack([first, second], axis=-1).astype(np.uint16)


def repair_totals(folder):
    reference = None
    for rank in range(8):
        with np.load(folder / f"measure-rank{rank}.npz", allow_pickle=False) as data:
            tags = data["repairs"]
        if tags.shape != (1000, 75, 2) or (rank and not np.array_equal(tags, reference)):
            raise ValueError("incomplete or disagreeing rank-local repair decisions")
        if rank == 0:
            reference = tags
    first, tag = reference[..., 0], reference[..., 1]
    return dict(first_moves=int((first > 0).sum()), second_scans=int((tag > 0).sum()),
                second_moves=int((tag > 1).sum()), first_total_gain=int(first.sum()),
                second_total_gain=int((tag[tag > 1] - 1).sum()))


def routed_balance(routed_ns):
    if routed_ns.shape != (1000, 75, 8) or np.any(routed_ns <= 0):
        raise ValueError("expected positive routed spans for all 75,000 EP8 calls")
    peak, mean = routed_ns.max(-1), routed_ns.mean(-1)
    return dict(routed_mean_rank_us=float(mean.mean()/1000),
                routed_peak_rank_us=float(peak.mean()/1000),
                routed_mean_call_excess_pct=float((100*(peak/mean-1)).mean()))


def launch_metrics(clocks):
    dispatch, shared_role, plan, plan_end = (clocks[..., k] for k in (0, 1, 15, 16))
    return dict(plan_rank_mean_us=float((plan_end - plan).mean()/1000),
                dispatch_shared_plan_start_pct=float(100*((dispatch <= shared_role) & (shared_role <= plan)).mean()))


def compare(root, source):
    base = historical_row()
    old = json.loads((HISTORY / "pair-phases.json").read_text())["eco8"]
    new = json.loads((root / "pair-phases.json").read_text())[ARM]
    with (root / "main.csv").open() as f:
        row, = csv.DictReader(f)
    if row["arm"] != ARM or abs(float(base["moe_us"]) - old["moe_us"]) > 1e-7:
        raise ValueError("incorrect baseline or treatment")
    # Only the routed mean is absent from the public pair archive. Read its
    # eight clock arrays on CPU after releasing the GPUs, when still available.
    raw = [source / "eco8" / f"measure-rank{r}.npz" for r in range(8)]
    if all(p.is_file() for p in raw):
        spans, starts = [], []
        for p in raw:
            with np.load(p, allow_pickle=False) as data:
                c = data["clocks"]
                spans.append(c[..., 7] - c[..., 4])
                starts.append(launch_metrics(c))
        balance = routed_balance(np.stack(spans, axis=-1))
        if not np.isclose(balance["routed_peak_rank_us"], old["peak_routed_us"], atol=1e-6, rtol=0):
            raise ValueError("historical clock bank differs from published ECO8")
        old.update(balance)
        old.update({key: float(np.mean([r[key] for r in starts])) for key in starts[0]})
    keys = ("moe_us", "slow_rank_dispatch_to_first_pull_us", "slow_rank_to_routed_us",
            "slow_rank_routed_us", "slow_rank_tail_us", "peak_routed_us", "routed_mean_rank_us",
            "routed_mean_call_excess_pct", "shared_l1_dispatch_plan_overlap_us",
            "plan_rank_mean_us", "dispatch_shared_plan_start_pct")
    comparison = {k: dict(previous=old.get(k), current=new[k],
                          delta=new[k]-old[k] if k in old else None) for k in keys}
    before, after = (np.asarray(r["moe_us_by_50_steps"]) for r in (old, new))
    if before.shape != (20,) or after.shape != (20,):
        raise ValueError("missing 50-step windows")
    report = dict(reference_job=HISTORY.name, reference_arm="eco8", arm=ARM, calls=75_000,
                  moe_change_pct=100*(new["moe_us"]/old["moe_us"]-1), metrics=comparison,
                  faster_windows=int((after < before).sum()), window_delta_us=(after-before).tolist())
    (root / "peak-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
