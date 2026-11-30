"""Reduce each independently generated full-batch arm from its device clocks."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trace_layer"))
from main20_report import metrics, routed_m
from source_batch import SLOT_BUDGETS

SIZES = (32, 64, 128, 256, 512)
SLOTS = {"vanilla": 0, "rr": 1, "eco": 8}
LIVE_SLOT_BUDGETS = {**SLOT_BUDGETS, "rr8": 8}


def summarize(directory):
    run = json.loads((directory/"run.json").read_text())
    size, arm = run["bs_per_rank"], run["arm"]
    variant = run.get("variant", arm)
    if variant == "rr8" and arm != "rr":
        raise ValueError("EPLB8 must execute round-robin routing")
    extra = LIVE_SLOT_BUDGETS[variant] if "variant" in run else SLOTS[arm]
    batch, m = 8 * size, routed_m(size)
    for r, setup in enumerate(sorted(run["setup"], key=lambda s: s["rank"])):
        geo = setup["geometry"]
        if (setup["rank"] != r or setup["slots"] != 48 + extra or setup["m"] != m
                or geo["2"] != [144 if m <= 32 else 72, 384] or "4" not in geo or "8" not in geo):
            raise ValueError(f"unexpected rank {r} setup: {setup}")
        if run.get("main_table_only"):
            if (setup["static_replicas"] != (arm == "eco") or setup["self_route"]
                    or setup["dispatch_tables"] or setup["eager_combine"]
                    or setup["capacity"] != run["source_capacity"]
                    or (size >= 512 and setup["capacity"] != size)):
                raise ValueError(f"wrong H20 main-table setup on rank {r}")
        if "variant" in run:
            expected_order = [4, 9, 5, 1, 8, 2, 3] if arm == "eco" else [4, 1, 8, 2, 3]
            if setup["launch_order"] != expected_order or (arm == "eco" and (
                    not setup["peak_move"] or setup["second_min_gain"] != 7)):
                raise ValueError("unexpected shared/dispatch/plan order or peak policy")
        if arm == "eco" and (not setup["tail_l1"] or setup["price"] != {"mode": 0, "slack": 27 + m}
                             or geo["5"][0] != 1 or geo["1"][0] != 20):
            raise ValueError("incorrect ECO role or linear price")
    if len(run["setup"]) != 8 or batch != run["global_streams"]:
        raise ValueError("incomplete EP8 configuration")
    blocks = [s for s in run["segments"] if s["phase"] == "measure"]
    for phase in ("stats", "measure"):
        end = 0
        for s in (s for s in run["segments"] if s["phase"] == phase):
            if end != s["offset"] or s["steps"] <= 0:
                raise ValueError("incomplete live window")
            end += s["steps"]
        if end != 1000:
            raise ValueError(f"invalid {phase} window")
    counts, clocks, auctions = [], [], []
    repair_totals = np.zeros(3, dtype=np.int64)
    for s in blocks:
        rows, tags = s["steps"] * 40, s["first_epoch"]
        q, c = [], []
        for rank in range(8):
            with np.load(directory/f"s{s['offset']:04}-r{rank}.npz") as d:
                v, t = d["counts"], d["clocks"]
                if (v.shape != (rows, 48 + extra) or t.shape != (rows, 6)
                        or not np.array_equal(t[:, 4], np.arange(tags, tags + rows))):
                    raise ValueError("missing rank, slot or clock row")
                q.append(v)
                c.append(t)
                if arm == "eco":
                    bids = d["auction"]
                    if bids.shape != (rows, 7) or np.any(bids < 0) or np.any(bids[:, 2] > bids[:, 1]):
                        raise ValueError("invalid device auction counters")
                    if rank == 0:
                        auctions.append(bids)
                        if "variant" in run:
                            packed = d["ready"][:, 3].astype(np.uint64)
                            gains = packed & np.uint64(0xffffffff)
                            second = packed >> np.uint64(32)
                            if np.any((second > 0) & (gains == 0)) or np.any((second > 1) & (second < 8)):
                                raise ValueError("invalid second peak repair")
                            repair_totals += [np.count_nonzero(gains), np.count_nonzero(second),
                                              np.count_nonzero(second > 1)]
                    elif not np.array_equal(auctions[-1], bids):
                        raise ValueError("inconsistent distributed auction")
        counts.append(np.stack(q, axis=1))
        clocks.append(np.stack(c, axis=1))
    q, c = np.concatenate(counts), np.concatenate(clocks)
    g, t, u, end = (c[..., i] for i in range(4))
    tokens = q.sum(-1)
    active = tokens != 0
    if (not np.all(tokens.sum(1) == batch * 6) or np.any(q < 0) or np.any(g <= 0)
            or np.any(end <= g) or np.any((t < g)[active] | (u <= t)[active] | (end < u)[active])):
        raise ValueError("missing full-batch routes or invalid timing boundaries")
    graph, routed = (end-g)/1000, np.where(active, u-t, 0)/1000
    slow = graph.argmax(1)
    calls = np.arange(len(slow))
    if not active[calls, slow].all():
        raise ValueError("slow rank has no routed work")
    step_ms = 1000 * sum(b["elapsed_s"] for b in blocks) / sum(b["steps"] for b in blocks)
    row = dict(bs_per_rank=size, global_streams=batch, arm=variant, extra_slots=extra, block_m=m,
               compute_ctas=run["setup"][0]["geometry"]["2"][0], continuous_kv=run["continuous_kv"],
               cohorts=len(run["prefill_steps"]), stats_steps=1000, measure_steps=1000,
               moe_us=float(graph.max(1).mean()), vs_native_pct=None, vs_rr_pct=None, step_ms=step_ms,
               pre_routed_us=float((t-g)[calls, slow].mean()/1000),
               routed_us=float(routed[calls, slow].mean()),
               post_routed_us=float((end-u)[calls, slow].mean()/1000),
               **metrics(q, np.stack([graph, routed], axis=-1), steps=1000, block_m=m),
               peak_active_slots=float((q > 0).sum(-1).max(1).mean()), routed_mae_pp=None,
               routed_top2_pct=None, predicted_slowest_gap_us=None,
               offers=None, accepts=None, accepts_per_call=None, zero_accept_calls=None)
    if "variant" in run:
        for key, value in zip(("first_repairs", "second_scans", "second_repairs"), repair_totals):
            row[key] = int(value) if arm == "eco" else None
        row.update(routed_peak_us=float(routed.max(1).mean()), routed_mean_us=float(routed.mean()),
                   routed_excess_pct=float(100*(routed.max(1).mean()/routed.mean()-1)))
    if arm == "eco":
        price = tokens + 26 * ((q + m - 1) // m).sum(-1) + (q > 0).sum(-1)
        if not np.array_equal(price, c[..., 5]):
            raise ValueError("device price differs from T+26M+A")
        shares = price / price.sum(1, keepdims=True)
        tied = price == price.max(1, keepdims=True)
        w = tied / tied.sum(1, keepdims=True)
        second = np.partition(routed, -2, axis=1)[:, -2, None]
        bids = np.concatenate(auctions)
        row.update(routed_mae_pp=float(100*np.abs(shares-routed/routed.sum(1, keepdims=True)).mean()),
                   routed_top2_pct=float(100*(w*(routed >= second)).sum(1).mean()),
                   predicted_slowest_gap_us=float((w*(routed.max(1, keepdims=True)-routed)).sum(1).mean()),
                   offers=int(bids[:, 1].sum()), accepts=int(bids[:, 2].sum()),
                   accepts_per_call=float(bids[:, 2].mean()), zero_accept_calls=int((bids[:, 2] == 0).sum()))
    (directory/"row.json.tmp").write_text(json.dumps(row, indent=2, allow_nan=False))
    (directory/"row.json.tmp").replace(directory/"row.json")


def merge(job):
    rows = []
    for size in SIZES:
        group = []
        for arm in SLOTS:
            p = job/f"bs{size}"/arm/"row.json"
            if p.exists():
                row = json.loads(p.read_text())
                if (row["bs_per_rank"], row["arm"]) != (size, arm):
                    raise ValueError(f"wrong group in {p}")
                group.append(row)
        refs = {r["arm"]: r["moe_us"] for r in group}
        for r in group:
            for col, ref in (("vs_native_pct","vanilla"), ("vs_rr_pct","rr")):
                if ref in refs:
                    r[col] = 100*(r["moe_us"]/refs[ref]-1)
        rows.extend(group)
    if rows:
        tmp = job/"main_table.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(job/"main_table.csv")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("arm", "merge", "complete"))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.action == "arm":
        summarize(args.folder)
    else:
        total = merge(args.folder)
        print(f"{total}/15 rows")
        if args.action == "complete" and total != 15:
            raise SystemExit(1)
