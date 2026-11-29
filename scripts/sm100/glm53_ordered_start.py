"""Check same-device hardware clocks and compare the gate-inclusive complete MoE."""
import csv
import json
from pathlib import Path

import numpy as np


def check_order(clocks, gate, *, fail=True):
    dispatch, compute, shared, plan, finish = (clocks[..., i] for i in (0, 1, 8, 15, 13))
    if gate.shape != dispatch.shape or np.any(gate <= 0) or np.any(gate > compute):
        raise ValueError("first admission timestamp missing or after compute entry")
    if np.any(clocks[..., [0, 1, 8, 15, 13]] <= 0) or np.any(finish < plan):
        raise ValueError("invalid role clock")
    # A delayed/stale stamp from any previous call would understate or inflate the span.
    if gate.ndim == 3:
        first = np.minimum(gate, dispatch).reshape(-1, gate.shape[-1])
        if np.any(first[1:] < finish.reshape(first.shape)[:-1]):
            raise ValueError("overlapping calls or stale admission timestamp")
    ordered = (dispatch <= compute) & (compute <= shared) & (shared <= plan)
    out = dict(rank_calls=int(ordered.size), inversions=int((~ordered).sum()),
               dispatch_after_compute=int((dispatch > compute).sum()),
               compute_after_shared_mma=int((compute > shared).sum()),
               shared_mma_after_plan=int((shared > plan).sum()),
               shared_mma_ties_plan=int((shared == plan).sum()),
               mean_dispatch_to_compute_us=float((compute-dispatch).mean()/1000),
               mean_shared_mma_to_plan_us=float((plan-shared).mean()/1000),
               max_shared_mma_to_plan_us=float((plan-shared).max()/1000))
    if fail and out["inversions"]:
        raise ValueError(f"device start order failed: {out}")
    return out


def report(root, arm):
    archive = Path(__file__).resolve().parents[2] / "docs/sm100_megamoe/glm53_formal_results"
    phases = json.loads((root / "pair-phases.json").read_text())[arm]
    current = phases["moe_us"]
    refs = {}
    for job, label in (("formal.peak2-3e20c07", arm), ("formal.b128kv-qA0BJQCg", "rr")):
        with (archive / job / "main.csv").open() as f:
            row, = (r for r in csv.DictReader(f) if r["arm"] == label and r["streams_per_source_rank"] == "128")
        ref = float(row["moe_us"])
        refs[job] = dict(arm=label, moe_us=ref, delta_us=current-ref, change_pct=100*(current/ref-1))
    result = dict(**phases["start_order"], gate_inclusive_moe_us=current, references=refs,
                  overlap_us=phases["shared_l1_dispatch_plan_overlap_us"])
    (root / "start-order.json").write_text(json.dumps(result, indent=2) + "\n")
    if result["inversions"]:
        raise ValueError("observed GPU start order violated; see start-order.json")
