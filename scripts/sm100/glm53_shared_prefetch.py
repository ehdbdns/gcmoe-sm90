"""Check one live GLM MoE layer and compare SM100 shared startup against peak2."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean


ARCHIVE = Path(__file__).resolve().parents[2] / "docs/sm100_megamoe/glm53_formal_results"
BASE = ARCHIVE / "formal.peak2-3e20c07"
LAYERS = (8, 20, 32)


def read_row(path, arm):
    with (path / "main.csv").open() as f:
        row, = (row for row in csv.DictReader(f) if row["arm"] == arm and
                int(row["streams_per_source_rank"]) == 128 and int(row["global_streams"]) == 1024)
    return row


def historical_moe():
    return float(read_row(BASE, "eco8_peak2")["moe_us"])


def replay_layer(s, *, count_first=False, port=None):
    # Runs outside the two timing windows, on all ranks of the existing process group.
    import torch
    import torch.distributed as dist
    from gc_moe import fp8_fp4_gc_moe
    from gc_moe.apis.gc_moe import validate_call
    from gc_moe.eco.measurement import HEADER
    from gc_moe.jit_kernels.impls.sm100_fp8_fp4_gc_moe import prepare_role_binaries
    from gc_moe.runtime.gc_moe import get_context

    layer, rows = 77, len(s.rows)
    buf = s.buf
    routed, shared = s.bank[layer]
    meta, original_state = s.maps[layer][2:]
    state = original_state.clone()
    context = get_context(num_ranks=8)
    y = torch.empty((rows, buf.hidden), device=buf.buffer.device, dtype=torch.bfloat16)
    opts = dict(shared_l1_weights=shared[0], shared_l2_weights=shared[1],
                eco_meta=meta, eco_state=state, eco_logical_experts=256)
    config = validate_call(y, *routed, buf, *shared, None, (1, 1, 32), "swiglu",
                           None, True, (1, 128, 128), None, 256)
    # At the end of the last measured decode the buffer contains layer 77's
    # quantized rows and its actual eight routes. Refresh all input views before
    # each trial, including the separate shared scale layout.
    inputs = [buf.x[:rows], buf.x_sf[:rows], buf.topk_idx[:rows], buf.topk_weights[:rows]]
    frozen = [x.clone() for x in inputs]
    # The reference banks have one sink row after the 1,000 measured steps.
    routes_match = (torch.equal(frozen[2], s.ref_i[-2, -1]) and
                    torch.equal(frozen[3], s.ref_w[-2, -1]))
    scales = buf.shared_l1_acts_sf.index_select(0, s.shared_rows)
    outputs, counts, states, hashes = [], [], [], []
    switch = "GC_MOE_SM100_COUNT_FIRST" if count_first else "GC_MOE_SM100_SHARED_PREFETCH"
    if port:
        switch = "GC_MOE_SM100_ECO_PORT"
    active_value = port or "1"
    if os.environ.get(switch) != active_value:
        raise ValueError(f"formal ECO8 did not enable {switch}")
    try:
        for enabled in (False, False, True):
            os.environ[switch] = active_value if enabled else "0"
            for x, initial in zip(inputs, frozen):
                x.copy_(initial)
            buf.shared_l1_acts_sf.index_copy_(0, s.shared_rows, scales)
            state.copy_(original_state)
            y.fill_(float("nan"))
            # No rank should enter a peer-polling kernel while another rank
            # is compiling its control cubin for the first time.
            prepare_role_binaries(config, y, *routed, buf, context=context, **opts)
            dist.barrier(group=s.group)
            fp8_fp4_gc_moe(y, *routed, buf, shared_recipe=(1, 128, 128), **opts)
            if port:
                active = context.last_fused_dispatch if port == "dispatch" else context.last_eager_combine
                cubin = context.last_port_cubins[0 if port == "dispatch" else 1]
            else:
                active, cubin = context.last_count_first if count_first else context.last_compute_prefetch
            if active != enabled:
                raise ValueError(f"A/A/B selected the wrong variant for {switch}")
            hashes.append(hashlib.sha256(cubin).hexdigest())
            outputs.append(y.clone())
            counts.append(buf.trace_header[HEADER*8:].view(torch.int32)[:s.slots].clone())
            states.append(state.clone())
            torch.cuda.synchronize()
            dist.barrier(group=s.group)
    finally:
        os.environ[switch] = active_value
    ref = outputs[0].view(torch.int16)
    return dict(rank=s.rank, layer=layer, elements=y.numel(), cubins=hashes,
                routes_match=routes_match, nonfinite=[int((~torch.isfinite(x)).sum().item()) for x in outputs],
                output_diff=[int((ref != x.view(torch.int16)).sum().item()) for x in outputs[1:]],
                counts_match=all(torch.equal(counts[0], c) for c in counts[1:]),
                plan_state_match=all(torch.equal(states[0], v) for v in states[1:]))


def check_outputs(checks, rows=128):
    if sorted(r["rank"] for r in checks) != list(range(8)):
        raise ValueError("missing A/A/B ranks")
    for row in checks:
        a, repeat, b = row["cubins"]
        if (a != repeat or a == b or row["layer"] != 77 or row["elements"] != rows*6144
                or row["nonfinite"] != [0, 0, 0] or row["output_diff"] != [0, 0]
                or not row["routes_match"] or not row["counts_match"] or not row["plan_state_match"]):
            raise ValueError(f"layer 77 control/candidate mismatch: {row}")


def delta(previous, current):
    if not all(math.isfinite(v) for v in (previous, current)):
        raise ValueError("nonfinite time")
    return dict(previous_us=previous, current_us=current, delta_us=current-previous)


def singleton_samples(phases, layer):
    sample = phases["replay2_rank_timings"][str(layer)]
    if sorted(r["rank"] for r in sample) != list(range(8)):
        raise ValueError("incomplete singleton pull sample")
    return {r["rank"]: (r["graph_to_dispatch_us"], r["dispatch_to_first_singleton_pull_us"])
            for r in sample}


def comparison(old, new):
    phases = {key: delta(old[key], new[key]) for key in (
        "moe_us", "first_shared_mma_minus_first_role_us", "first_shared_mma_minus_compute_us",
        "first_shared_mma_minus_dispatch_us", "slow_rank_dispatch_to_first_pull_us",
        "slow_rank_to_routed_us", "shared_l1_dispatch_plan_overlap_us")}
    samples = {}
    for layer in LAYERS:
        a, b = (singleton_samples(p, layer) for p in (old, new))
        ranks = [dict(rank=r, graph_to_singleton=delta(sum(a[r]), sum(b[r])),
                      dispatch_to_singleton=delta(a[r][1], b[r][1])) for r in range(8)]
        samples[str(layer)] = dict(ranks=ranks, mean_graph_delta_us=fmean(
            x["graph_to_singleton"]["delta_us"] for x in ranks),
            mean_dispatch_delta_us=fmean(x["dispatch_to_singleton"]["delta_us"] for x in ranks))
    before, after = (p["moe_us_by_50_steps"] for p in (old, new))
    if len(before) != 20 or len(after) != 20:
        raise ValueError("expected twenty 50-step windows per arm")
    window_deltas = [delta(a, b)["delta_us"] for a, b in zip(before, after)]
    criteria = dict(shared_earlier=phases["first_shared_mma_minus_first_role_us"]["delta_us"] < 0,
                    sampled_singleton_not_later=all(s["mean_graph_delta_us"] <= 0 for s in samples.values()),
                    complete_moe_faster=phases["moe_us"]["delta_us"] < 0)
    return dict(metrics=phases, singleton_replay2=samples, criteria=criteria,
                met_all_performance_goals=all(criteria.values()), window_delta_us=window_deltas,
                faster_windows=sum(d < 0 for d in window_deltas))


def report(root, arm):
    check_outputs(json.loads((root / arm / "prefetch-output.json").read_text()))
    old = json.loads((BASE / "pair-phases.json").read_text())["eco8_peak2"]
    new = json.loads((root / "pair-phases.json").read_text())[arm]
    before, after = read_row(BASE, "eco8_peak2"), read_row(root, arm)
    for field in ("extra_slots_per_rank", "bm", "wa", "wb", "slack", "accepted", "offered",
                  "first_moves", "second_moves", "second_scans", "token_ir", "total_m", "peak_m"):
        if before[field] != after[field]:
            raise ValueError(f"workload or plan differs from peak2: {field}")
    refs = {BASE.name: before, "formal.b128kv-qA0BJQCg": read_row(ARCHIVE/"formal.b128kv-qA0BJQCg", "rr")}
    if any(abs(p["moe_us"]-float(r["moe_us"])) > 1e-7 for p,r in ((old,before), (new,after))):
        raise ValueError("CSV and device-clock MoE reductions disagree")
    result = comparison(old, new)
    result["references"] = {job: dict(arm=r["arm"], **delta(float(r["moe_us"]), new["moe_us"]),
                                      change_pct=100*(new["moe_us"]/float(r["moe_us"])-1))
                            for job, r in refs.items()}
    (root / "prefetch-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
