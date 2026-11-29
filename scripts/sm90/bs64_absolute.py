"""Join the H20 BS64/rank RR1 and ECO8 auction trials to their own replay2."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from eco144_pair import phase_times
from batch_claim_report import measured_backlog, rank_metrics
from main20_report import arm_data, load, metrics, require, write_rows
from pull_gemm_detail import overlay, rank_detail
from se_perfetto import decode
from shared_first_perfetto import LANES, LAYERS

ARMS = ("rr", "eco_fine", "eco_block")
# Zero-based step 1 is profiled. Exclude its 10-step host timing bin from
# both GPU and host averages, using the same 990 complete steps in every arm.
FIRST = 10 * 40


def geometry(eco):
    roles = {"1": [20 if eco else 24, 256], "2": [144, 384], "3": [160, 384],
             "4": [40, 256], "8": [40, 256]}
    if eco:
        roles.update({"5": [1, 512], "7": [1, 32]})
    return roles


def save(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")


def capture_layers(directory, raw, label, sha, measured_epoch):
    eco = label != "rr"
    capture = load(raw / "capture.json")
    epoch0 = capture["first_epoch"]
    require(capture["step"] == 1 and epoch0 == measured_epoch + 40, "expected measured replay2")
    ranks = sorted(capture["ranks"], key=lambda r: r["rank"])
    require([w["rank"] for w in ranks] == list(range(8)), "missing capture workers")
    bases, calls = [], {}
    for r, worker in enumerate(ranks):
        trace = load(raw / f"rank{r}.json")
        require(trace["gcmoe_capture"] == dict(id=capture["id"], rank=r), "mixed Kineto captures")
        bases.append(int(trace["baseTimeNanoseconds"]))
        require(worker["roles"] == geometry(eco) and worker["next_epoch"] == epoch0 + 40
                and len(worker["calls"]) == 40, "wrong capture geometry or epoch")
        with np.load(directory / f"rank{r}.npz") as z:
            clocks, counts = z["clocks"][40:80], z["counts"][40:80]
        rows = []
        for i, (record, clock, count) in enumerate(zip(worker["calls"], clocks, counts)):
            require(record["epoch"] == clock[4] == epoch0 + i and np.array_equal(count, record["owned"]),
                    "capture does not match the measured rank/layer")
            rows.append(dict(epoch=record["epoch"], stamps=[v % 2**32 for v in record["stamps"]],
                             clocks=clock.tolist(), rank_tokens=int(count.sum()),
                             m_blocks=int(((count + 15) // 16).sum())))
        decoded = list(decode(trace, dict(roles=worker["roles"], calls=rows), eco, tokens=64, block_m=16))
        for layer in LAYERS:
            calls[r, layer] = rows[layer], worker["calls"][layer]["owned"], decoded[layer][0]

    dest = directory / "perfetto"
    dest.mkdir(exist_ok=True)
    for layer in LAYERS:
        packet = load(raw / f"fine-{layer}.json")
        require(packet["id"] == capture["id"] and packet["epoch"] == epoch0 + layer, "mixed fine captures")
        fine = sorted(packet["ranks"], key=lambda f: f["rank"])
        require([f["rank"] for f in fine] == list(range(8)), "missing fine workers")
        rank_rows, events, details = [], [], []
        for r, worker in enumerate(fine):
            row, slots, spans = calls[r, layer]
            g, first, last, end = row["clocks"][:4]
            d0 = spans["dispatch"][0]
            detail = rank_detail(dict(rank=r, tokens=row["rank_tokens"], routed_rows=sum(slots), slots_owned=slots,
                                      m_blocks=row["m_blocks"], block_m=16, raw_stamps=row["stamps"],
                                      raw_kernels=dict(dispatch=dict(grid=geometry(eco)["1"][0]),
                                                       routed=dict(grid=144, block=384)),
                                      dispatch_to_routed_end_us=spans["routed kernel"][1]-d0), worker, epoch0 + layer)
            require(len(detail["block_releases"]) == 2 * row["m_blocks"]
                    and sum("ntile" in claim for claim in detail["claim_events"]) == len(detail["tiles"]),
                    "missing streamed block release or ticket")
            details.append(detail)
            activity = detail["active_compute_ctas"]
            _, ready_time = measured_backlog(detail)
            gaps = [(a, b) for (a, n), (b, _) in zip(activity, activity[1:]) if n == 0]
            ready_in_gaps = sum(ready_time(b) - ready_time(a) for a, b in gaps)
            cta_metrics = rank_metrics(detail, dict(raw_kernels={
                "dispatch": {"ts": d0}, "shared": {"end": spans["shared expert L1"][1]},
                "routed": {"ts": spans["routed kernel"][0]}}), exact=True)
            meta = dict(rank=r, epoch=epoch0 + layer, step_zero_based=1, layer=layer,
                        rank_tokens=sum(slots), m_blocks=row["m_blocks"], active_slots=sum(n > 0 for n in slots))
            rank_rows.append(dict(**meta, slot_rows=slots, graph_us=(end-g)/1000, pre_routed_us=(first-g)/1000,
                                  routed_us=(last-first)/1000, post_routed_us=(end-last)/1000,
                                  first_block_from_dispatch_us=min(v["time_us"] for v in detail["block_releases"] if v["phase"] == 1),
                                  first_claim_from_dispatch_us=detail["first_claim_us"],
                                  internal_all_cta_tile_gap_us=sum(b-a for a, b in gaps),
                                  longest_all_cta_tile_gap_us=max((b-a for a, b in gaps), default=0),
                                  published_unclaimed_during_all_cta_tile_gap_us=ready_in_gaps,
                                  peak_active_compute_ctas=max(n for _, n in activity),
                                  working_ctas=cta_metrics["working_ctas"],
                                  longest_single_cta_intertile_gap_us=cta_metrics["longest_gap_us"],
                                  max_published_unclaimed_in_single_cta_gap_us=cta_metrics["max_backlog_in_gap_us"],
                                  phase_duration_us={name: b-a for name, (a, b) in spans.items() if name in LANES}))
            offset = (bases[r] - min(bases)) / 1000
            events.append(dict(ph="M", name="process_name", pid=r, tid=0, args=dict(name=f"rank {r}")))
            named = set()
            for name, (tid, lane) in LANES.items():
                if name not in spans:
                    continue
                tid += 1000
                if tid not in named:
                    events.append(dict(ph="M", name="thread_name", pid=r, tid=tid, args=dict(name=lane)))
                    named.add(tid)
                a, b = spans[name]
                events.append(dict(ph="X", cat="SM90 MoE", name=name, pid=r, tid=tid,
                                   ts=a+offset, dur=b-a, args=meta))
        require(sum(r["rank_tokens"] for r in rank_rows) == 3072, "missing top-6 assignments")
        origin = min(e["ts"] for e in events if e["ph"] == "X")
        for e in events:
            if e["ph"] == "X":
                e["ts"] -= origin
        info = dict(arm=label, measurement_sha=sha, capture_id=capture["id"], step_zero_based=1, layer=layer,
                    epoch=epoch0+layer, alignment="Kineto baseTimeNanoseconds across ranks; fine events relative to dispatch",
                    kineto_base_ns=bases)
        stem = f"replay2-layer{layer:02}"
        trace = dict(traceEvents=events, displayTimeUnit="us", otherData=info)
        save(dest / f"{stem}.perfetto.json", trace)
        save(dest / f"{stem}.absolute.perfetto.json", overlay(trace, details))
        save(dest / f"{stem}.ranks.json", dict(**info, ranks=rank_rows))


def report(group, previous=None, matched=True):
    sha = (group.parent / "measurement.sha").read_text().strip()
    state = Path((group / "state-path.txt").read_text().strip())
    table = []
    with np.load(group / "stats-demand.npz") as z:
        history = z["logical"]
        require(history.shape == (1000, 40, 384) and np.all(history.sum(-1) == 3072), "invalid demand")
        demand = hashlib.sha256(np.ascontiguousarray(history)).hexdigest()
    if previous is not None:
        with (previous / "main_table.csv").open() as f:
            baselines = {r["arm"]: float(r["moe_us"]) for r in csv.DictReader(f)}
        rr_us, eco_fine_us = baselines["rr"], baselines["eco_fine"]
    for label in (("eco_fine",) if previous is not None else ARMS):
        eco, fine = label != "rr", label == "eco_fine"
        directory = group / label
        run = load(directory / "run.json")
        control, _, native, warm, counts, spans, auction, _ = arm_data(
            directory, 512, "eco8" if eco else "rr", sha, with_linear=True, linear_ep8=True,
            slot_budgets=True, trial_m=16 if eco else None, fine_auction=fine)
        config = control["config"]
        config.pop("GC_MOE_SM90_ECO144_M", None)
        require(config["GC_MOE_FINE_TRACE"] == config["GC_MOE_SM90_PLAN_DISPATCH"] == "1"
                and config["GC_MOE_SM90_SPLIT_SHARED_M"] == "32", "wrong tracing or graph settings")
        require(all(a["demand"] == demand for a in control["stats"]), "EPLB demand mismatch")
        for phase in ("stats", "measured"):
            require(all(a["role_geometry"] == geometry(eco) for a in run[phase]["audit"]),
                    f"{label}: live {phase} geometry differs")
        layout = np.array(load(directory / "installed-layout.json")).reshape(40, 8, 56 if eco else 49)
        plan = np.array(load(group / f"placement-{label}.json")).reshape(layout.shape)
        if previous is not None:
            np.testing.assert_array_equal(np.sort(layout, axis=-1), np.sort(plan, axis=-1))
            require(all(a["tail_l1_priority"] is True for phase in ("stats", "measured")
                        for a in run[phase]["audit"]), "live routed scheduler did not enable tail priority")
        elif not eco:
            np.testing.assert_array_equal(layout, plan)
            reference = control, warm
            reference_native = native
        else:
            require(reference == (control, warm), f"{label}: common configuration, inputs, KV or warm outputs differ")
            np.testing.assert_array_equal(reference_native, native)
            np.testing.assert_array_equal(np.sort(layout, axis=-1), np.sort(plan, axis=-1))
            if fine:
                eco_layout = layout
            else:
                np.testing.assert_array_equal(eco_layout, layout)
        graph, routed, price = spans.transpose(2, 0, 1)
        phases = phase_times(directory, graph)[FIRST:]
        graph_us = graph[FIRST:].max(1).mean()
        if not eco:
            rr_us = graph_us
        if fine and previous is None:
            eco_fine_us = graph_us
        accepted = small = error = ""
        if eco:
            accepted = int(auction[FIRST:, 2].sum())
            for r in range(8):
                with np.load(directory / f"rank{r}.npz") as z:
                    values = z["auction_small"]
                require(values.shape == (40000,) and np.all((values >= 0) & (values <= auction[:, 2])),
                        "invalid small-auction counts")
                if r == 0:
                    small_values = values
                np.testing.assert_array_equal(values, small_values)
            small = int(small_values[FIRST:].sum())
            require(fine or not small_values.any(), "small auction occurred while disabled")
            shares = price[FIRST:] / price[FIRST:].sum(1, keepdims=True)
            observed = routed[FIRST:] / routed[FIRST:].sum(1, keepdims=True)
            error = 100 * np.abs(shares - observed).mean()
        table.append(dict(arm=label, slots_per_rank=8 if eco else 1, measured_steps=990, moe_us=graph_us,
                          vs_rr_pct=100*(graph_us/rr_us-1) if matched else "",
                          vs_eco_fine_pct=100*(graph_us/eco_fine_us-1) if eco and matched else "",
                          step_ms=np.mean(run["measured"]["ten_step_ms"][1:]),
                          pre_routed_us=phases[:, 0].mean(), routed_us=phases[:, 1].mean(),
                          post_routed_us=phases[:, 2].mean(), routed_mae_pp=error, auction_accepts=accepted,
                          small_accepts=small, **metrics(counts[FIRST:], spans[FIRST:], steps=990, block_m=16)))
        capture_layers(directory, state / f"profile-{label}", label, sha, run["measured"]["initial"][0]["epoch"])
    write_rows(group / "main_table.csv", table)
    print((group / "main_table.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=Path)
    report(parser.parse_args().group)
