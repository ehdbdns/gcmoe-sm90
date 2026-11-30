"""Compare two BS64/rank ECO8 live runs on the same stored source routes."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from live_bs_receipt import sample


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare(job, self_route=False, dispatch_tables=False, combine=False):
    out = job / "comparison"
    out.mkdir(exist_ok=True)
    checks = {}
    timings = []
    rows = []
    stages = []
    arms = ("eco8_static", "eco8_selfroute") if self_route else ("eco8_scan", "eco8_static")
    if dispatch_tables:
        arms = ("eco8_static", "eco8_dispatch_tables")
    if combine:
        arms = ("eco8_static", "eco8_eager_combine")
    for i, arm in enumerate(arms):
        d = job / "bs64" / arm / "finished"
        run = read(d / "run.json")
        row = read(d / "row.json")
        if (run["bs_per_rank"], run["global_streams"], run["variant"], run["continuous_kv"]) != (64, 512, "eco8", True):
            raise ValueError(f"unexpected workload for {arm}")
        if [r["static_replicas"] for r in run["setup"]] != [bool(self_route or dispatch_tables or combine or i)] * 8:
            raise ValueError(f"wrong planner switch on {arm}")
        if self_route and [r.get("self_route") for r in run["setup"]] != [bool(i)] * 8:
            raise ValueError(f"wrong self-route mode on {arm}")
        if dispatch_tables and (any(r.get("self_route") is not False for r in run["setup"])
                                or [r.get("dispatch_tables") for r in run["setup"]] != [bool(i)] * 8):
            raise ValueError(f"wrong dispatch configuration on {arm}")
        if combine:
            for worker in run["setup"]:
                if (worker.get("eager_combine", False) != bool(i) or worker["self_route"]
                        or worker["dispatch_tables"]):
                    raise ValueError(f"unexpected port switches in {arm}: {worker}")
        dest = out / arm
        dest.mkdir(exist_ok=True)
        if combine and i:
            audits = [read(d / f"combine-audit-r{r}.json") for r in range(8)]
            checks["combine_output"] = all(
                (a["rank"], a["layer"], a["checked"], a["different"], a["nonfinite"])
                == (rank, 39, 64 * 5120, 0, 0) for rank, a in enumerate(audits))
            (dest / "combine-audit.json").write_text(json.dumps(audits, indent=2))
        for file in ("run.json", "row.json", "installed-slots.npy"):
            shutil.copyfile(d / file, dest / file)
        try:
            diagnostic = sample(d, run)
        except (OSError, KeyError, ValueError) as exc:
            diagnostic = {"error": str(exc)}
        (dest / "sample.json").write_text(json.dumps(diagnostic, indent=2))
        layout = np.load(d / "installed-slots.npy", allow_pickle=False)
        if layout.shape != (40, 448):
            raise ValueError(f"unexpected installed placement {layout.shape}")
        if self_route or dispatch_tables or combine:
            from self_route_report import check_pulls, write_traces
            checks[f"{arm}_unique_source_tokens_and_weights"] = check_pulls(
                d, layout[-1].reshape(8, 56), check_count_table=bool(dispatch_tables and i)) == 3072
            if dispatch_tables and i:
                checks["candidate_source_count_panel"] = True  # check_pulls compared all 8 × 56 × 8 entries
            if "error" in diagnostic:
                raise ValueError(f"{arm} layer-8 diagnostic: {diagnostic['error']}")
            ranks_sampled = write_traces(d, dest, sorted(run["setup"], key=lambda r: r["rank"]), bool(self_route and i), dispatch_tables or combine)
            sample_counts = [r["slot_counts"] for r in ranks_sampled]
            row.update(layer8_exchange_mean_us=float(np.mean([r["exchange_us"] for r in ranks_sampled])),
                       layer8_exchange_peak_us=max(r["exchange_us"] for r in ranks_sampled),
                       layer8_peak_graph_to_first_routed_us=max(r["first_routed_us"] for r in ranks_sampled
                                                                if r["first_routed_us"] is not None))
            if dispatch_tables or combine:
                row["layer8_peak_graph_to_first_pull_us"] = max(r["first_pull_us"] for r in ranks_sampled if r["tokens"])
            if i:
                checks["sample_layer8_slot_counts"] = sample_counts == base_sample_counts
            else:
                base_sample_counts = sample_counts
        setup = [{k: v for k, v in r.items() if k not in ("static_replicas", "self_route", "dispatch_tables", "eager_combine")}
                 for r in sorted(run["setup"], key=lambda s: s["rank"])]
        signature = dict(setup=setup, prompts=run["prompts_sha256"], prefill=run["prefill_steps"])
        if not i:
            base = d
            base_layout = layout
            base_signature = signature
        else:
            checks["setup_prompts_prefill"] = signature == base_signature
            checks["installed_placements"] = np.array_equal(layout, base_layout)
        graph, plan, waits = [], [], []
        fingerprints = {}
        stage_durations = []
        for rank in range(8):
            for phase in ("stats", "measure"):
                key = f"{phase}-route-hashes-r{rank}.json"
                hashes = read(d / key)
                fingerprints[key] = hashes
                if i:
                    checks[key] = hashes == read(base / key)
            marks = np.load(d / f"plan-stages-r{rank}.npy", allow_pickle=False)
            if marks.shape != (240, 6):
                raise ValueError(f"incomplete six-step stage sample on {arm} rank {rank}")
            delta = np.diff(marks.astype(np.uint32), axis=1)
            if np.any(delta > 1_000_000):
                raise ValueError(f"invalid plan stage time on {arm} rank {rank}")
            stage_durations.append(delta)
            file = f"s0000-r{rank}.npz"
            with np.load(d / file, allow_pickle=False) as data:
                c, r = data["clocks"], data["ready"]
                if r.shape != (40000, 6) or np.any(r[:, 4] <= 0) or np.any(r[:, 2] < r[:, 1]):
                    raise ValueError(f"incomplete plan/ready clocks on {arm} rank {rank}")
                graph.append((c[:, 3] - c[:, 0]) / 1000)
                plan.append(r[:, 4] / 1000)
                waits.append((r[:, 2] - r[:, 1]) / 1000)
                if i:
                    with np.load(base / file, allow_pickle=False) as ref:
                        for field in ("counts", "auction"):
                            checks[f"rank{rank}_{field}"] = np.array_equal(data[field], ref[field])
                        checks[f"rank{rank}_predicted_cost"] = np.array_equal(c[:, 5], ref["clocks"][:, 5])
                        checks[f"rank{rank}_repairs"] = np.array_equal(r[:, [3, 5]], ref["ready"][:, [3, 5]])
            if i:
                file = f"final-plan-r{rank}.npz"
                with np.load(d / file) as final, np.load(base / file) as prior:
                    for field in ("quota", "start", "state"):
                        checks[f"rank{rank}_final_{field}"] = np.array_equal(final[field], prior[field])
        stage_durations = np.stack(stage_durations)
        for j, name in enumerate(("entry_to_wake", "tables_peer_counts_and_demand",
                                  "initialization_and_cold_warm", "auction", "repairs_and_publish")):
            stages.append(dict(arm=arm, stage=name, sampled_calls=240,
                               rank_mean_us=stage_durations[:, :, j].mean(),
                               rank_peak_us=stage_durations[:, :, j].max(axis=0).mean()))
        g, p, waits = np.asarray(graph), np.asarray(plan), np.asarray(waits)
        moe, longest = g.max(axis=0), p.max(axis=0)
        if not np.isclose(moe.mean(), row["moe_us"]):
            raise ValueError("inconsistent MoE boundaries")
        (dest / "route-hashes.json").write_text(json.dumps(fingerprints, indent=2))
        if combine:
            row["ready_wait_scope"] = "peer retirement in cleanup group" if i else "all peers before math"
        timings.append(moe.reshape(1000, 40))
        rows.append(dict(**{**row, "arm": arm}, plan_peak_us=float(longest.mean()),
                         plan_peak_p95_us=float(np.percentile(longest, 95)),
                         graph_slow_ready_wait_us=float(waits[g.argmax(axis=0), np.arange(len(moe))].mean())))
    passed = all(checks.values())
    baseline = "static" if self_route or dispatch_tables or combine else "scan"
    for row in rows:
        row[f"vs_{baseline}_moe_pct"] = 100 * (row["moe_us"] / rows[0]["moe_us"] - 1) if passed else None
        row[f"vs_{baseline}_plan_pct"] = 100 * (row["plan_peak_us"] / rows[0]["plan_peak_us"] - 1) if passed else None
    write_csv(out / "main_table.csv", rows)
    write_csv(out / "plan_stages.csv", stages)
    windows = []
    for start in range(0, 1000, 50):
        before, after = [t[start:start + 50].mean() for t in timings]
        candidate = "selfroute" if self_route else "static"
        if dispatch_tables:
            candidate = "dispatch_tables"
        if combine:
            candidate = "eager_combine"
        windows.append({"first_step": start + 1, "last_step": start + 50, f"{baseline}_us": before,
                        f"{candidate}_us": after, f"vs_{baseline}_moe_pct": 100*(after/before-1) if passed else None})
    write_csv(out / "windows.csv", windows)
    (out / "checks.json").write_text(json.dumps({"paired": passed, "checks": checks}, indent=2))
    if not passed:
        raise ValueError("unpaired workload or different ECO outputs; see comparison/checks.json")
    print((out / "main_table.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-route", action="store_true")
    modes.add_argument("--dispatch-tables", action="store_true")
    modes.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    compare(args.job.resolve(), args.self_route, args.dispatch_tables, args.combine)
