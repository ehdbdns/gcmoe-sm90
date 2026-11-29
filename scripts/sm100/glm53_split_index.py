"""Reuse the completed BS128/rank native bank and compare one new ECO8."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil

import numpy as np

from eco_trace import first_fixed_pull
from glm53_launch_compare import phase_summary
from glm53_matrix import LAYERS, reduce
from glm53_resume import check_separate, file_hash

ARCHIVE = (Path(__file__).resolve().parents[2] / "docs/sm100_megamoe/glm53_formal_results"
           / "formal.b128kv-qA0BJQCg")


def load(path):
    return json.loads(path.read_text())


def stage(root, source):
    check_separate(source, root)
    receipt = load(ARCHIVE / "receipt.json")
    if receipt["exit_code"] or receipt["complete_arms"] != ["vanilla", "rr", "eco8", "eco12"]:
        raise ValueError("expected completed four-arm BS128 reference")
    inventory = {r["path"]: r["sha256"] for r in receipt["files"]}
    if os.getenv("GLM_SINGLETON_COUNTS") == "1":
        previous = load(ARCHIVE.parent / "formal.split-QsWcz1zZ" / "receipt.json")
        if previous["exit_code"] or previous["complete_arms"] != ["eco8"]:
            raise ValueError("expected completed split-index ECO8 reference")
        inventory.update({r["path"]: r["sha256"] for r in previous["files"]})
    for arm in ("vanilla", "rr", "eco8"):
        paths = ["result.json", *(f"{p}-rank{r}.npz" for p in ("stats", "measure") for r in range(8))]
        for item in paths:
            name = f"{arm}/{item}"
            if file_hash(source/name) != inventory[name]:
                raise ValueError(f"historical raw file differs: {name}")
        if arm != "eco8":
            (root/arm).symlink_to(source/arm, target_is_directory=True)
    for extra in (1, 8):
        name = f"placement-extra{extra}.npy"
        if file_hash(source/name) != file_hash(ARCHIVE/name):
            raise ValueError(f"changed historical {name}")
        shutil.copyfile(source/name, root/name)
    if file_hash(source/"prompts.json") != load(source/"eco8/result.json")["prompt_sha256"]:
        raise ValueError("changed historical request bank")
    for name in ("tokens.json", "prompts.json", "model",
                 *(f"{p}-reference-{r}.pt" for p in ("stats", "measure") for r in range(8))):
        (root/name).symlink_to((source/name).resolve(strict=True))
    for name in ("arch-proof.json", "deepgemm-proof.json"):
        shutil.copyfile(source/name, root/name)


def pair_inputs(root, source):
    check_separate(source, root)
    if os.getenv("GLM_PEAK_TWO") == "1":
        from glm53_peak_repair import HISTORY
        for filename in ("main.csv", "placement-extra8.npy"):
            if file_hash(source / filename) != file_hash(HISTORY / filename):
                raise ValueError(f"expected the archived dispatch-pair input bank: {filename}")
    names = ["model", "prompts.json", "tokens.json", "placement-extra8.npy"]
    if os.getenv("GLM_DISPATCH_PAIR") != "1" and os.getenv("GLM_PEAK_TWO") != "1":
        names.append("placement-extra1.npy")
    names.extend(f"{phase}-reference-{rank}.pt" for phase in ("stats", "measure") for rank in range(8))
    for name in names:
        (root / name).symlink_to((source / name).resolve(strict=True))


def verify_pulls(events, placement, routes):
    # Check the index actually dereferenced on the GPU. Counts alone cannot
    # detect a duplicate source row paired with a missing row of the same expert.
    pulls = [e["args"] for e in events if e["name"] == "pull token" and e["ph"] == "X"]
    if len(pulls) != routes.size:
        raise ValueError("wrong number of sampled pulls")
    r, i, dest, slot = (np.asarray([v[k] for v in pulls])
                        for k in ("source_rank", "source_token_topk", "rank", "slot"))
    per_source = routes.shape[1]
    if (np.any((r < 0) | (r >= 8) | (i < 0) | (i >= per_source))
            or np.any((dest < 0) | (dest >= placement.shape[0]) | (slot < 0) | (slot >= placement.shape[1]))
            or len(np.unique(r * per_source + i)) != routes.size
            or np.any(placement[dest, slot] != routes[r, i])):
        raise ValueError("missing, duplicate or misrouted sampled source index")
    return len(pulls)


def check_dispatch_pair_samples(root, arms, layers):
    """Validate only the source indices actually read in the six captured calls."""
    import torch

    sample_ids = {layer: [] for layer in layers}
    for rank in range(8):
        ids, _ = torch.load(root / f"measure-reference-{rank}.pt", weights_only=True,
                            mmap=True, map_location="cpu")
        for layer in layers:
            sample_ids[layer].append(ids[1, layer - 3].flatten().numpy().copy())
    placement = np.load(root / "placement-extra8.npy").reshape(75, 8, 40)
    checked = {}
    for arm in arms:
        checked[arm] = {}
        for layer in layers:
            path = root / arm / "perfetto" / f"step0002-layer{layer:02}.absolute.perfetto.json"
            checked[arm][layer] = verify_pulls(load(path)["traceEvents"], placement[layer - 3],
                                               np.stack(sample_ids[layer]))
    (root / "sampled-pulls.json").write_text(json.dumps(checked, indent=2) + "\n")


def verify_slot_totals(events, placement, routes, ranks):
    """Check the last sender's sum for every fixed slot and every compute ticket."""
    owners = {expert: set(np.where(placement == expert)[0]) for expert in np.unique(placement)}
    route_counts = dict(zip(*np.unique(routes, return_counts=True)))
    expected = {}
    for rank, slots in enumerate(placement):
        seen = set()
        for slot, expert in enumerate(slots):
            if len(owners[expert]) == 1 and expert not in seen:
                expected[rank, slot] = int(route_counts.get(expert, 0))
            seen.add(expert)
    published = {}
    tiles = {}
    phase_tiles = {"routed L1": 16, "routed L2 incl. push": 24}  # GLM: 4096/256 and 6144/256
    for event in events:
        args = event.get("args", {})
        phase = event["name"]
        if phase == "last singleton contribution acknowledged":
            key = args["dest_rank"], args["dest_slot"]
            if key in published:
                raise ValueError(f"duplicate last sender for slot {key}")
            published[key] = args["total"]
        elif phase in phase_tiles and event["ph"] == "X":
            key = (event["pid"], args["slot"], args["m_block"], phase, args["n_cluster"])
            tiles.setdefault(key, []).append((args["cta"], args["valid_m"]))
    if published != expected:
        raise ValueError("singleton publications differ from logical route counts")
    checked = 0
    for row in ranks:
        for slot, count in enumerate(row["slot_counts"]):
            for first in range(0, count, row["block_m"]):
                valid = min(row["block_m"], count - first)
                for phase, ntiles in phase_tiles.items():
                    for n in range(ntiles):
                        key = row["rank"], slot, first // row["block_m"], phase, n
                        pair = sorted(tiles.pop(key, []))
                        if (len(pair) != 2 or pair[0][0] % 2 or pair[1][0] != pair[0][0] + 1
                                or pair[0][1] != valid or pair[1][1] != valid):
                            raise ValueError(f"missing or invalid two-CTA tile {key}")
                        checked += 1
    if tiles:
        raise ValueError("unexpected routed tiles outside the recorded slot counts")
    return {"singleton_slots": len(expected), "two_cta_tiles": checked}


def sample_times(folder, layer, *, eco=True, placement=None, dispatch_counts=False):
    rows = []
    for rank in range(8):
        path = folder / f"step0002-layer{layer:02}-rank{rank}.npz"
        with np.load(path) as raw:
            c = raw["clocks"]
            graph = min(int(c[i]) for i in ((0, 1, 15) if eco else (0, 1)))
            if "count_row_ticks" in raw:
                graph = min(graph, int(raw["count_row_ticks"][0]))
            if "gate_start_ns" in raw:
                graph = min(graph, int(raw["gate_start_ns"].item()))
            events = raw["events"].view(np.uint32)
            ready = events[events[:, 2] == 12]
            if not len(ready):
                raise ValueError(f"missing M block ready in {path.name}")
            ticks = (ready[:, 1].astype(np.uint64) << 32) | ready[:, 0]
            row = dict(rank=rank, moe_us=(int(c[13])-graph)/1000,
                       count_exchange_us=(int(c[2])-int(c[0]))/1000,
                       graph_to_first_ready_us=(int(ticks.min())-graph)/1000,
                       graph_to_first_routed_us=(int(c[4])-graph)/1000,
                       graph_to_last_pull_us=(int(c[3])-graph)/1000)
            if "count_row_ticks" in raw:
                first, last = map(int, raw["count_row_ticks"])
                row.update(count_exchange_us=(last-first)/1000, source_index_to_pull_us=(int(c[2])-int(c[0]))/1000,
                           count_begin_to_first_pull_us=(int(c[2])-first)/1000)
            if "split_index_ticks" in raw:
                staged, begin, end = map(int, raw["split_index_ticks"])
                row.update(dispatch_to_singletons_sent_us=(staged-int(c[0]))/1000,
                           graph_to_replica_push_begin_us=(begin-graph)/1000,
                           graph_to_replica_push_end_us=(end-graph)/1000)
            if placement is not None:
                # Active single-copy experts have exactly one physical owner rank.
                owners = np.stack([np.bincount(slots, minlength=256) > 0 for slots in placement]).sum(0)
                pulls = events[events[:, 2] == 10]
                single = pulls[owners[placement[rank, pulls[:, 6]]] == 1]
                def tick(ev):
                    return (ev[:, 1].astype(np.uint64) << 32) | ev[:, 0]
                row.update(graph_to_dispatch_us=(int(c[0])-graph)/1000,
                           graph_to_plan_us=(int(c[15])-graph)/1000,
                           graph_to_shared_mma_us=(int(c[8])-graph)/1000)
                if len(single):
                    first = int(tick(single).min())
                    row.update(dispatch_to_first_singleton_pull_us=(first-int(c[0]))/1000,
                               first_singleton_pull_minus_plan_done_us=(first-int(c[16]))/1000)
                if dispatch_counts:
                    row_sent = tick(events[events[:, 2] == 18])
                    totals_ready = tick(events[events[:, 2] == 19])
                    if len(row_sent) != 1 or len(totals_ready) != 1:
                        raise ValueError(f"missing or duplicate dispatch publication in {path.name}")
                    if len(single) and first < int(totals_ready[0]):
                        raise ValueError(f"singleton pull precedes dispatch totals in {path.name}")
                    row.update(dispatch_to_count_row_stores_us=(int(row_sent[0])-int(c[0]))/1000,
                               dispatch_to_fixed_totals_us=(int(totals_ready[0])-int(c[0]))/1000)
            fixed = first_fixed_pull(events)
            if fixed is not None:
                issued, seen = fixed
                row.update(dispatch_to_fixed_counts_seen_us=(seen-int(c[0]))/1000,
                           fixed_counts_seen_to_its_pull_us=(issued-seen)/1000,
                           dispatch_to_first_fixed_pull_us=(issued-int(c[0]))/1000)
            rows.append(row)
    return rows


def report(root, source):
    rows = reduce(root, ("vanilla", "rr", "eco8"), "reference-main.csv")
    candidate = rows[-1]
    with (root/"main.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=candidate)
        writer.writeheader()
        writer.writerow(candidate)
    old, new = (load(p/"eco8/result.json") for p in (source, root))
    if any(w["boundary"] != {"kv_mode": "in_process"} for d in (old, new)
           for p in ("stats", "measure") for w in d[p]):
        raise ValueError("expected the same resident KV mode")
    setup_keys = ("gpu", "roles", "block_m", "dispatch_sms", "compute_sms", "slots", "trace_level", "eco_unit")
    if any(a[k] != b[k] for a, b in zip(old["setup"], new["setup"], strict=True) for k in setup_keys):
        raise ValueError("live ECO8 configurations differ")
    mismatch = []
    for phase in ("stats", "measure"):
        for r in range(8):
            name = f"eco8/{phase}-rank{r}.npz"
            with np.load(source/name) as a, np.load(root/name) as b:
                for key in ("counts", "native"):
                    if not np.array_equal(a[key], b[key]):
                        mismatch.append(f"{name}: {key}")
                if not np.array_equal(a["clocks"][..., 17:20], b["clocks"][..., 17:20]):
                    mismatch.append(f"{name}: auction or price")
    comparison = {}
    for label, folder, arm in (("vanilla", source, "vanilla"), ("rr", source, "rr"), ("before", source, "eco8"), ("after", root, "eco8")):
        clocks = []
        for r in range(8):
            with np.load(folder/arm/f"measure-rank{r}.npz") as z:
                clocks.append(z["clocks"])
        c = np.stack(clocks, axis=2)
        phases = phase_summary(c, arm == "eco8")
        start = np.minimum(c[..., 0], c[..., 1])
        if arm == "eco8":
            start = np.minimum(start, c[..., 15])
        slow = (c[..., 13]-start).argmax(-1)[..., None]
        phases["slow_rank_dispatch_to_first_pull_us"] = np.take_along_axis(c[..., 2]-c[..., 0], slow, 2).mean()/1000
        phases["peak_routed_us"] = np.where(c[..., 4] > 0, c[..., 7] - c[..., 4], 0).max(2).mean()/1000
        graph = (c[..., 13] - start).max(2) / 1000
        phases["moe_us_by_50_steps"] = graph.reshape(20, 50, 75).mean((1, 2)).tolist()
        comparison[label] = phases
    if not np.isclose(candidate["moe_us"], comparison["after"]["moe_us"]):
        raise ValueError("split comparison disagrees with main table")
    comparison["after_minus_before_us"] = {
        k: comparison["after"][k] - comparison["before"][k]
        for k in ("moe_us", "slow_rank_dispatch_to_first_pull_us", "slow_rank_to_routed_us",
                  "slow_rank_routed_us", "slow_rank_tail_us")
    }
    comparison["after_minus_before_moe_pct"] = 100 * (comparison["after"]["moe_us"] /
                                                       comparison["before"]["moe_us"] - 1)
    comparison["sampled_rank_timings"] = {
        layer: {label: sample_times(folder / "eco8/perfetto", layer)
                for label, folder in (("before", source), ("after", root))}
        for layer in LAYERS
    }
    import torch
    samples = {layer: [] for layer in LAYERS}
    for rank in range(8):
        ids, _ = torch.load(root/f"measure-reference-{rank}.pt", map_location="cpu",
                            mmap=True, weights_only=True)
        for layer in LAYERS:
            samples[layer].append(ids[1, layer-3].flatten().numpy().copy())
    placement = np.load(root/"placement-extra8.npy").reshape(75, 8, 40)
    verified = {}
    for layer in LAYERS:
        stem = root/"eco8/perfetto"/f"step0002-layer{layer:02}"
        ev = load(Path(str(stem)+".perfetto.json"))["traceEvents"]
        if {e["pid"] for e in ev if e["name"] == "replica index push"} != set(range(8)):
            raise ValueError("missing split sender evidence")
        absolute = load(Path(str(stem)+".absolute.perfetto.json"))["traceEvents"]
        routes = np.stack(samples[layer])
        verified[layer] = verify_pulls(absolute, placement[layer-3], routes)
        if os.getenv("GLM_SINGLETON_COUNTS") == "1":
            physical = placement[layer-3]
            owners = {expert: set(np.where(physical == expert)[0]) for expert in np.unique(physical)}
            active = set(np.unique(routes))
            expected = {r for r, slots in enumerate(physical)
                        if any(len(owners[e]) == 1 and e in active for e in slots)}
            actual = {row["rank"] for row in comparison["sampled_rank_timings"][layer]["after"]
                      if "fixed_counts_seen_to_its_pull_us" in row}
            if os.getenv("GLM_SLOT_TOTALS") == "1":
                ranks = load(Path(str(stem) + ".ranks.json"))
                coverage = verify_slot_totals(absolute, physical, routes, ranks)
                comparison.setdefault("sampled_slot_and_tile_coverage", {})[layer] = coverage
            if actual != expected:
                raise ValueError(f"missing or spurious first singleton pulls on layer {layer}: {actual} vs {expected}")
    comparison["sampled_source_indices_verified"] = verified
    comparison["reference_native_match"] = bool(candidate["full_native_match"])
    comparison["workload_differences"] = mismatch
    (root/"split-comparison.json").write_text(json.dumps(comparison, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "report", "pair-inputs"))
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    args = p.parse_args()
    {"stage": stage, "report": report, "pair-inputs": pair_inputs}[args.action](args.root.resolve(), args.source.resolve())
