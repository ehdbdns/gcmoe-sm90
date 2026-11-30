"""Stage the completed BS64 bank and compare one receiver-self-route ECO8 run."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


ARCHIVE = Path(__file__).resolve().parents[2] / "docs/sm100_megamoe/glm53_formal_results/formal.b64-fjrShEpV"
LAYERS = (8, 20, 32)


def read_json(path):
    return json.loads(path.read_text())


def baseline_rows():
    with (ARCHIVE / "main.csv").open() as stream:
        return {row["arm"]: row for row in csv.DictReader(stream)}


def stage(root, source):
    if root == source or root in source.parents or source in root.parents:
        raise ValueError("the new job and the private history must be separate")
    for name in ("main.csv", "revision", "placement-extra8.npy", "vanilla/result.json"):
        if (source / name).read_bytes() != (ARCHIVE / name).read_bytes():
            raise ValueError(f"BS64 archive mismatch: {name}")
    names = ["model", "prompts.json", "tokens.json", "placement-extra8.npy"]
    names += [f"{phase}-reference-{r}.pt" for phase in ("stats", "measure") for r in range(8)]
    for name in names:
        (root / name).symlink_to((source / name).resolve(strict=True))
    if not (root / "model/config.json").is_file():
        raise FileNotFoundError("historical model overlay is inaccessible")
    # The reducer needs the original stream slices and setup, never its GPU run.
    (root / "vanilla").mkdir()
    shutil.copyfile(ARCHIVE / "vanilla/result.json", root / "vanilla/result.json")


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reuse_control(root, source):
    # This receipt identifies the successful arm of the interrupted pair.
    archived = ARCHIVE.parent / "formal.b64-0RI5xmbt" / "receipt.json"
    receipt = read_json(archived)
    if (source / "revision").read_text().strip() != receipt["revision"] or receipt["complete_arms"] != ["eco8"]:
        raise ValueError("unexpected completed control revision or arm")
    for name in ["placement-extra8.npy", "prompts.json", "tokens.json",
                 *(f"{phase}-reference-{rank}.pt" for phase in ("stats", "measure") for rank in range(8))]:
        old, staged = source / name, root / name
        if not old.samefile(staged) and file_digest(old) != file_digest(staged):
            raise ValueError(f"control used different inputs: {name}")
    (root / "eco8").mkdir()
    for item in receipt["files"]:
        name = Path(item["path"])
        if name.parts[0] != "eco8":
            continue
        src, dst = source / name, root / name
        if src.stat().st_size != item["bytes"] or ("sha256" in item and file_digest(src) != item["sha256"]):
            raise ValueError(f"archived control file differs: {name}")
        # The reducer generates new Perfetto exports beside these inputs.
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    (root / "canonical-control.json").write_text(json.dumps({
        "reused_arm": "eco8", "private_results": str(source), "revision": receipt["revision"],
        "receipt": str(archived.relative_to(ARCHIVE.parents[2])), "scheduled_gpu_arms": ["eco8_canonical"],
    }, indent=2) + "\n")


def sample_evidence(root):
    placement = np.load(root / "placement-extra8.npy", allow_pickle=False).reshape(75, 8, 40)
    checked = {}
    for layer in LAYERS:
        physical = placement[layer - 3]
        owners = sum(np.bincount(row, minlength=256) > 0 for row in physical)
        old_ranks = read_json(ARCHIVE / "eco8/perfetto" / f"step0002-layer{layer:02}.ranks.json")
        checked[layer] = []
        for rank in range(8):
            path = root / "eco8/perfetto" / f"step0002-layer{layer:02}-rank{rank}.npz"
            with np.load(path) as raw:
                published, indexed, quota_ready = map(int, raw["self_route_ticks"])
                events = raw["events"].view(np.uint32)
                pulls = events[events[:, 2] == 10]
                slots = pulls[:, 6]
                counts = np.bincount(slots, minlength=40)
                np.testing.assert_array_equal(counts, raw["counts"])
                np.testing.assert_array_equal(counts, old_ranks[rank]["slot_counts"])
                replica = owners[physical[rank]] > 1
                np.testing.assert_array_equal(counts[replica], raw["quota"][replica])
                times = (pulls[:, 1].astype(np.int64) << 32) | pulls[:, 0]
                singles, replicas = times[~replica[slots]], times[replica[slots]]
                if np.any(times < indexed) or np.any(replicas < quota_ready):
                    raise ValueError(f"layer {layer} rank {rank}: pull before indices or quota were ready")
                checked[layer].append({
                    "rank": rank, "singleton_pulls": len(singles), "replica_pulls": len(replicas),
                    "local_publish_to_indices_ready_us": (indexed - published) / 1000,
                    "first_singleton_minus_quota_ready_us": (int(singles.min()) - quota_ready) / 1000 if singles.size else None,
                    "first_replica_minus_quota_ready_us": (int(replicas.min()) - quota_ready) / 1000 if replicas.size else None,
                })
    return checked


def report(root):
    old = read_json(ARCHIVE / "pair-phases.json")["eco8"]
    new = read_json(root / "pair-phases.json")["eco8"]
    reference = float(baseline_rows()["eco8"]["moe_us"])
    with (root / "main.csv").open() as stream:
        row, = csv.DictReader(stream)
    if row["arm"] != "eco8" or reference != old["moe_us"] or not np.isclose(float(row["moe_us"]), new["moe_us"]):
        raise ValueError("inconsistent BS64 candidate or historical reference")
    coverage = read_json(root / "sampled-pulls.json")["eco8"]
    if any(coverage[str(layer)] != 4096 for layer in LAYERS):
        raise ValueError("incomplete sampled route coverage")
    keys = ("moe_us", "slow_rank_dispatch_to_first_pull_us", "slow_rank_to_routed_us",
            "slow_rank_routed_us", "slow_rank_tail_us", "peak_routed_us", "plan_rank_mean_us")
    windows = np.asarray(new["moe_us_by_50_steps"]) - old["moe_us_by_50_steps"]
    if windows.shape != (20,):
        raise ValueError("expected twenty 50-step windows")
    comparison = {
        "baseline_archive": ARCHIVE.name, "baseline_commit": "7459b68ccf6559d79beb3d0e7ec3e9cec6bc56a3",
        "baseline": {k: old[k] for k in keys}, "self_route": {k: new[k] for k in keys},
        "candidate_minus_historical_us": {k: new[k] - old[k] for k in keys},
        "moe_change_pct": 100 * (new["moe_us"] / reference - 1),
        "faster_windows": int((windows < 0).sum()), "window_delta_us": windows.tolist(),
        "sampled_unique_pulls": coverage, "sampled_ranks": sample_evidence(root),
    }
    (root / "self-route-comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")


def port_report(root, measured):
    """Compare each independent change to the archived trace2 ECO8 run."""
    base = read_json(ARCHIVE / "pair-phases.json")["eco8"]
    phases = read_json(root / "pair-phases.json")
    coverage = read_json(root / "sampled-pulls.json")
    keys = ("moe_us", "slow_rank_dispatch_to_first_pull_us", "slow_rank_to_routed_us",
            "slow_rank_routed_us", "slow_rank_tail_us", "peak_routed_us", "plan_rank_mean_us")
    data = {"baseline": ARCHIVE.name, "baseline_us": base["moe_us"], "arms": {}}
    for arm in measured:
        for layer in LAYERS:
            if coverage[arm][str(layer)] != 4096:
                raise ValueError(f"missing sampled routes in {arm}, layer {layer}")
            name = f"step0002-layer{layer:02}.ranks.json"
            ref = read_json(ARCHIVE / "eco8/perfetto" / name)
            obs = read_json(root / arm / "perfetto" / name)
            np.testing.assert_array_equal([r["slot_counts"] for r in obs],
                                          [r["slot_counts"] for r in ref])
        now = phases[arm]
        windows = np.array(now["moe_us_by_50_steps"]) - base["moe_us_by_50_steps"]
        if windows.shape != (20,) or not np.all(np.isfinite(windows)):
            raise ValueError(f"incomplete timing windows in {arm}")
        data["arms"][arm] = {
            "moe_us": now["moe_us"], "delta_us": {k: now[k] - base[k] for k in keys},
            "delta_pct": 100 * (now["moe_us"] / base["moe_us"] - 1),
            "faster_windows": int((windows < 0).sum()), "window_delta_us": windows.tolist(),
        }
    (root / "ports-comparison.json").write_text(json.dumps(data, indent=2) + "\n")


def canonical_report(root):
    arms = ("eco8", "eco8_canonical")
    phases = read_json(root / "pair-phases.json")
    coverage = read_json(root / "sampled-pulls.json")
    with (root / "main.csv").open() as stream:
        rows = {row["arm"]: row for row in csv.DictReader(stream)}
    if set(rows) != set(arms) or set(phases) != set(arms):
        raise ValueError("expected two newly measured ECO8 arms")
    keys = ("moe_us", "slow_rank_dispatch_to_first_pull_us", "slow_rank_to_routed_us",
            "slow_rank_routed_us", "slow_rank_tail_us", "peak_routed_us", "plan_rank_mean_us")
    for arm in arms:
        if (not np.isclose(float(rows[arm]["moe_us"]), phases[arm]["moe_us"]) or
                any(coverage[arm][str(layer)] != 4096 for layer in LAYERS)):
            raise ValueError(f"incomplete BS64 measurement: {arm}")
    old, new = (phases[arm] for arm in arms)
    delta = np.asarray(new["moe_us_by_50_steps"]) - old["moe_us_by_50_steps"]
    if delta.shape != (20,):
        raise ValueError("expected 20 corresponding 50-step windows")
    layout = np.load(root / "placement-extra8.npy").reshape(75, 8, 40)
    sampled = []
    for layer in LAYERS:
        placement = layout[layer - 3]
        holders = np.stack([np.bincount(p, minlength=256) > 0 for p in placement])
        for rank in range(8):
            path = Path("perfetto") / f"step0002-layer{layer:02}-rank{rank}.npz"
            with np.load(root / arms[0] / path) as control, np.load(root / arms[1] / path) as candidate:
                if "split_index_ticks" not in control or "canonical_scan_ticks" not in candidate:
                    raise ValueError("unexpected kernel trace signature")
                np.testing.assert_array_equal(control["counts"], candidate["counts"])
                np.testing.assert_array_equal(control["quota"], candidate["quota"])
                pub, scan, quota = map(int, candidate["canonical_scan_ticks"])
                ev = candidate["events"].view(np.uint32)
                pulls = ev[ev[:, 2] == 10]
                slots = pulls[:, 6]
                counts = np.bincount(slots, minlength=40)
                np.testing.assert_array_equal(counts, candidate["counts"])
                rep_slots = holders.sum(0)[placement[rank]] > 1
                np.testing.assert_array_equal(counts[rep_slots], candidate["quota"][rep_slots])
                replicated = rep_slots[slots]
                times = (pulls[:, 1].astype(np.int64) << 32) | pulls[:, 0]
                if np.any(times[replicated] < quota):
                    raise ValueError("replica pull before quota")
                sampled.append(dict(layer=layer, rank=rank, scan_us=(scan - pub) / 1000,
                    first_singleton_minus_quota_us=(int(times[~replicated].min()) - quota) / 1000
                    if np.any(~replicated) else None,
                    remote_owner_pulls=int(np.count_nonzero(holders.argmax(0)[placement[rank, slots]] != rank))))
    out = dict(measured={arm: {key: phases[arm][key] for key in keys} for arm in arms},
               candidate_minus_control_us={key: new[key] - old[key] for key in keys},
               moe_change_pct=100 * (new["moe_us"] / old["moe_us"] - 1),
               faster_windows=int((delta < 0).sum()), window_delta_us=delta.tolist(),
               sampled_ranks=sampled)
    (root / "canonical-pair.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "reuse-control"))
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    action = stage if args.action == "stage" else reuse_control
    action(args.root.resolve(), args.source.resolve())
