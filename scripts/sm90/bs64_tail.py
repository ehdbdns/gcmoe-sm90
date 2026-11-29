"""Pair one new H20 ECO8 measurement with the archived fine-auction run."""
import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np

import bs64_absolute
from bs64_absolute import LAYERS, load, require, write_rows
from eco144_pair import HISTORY, ROOT, link_route_bank

PREVIOUS = (ROOT / "docs/trace_executor_20261119/sm90_bs64_m16_absolute_auction_results"
            / "delivery-512/bs512")
ARM = "eco_fine"


def stage(group):
    require(group.name == "bs512", "expected 64 distinct requests on each rank")
    bank = Path(os.environ["GC_MOE_FIXED_DIR"])
    kv = Path(os.environ["GC_MOE_STRICT_STATE_DIR"])
    states = [Path((p / "state-path.txt").read_text().strip()) for p in (PREVIOUS, HISTORY)]
    candidates = [p / "replay" for p in states]
    if os.getenv("SM90_TAIL_REPLAY_DIR"):
        candidates.insert(0, Path(os.environ["SM90_TAIL_REPLAY_DIR"]).resolve())
    require(any(link_route_bank(p, bank, PREVIOUS / "workload.sha256") for p in candidates),
            "missing archived route bank; set SM90_TAIL_REPLAY_DIR to an exact copy")
    shutil.copyfile(PREVIOUS / "placement-eco_fine.json", bank / "placement.json")
    (group / "reference-mode.txt").write_text("1\n")

    # A previous job may have removed its large KV binaries but kept the
    # route bank. Prefer a complete matching KV pair from either local job.
    manifests = [Path(prefix) / f"rank{r}.json" for prefix in ("prefill", "") for r in range(8)]
    restore = False
    kv_sources = [p / "kv" for p in states]
    if os.getenv("SM90_TAIL_KV_DIR"):
        kv_sources.insert(0, Path(os.environ["SM90_TAIL_KV_DIR"]).resolve())
    for source in kv_sources:
        if all((source / m.with_suffix(".bin")).is_file() and (source / m).is_file()
               and load(source / m) == load(PREVIOUS / "checkpoint" / m) for m in manifests):
            (kv / "prefill").mkdir(exist_ok=True)
            for m in manifests:
                shutil.copyfile(source / m, kv / m)
                payload = m.with_suffix(".bin")
                (kv / payload).symlink_to(source / payload)
            (bank / "stats-demand.npz").symlink_to(PREVIOUS / "stats-demand.npz")
            restore = True
            break
    (group / "restore-kv.txt").write_text(f"{int(restore)}\n")
    print("Restoring archived KV" if restore else "Rebuilding both KV boundaries in the single ECO arm")


def check_reference(group):
    old, new = PREVIOUS / ARM, group / ARM
    old_run, new_run = (load(p / "run.json") for p in (old, new))
    differences = {}
    for k in ("prompt_hash", "output_hash", "prefill_steps"):
        if old_run[k] != new_run[k]:
            differences[k] = True
    config = new_run["controls"].copy()
    require(config.pop("GC_MOE_SM90_TAIL_L1") == "1", "missing scheduler treatment")
    prior_config = old_run["controls"].copy()
    for k in ("GC_MOE_EXEC_ROOT", "GC_MOE_SRC", "GC_MOE_CHECKPOINT_ROOT",
              "GC_MOE_STRICT_STATE_DIR", "GC_MOE_FIXED_DIR"):
        config.pop(k)
        prior_config.pop(k)
    require(config == prior_config, f"changed controls: {config.items() ^ prior_config.items()}")
    for name in ("hardware.csv", "runtime.log", "installed-layout.json"):
        require((old / name).read_bytes() == (new / name).read_bytes(), f"changed {name}")
    require(load(PREVIOUS / f"placement-{ARM}.json") == load(group / f"placement-{ARM}.json"), "changed placement")
    def compare(key, rank, equal):
        if not equal:
            differences.setdefault(key, []).append(rank)

    for phase in ("stats", "measured"):
        def ordered(run, name):
            return sorted(run[phase][name], key=lambda v: v["rank"])
        for a, b in zip(ordered(old_run, "audit"), ordered(new_run, "audit"), strict=True):
            r = a["rank"]
            require(b["rank"] == r and a["role_geometry"] == b["role_geometry"], "changed rank or geometry")
            keys = ("source_requests", "ids", "weights", "demand", "first_epoch")
            if phase == "measured":
                keys += ("warm_native", "batch_order")
            for k in keys:
                compare(f"{phase}.{k}", r, a[k] == b[k])
        if phase == "measured":
            for a, b in zip(ordered(old_run, "initial"), ordered(new_run, "initial"), strict=True):
                for k in ("logical_weights", "placement", "installed_layout"):
                    compare(k, a["rank"], a["checkpoint"][k] == b["checkpoint"][k])
    for r in range(8):
        with np.load(old / f"rank{r}.npz") as a, np.load(new / f"rank{r}.npz") as b:
            for k in ("counts", "epochs", "native", "auction", "auction_small"):
                compare(k, r, np.array_equal(a[k], b[k]))
    for prefix in ("prefill", ""):
        for r in range(8):
            m = Path("checkpoint") / prefix / f"rank{r}.json"
            a, b = load(PREVIOUS / m), load(group / m)
            for k in set(a) | set(b):
                compare(f"{prefix or 'measure'}_kv.{k}", r, a.get(k) == b.get(k))
    result = dict(complete_match=not differences, historical_arm=ARM, differences=differences)
    bs64_absolute.save(group / "reference-check.json", result)
    return not differences


def tail_metrics(events):
    tiles = defaultdict(list)
    claims, releases, pulls = [], [], []
    for e in events:
        cat, name = e.get("cat"), e["name"]
        if cat == "pull_slots":
            pulls.append(e["args"]["end_us"])
        elif cat == "ready block":
            releases.append(e["args"])
        elif cat == "claim queue" and name == "ticket seen":
            claims.append(e["args"])
        elif cat == "tiles":
            v = e["args"]
            tiles[v["cta"]].append((v["start_us"], v["end_us"]))
    end_pull = max(pulls)
    last_l1 = max(v["time_us"] for v in claims if v["phase"] == 1)
    l2_pub = [v["time_us"] for v in releases if v["phase"] == 2]
    # Only gaps between two real tiles on one CTA; exclude finished CTAs.
    gaps = []
    for spans in tiles.values():
        seq = sorted(spans)
        gaps.append(max((max(0, b[0] - max(end_pull, a[1])) for a, b in zip(seq, seq[1:])), default=0))
    return dict(last_pull_us=end_pull, last_l1_claim_us=last_l1, last_l2_publish_us=max(l2_pub),
                pull_to_last_l1_claim_us=last_l1-end_pull, l2_publish_span_us=max(l2_pub)-min(l2_pub),
                l2_claims_between_pull_and_last_l1=sum(v["phase"] == 2 and end_pull <= v["time_us"] < last_l1
                                                       for v in claims),
                working_ctas=len(tiles), ctas_with_internal_gap_ge10us=sum(v >= 10 for v in gaps),
                longest_internal_gap_after_pull_us=max(gaps))


def report(group):
    matched = check_reference(group)
    bs64_absolute.report(group, previous=PREVIOUS, matched=matched)
    rows = []
    for label, source in (("before", PREVIOUS), ("after", group)):
        for layer in LAYERS:
            stem = source / ARM / "perfetto" / f"replay2-layer{layer:02}"
            events = load(Path(str(stem) + ".absolute.perfetto.json"))["traceEvents"]
            ranks = load(Path(str(stem) + ".ranks.json"))["ranks"]
            for r in ranks:
                rows.append(dict(version=label, layer=layer, rank=r["rank"], graph_us=r["graph_us"],
                                 routed_us=r["routed_us"], m_blocks=r["m_blocks"], rank_tokens=r["rank_tokens"],
                                 **tail_metrics(e for e in events if e["pid"] == r["rank"])))
    write_rows(group / "tail.csv", rows)
    comparison = []
    for label, source in (("before", PREVIOUS), ("after", group)):
        with (source / "main_table.csv").open() as f:
            row = next(r for r in csv.DictReader(f) if r["arm"] == ARM)
        comparison.append(dict(version=label, historical_match=matched, sha=(source.parent / "measurement.sha").read_text().strip(), **row))
    write_rows(group / "comparison.csv", comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "report"))
    parser.add_argument("group", type=Path)
    args = parser.parse_args()
    (stage if args.action == "stage" else report)(args.group)
