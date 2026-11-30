"""Publishable H20 single-BS summary, including OOM arms and the post-window sample."""
import argparse
import csv
from collections import deque
import json
from pathlib import Path
import shutil

import numpy as np

from live_grid_report import LIVE_SLOT_BUDGETS


def longest_gap(spans, pull_end):
    """Largest uncovered interval between real tiles, clipped at last local pull."""
    end = None
    gap = 0
    for start, stop in sorted(spans):
        if end is not None:
            gap = max(gap, start - max(pull_end, end))
        end = stop if end is None else max(end, stop)
    return gap / 1000


def sample(directory, run):
    info = json.loads((directory / "sample.json").read_text())
    result = []
    setups = sorted(run["setup"], key=lambda item: item["rank"])
    if [setup["rank"] for setup in setups] != list(range(8)):
        raise ValueError("sample requires ranks 0 through 7")
    for r, setup in enumerate(setups):
        with np.load(directory / f"sample-r{r}.npz", allow_pickle=False) as z:
            roles, tiles, counts = z["roles"], z["tiles"], z["counts"]
            pull_end = int(z["pull_end"])
            if int(z["epoch"]) != info["epoch"] or info["layer"] != 8:
                raise ValueError("mixed sample epochs")
        m = setup["m"]
        blocks = int(((counts + m - 1) // m).sum())
        grid = setup["geometry"]["2"][0]
        if (pull_end <= 0 or roles.shape != (10, 2) or len(counts) != setup["slots"]
                or np.any(counts < 0) or tiles.shape != (blocks * 38, 3)
                or np.any(tiles[:, 0] < 0) or np.any(tiles[:, 0] >= grid)
                or np.any(tiles[:, 1] <= 0) or np.any(tiles[:, 2] < tiles[:, 1])):
            raise ValueError(f"incomplete tile sample on rank {r}")
        sampled = [role for role in setup["launch_order"] if role != 2]
        if any(not 0 < roles[k, 0] < roles[k, 1] for k in sampled):
            raise ValueError(f"missing role timestamps on rank {r}")
        origin = int(min(roles[k, 0] for k in sampled))
        spans = {k: ((int(roles[k, 0])-origin)/1000, (int(roles[k, 1])-origin)/1000) for k in sampled}
        stream = tiles.tolist()
        gaps = []
        for cta in np.unique(tiles[:, 0]):
            work = sorted((a, b) for k, a, b in stream if k == cta)
            if any(b > c for (_, b), (c, _) in zip(work, work[1:])):
                raise ValueError(f"one CTA executes overlapping tiles on rank {r}")
            gaps.append(longest_gap(work, pull_end))
        all_gap = longest_gap([(a, b) for _, a, b in stream], pull_end)
        dispatch = 9 if 9 in spans else 1
        row = dict(rank=r, tokens=int(counts.sum()), m_blocks=blocks, working_ctas=len(gaps),
                   ctas_with_gap_ge10us=sum(g >= 10 for g in gaps), max_cta_gap_us=max(gaps, default=0),
                   max_all_ctas_idle_us=all_gap, role_start_end_us=spans,
                   dispatch_minus_shared_us=spans[dispatch][0]-spans[4][0])
        if 5 in spans:
            roots = [spans[k] for k in (4, 9, 5)]
            row.update(plan_minus_exchange_us=spans[5][0]-spans[9][0],
                       shared_exchange_plan_overlap_us=max(0, min(b for _, b in roots)-max(a for a, _ in roots)))
        result.append(row)
    if len(result) != 8 or sum(r["tokens"] for r in result) != run["global_streams"] * 6:
        raise ValueError("sample lost top-6 assignments")
    return dict(**info, ranks=result)


def receipt(job, size, include_rr8=False, main_table_only=False):
    dest = job / "receipts" / f"bs{size}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("measurement.sha", "hardware.csv"):
        shutil.copyfile(job / name, dest / name)
    outcomes, rows = [], []
    arms = ("vanilla", "rr", "rr8", "eco8", "eco12") if include_rr8 else ("vanilla", "rr", "eco8", "eco12")
    for arm in arms:
        src = job / f"bs{size}" / arm
        out = dest / arm
        out.mkdir(exist_ok=True)
        # A retry may replace a failed report. Publish only evidence for this attempt.
        for name in ("failure.txt", "sample.json", "sample-error.txt", "row.json", "run.json"):
            (out / name).unlink(missing_ok=True)
        item = dict(arm=arm)
        if (src / "row.json").is_file():
            for name in ("row.json", "run.json"):
                shutil.copyfile(src / name, out / name)
            row = json.loads((out / "row.json").read_text())
            if (row["bs_per_rank"], row["arm"], row["extra_slots"]) != (size, arm, LIVE_SLOT_BUDGETS[arm]):
                raise ValueError(f"row identity mismatch in {src}")
            rows.append(row)
            item.update(status="OK", attempt=str((src / "finished").resolve()))
            if main_table_only:
                outcomes.append(item)
                continue
            try:
                diag = sample(src / "finished", json.loads((out / "run.json").read_text()))
            except (OSError, ValueError, KeyError) as exc:
                item["sample"] = "INCOMPLETE"
                (out / "sample-error.txt").write_text(str(exc) + "\n")
            else:
                ranks = diag["ranks"]
                item.update(sample="OK", ranks_with_cta_gap_ge10us=sum(
                    row["ctas_with_gap_ge10us"] > 0 for row in ranks),
                    max_all_ctas_idle_us=max(row["max_all_ctas_idle_us"] for row in ranks))
                (out / "sample.json").write_text(json.dumps(diag, indent=2) + "\n")
        else:
            attempt = (src / "last-attempt").resolve()
            oom = src / "oom.txt"
            status = "OOM" if oom.is_file() else "FAILED"
            item.update(status=status, attempt=str(attempt))
            log = attempt / "runner.log"
            rc = attempt / "exit-code.txt"
            error = oom.read_text() if oom.is_file() else ""
            if log.is_file():
                with log.open(errors="replace") as f:
                    if main_table_only:
                        for line in f:
                            if any(key in line for key in ("OutOfMemoryError", "ValueError:", "RuntimeError:",
                                                            "CUDA error", "NCCL WARN", "Segfault encountered")):
                                error += line
                                break
                        f.seek(0)
                    error += "".join(deque(f, maxlen=45))
            if (src / "run.json").is_file():
                error += "\nTimed data saved. Check the offline report in launcher.log.\n"
            (out / "failure.txt").write_text(f"exit={rc.read_text().strip() if rc.is_file() else 'unknown'}\n" + error)
        outcomes.append(item)
    refs = {r["arm"]: r["moe_us"] for r in rows}
    references = [("vs_native_pct", "vanilla"), ("vs_rr_pct", "rr")]
    if include_rr8:
        references.append(("vs_rr8_pct", "rr8"))
    for r in rows:
        for dest_col, ref in references:
            r[dest_col] = 100*(r["moe_us"]/refs[ref]-1) if ref in refs else None
    with (dest / "main_table.csv").open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    rr8_header = " 相对 EPLB8 |" if include_rr8 else ""
    rr8_rule = "---:|" if include_rr8 else ""
    lines = [f"# SM90 H20 EP8 · BS{size}/rank · {size*8} 个独立流", "",
             f"测量版本 `{(dest/'measurement.sha').read_text().strip()}`。完整主表见同目录 main_table.csv。", "",
             f"| 臂 | 状态 | MoE µs/层 | 相对 EPLB1 |{rr8_header} 层 8 诊断 | 有单 CTA ≥10 µs 空挡的 rank 数 | 全 CTA 同时空闲最长 µs |",
             f"|---|---|---:|---:|{rr8_rule}---|---:|---:|"]
    if main_table_only:
        lines[-2:] = ["| 臂 | 状态 | MoE µs/层 | 相对 EPLB1 | 相对 EPLB8 |",
                      "|---|---|---:|---:|---:|"]
    for item in outcomes:
        row = next((r for r in rows if r["arm"] == item["arm"]), None)
        moe = f'{row["moe_us"]:.3f}' if row else "—"
        rel = f'{row["vs_rr_pct"]:+.2f}%' if row and row["vs_rr_pct"] is not None else "—"
        rr8_cell = ""
        if include_rr8:
            value = row.get("vs_rr8_pct") if row else None
            rr8_cell = f" {value:+.2f}% |" if value is not None else " — |"
        if main_table_only:
            lines.append(f'| {item["arm"]} | {item["status"]} | {moe} | {rel} |{rr8_cell}')
            continue
        idle = f'{item["max_all_ctas_idle_us"]:.3f}' if item.get("sample") == "OK" else "—"
        affected = item.get("ranks_with_cta_gap_ge10us", "—")
        lines.append(f'| {item["arm"]} | {item["status"]} | {moe} | {rel} |{rr8_cell} {item.get("sample", "—")} | {affected} | {idle} |')
    (dest / "README.md").write_text("\n".join(lines) + "\n")
    status = dest / "status.json"
    tmp = status.with_suffix(".tmp")
    tmp.write_text(json.dumps(outcomes, indent=2) + "\n")
    tmp.replace(status)
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("size", type=int)
    parser.add_argument("--include-rr8", action="store_true")
    parser.add_argument("--main-table-only", action="store_true")
    args = parser.parse_args()
    receipt(args.job, args.size, args.include_rr8, args.main_table_only)
