"""Package the GLM measurement or its failure without publishing prompts, KV or weights."""

import argparse
import csv
import os
import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path


def first_errors(log, output):
    # Teardown on the other seven ranks often fills the last hundred lines.
    if not log.is_file():
        return
    issue = re.compile(r"Traceback \(most recent call last\)|\b(?:RuntimeError|ValueError|CUDAError|"
                       r"OutOfMemoryError|AcceleratorError):|CUDA error:|illegal (?:memory|instruction)|"
                       r"GC .*timeout|ECO plan assertion|device-side assert|SIGTERM|SIGKILL", re.I)
    lines = []
    with log.open(errors="replace") as stream:
        for n, line in enumerate(stream, 1):
            if issue.search(line):
                clean = re.sub(r"\S+://\S+|(?:gh[pousr]_|github_pat_)\w+", "[redacted]", line.strip())
                lines.append(f"{n}: {clean[:1200]}")
                if len(lines) == 80:
                    break
    if lines:
        output.write_text("\n".join(lines) + "\n")


def collect_grid(grid, root, out, fast=False):
    rows = []
    sizes = (64, 128, 256) if fast else (32, 64, 128)
    expected = [("vanilla", 0), ("rr", 1), ("eco8", 8)]
    if not fast:
        expected.append(("eco12", 12))
    for size in sizes:
        job = Path((grid / f"job-{size}").read_text().strip())
        results = job / "results"
        if size != sizes[-1]:
            previous = job / "receipt" / job.name / "receipt.json"
            if not previous.exists() or json.loads(previous.read_text())["exit_code"] != 0:
                return  # Keep the final cohort's standalone receipt if an earlier cohort failed.
        elif results.resolve() != root.resolve():
            raise ValueError("grid index points at a different final cohort")
        with (results / "main.csv").open() as f:
            group = list(csv.DictReader(f))
        if [(r["arm"], int(r["extra_slots_per_rank"])) for r in group] != expected:
            raise ValueError("incomplete slot grid")
        for row in group:
            if (int(row["bs"]) != size or int(row["global_streams"]) != 8 * size
                    or (row["native_reused"] == "True") != (size == 32 and row["arm"] == "vanilla")):
                raise ValueError("invalid grid row")
            rows.append(dict(row, cohort=job.name))
    with (out / "grid-main.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def collect(root, out, rc):
    out.mkdir(parents=True)
    receipt = {
        "private_archive": str(root),
        "exit_code": rc,
        "revision": (root / "revision").read_text().strip() if (root / "revision").exists() else None,
        "complete_arms": [],
        "files": [],
    }
    if (root / "streams-per-rank").is_file():
        receipt["streams_per_source_rank"] = int((root / "streams-per-rank").read_text())
        receipt["native_reused"] = receipt["streams_per_source_rank"] == 32 and (root / "resume.json").is_file()
    arms = ("vanilla", "rr", "eco")
    if (root / "scheduled-arms.json").exists():
        arms = json.loads((root / "scheduled-arms.json").read_text())
        if ((arms == ["vanilla", "rr", "rr8", "eco8_upstream", "eco8_combine"] and os.getenv("GLM_FIVE_SUMMARY") == "1")
                or (arms == ["eco8_combine", "eco8_fused_plan"] and os.getenv("GLM_PORT_PAIR") == "1")
                or (arms == ["eco8", "eco8_canonical"] and os.getenv("GLM_CANONICAL_PAIR") == "1")
                or (arms == ["eco8"] and os.getenv("GLM_SELF_ROUTE_REFERENCE"))
                or (arms == ["vanilla", "rr", "eco8"] and os.getenv("GLM_FAST_GRID") == "1")
                or (arms == ["eco8_count_first"] and os.getenv("GLM_COUNT_FIRST") == "1")
                or (arms == ["eco8_prefetch"] and os.getenv("GLM_SHARED_PREFETCH") == "1")
                or (arms == ["eco8_peak2"] and os.getenv("GLM_PEAK_TWO") == "1")
                or (arms == ["rr", "eco8"] and os.getenv("GLM_FIRST_L1_PAIR") == "1")
                or (arms == ["eco8", "eco8_dispatch"] and os.getenv("GLM_DISPATCH_PAIR") == "1")):
            receipt["fairness_audit"] = "skipped"
        elif arms != ["vanilla", "rr", "eco8", "eco12"] and not (arms == ["eco8"] and os.getenv("GLM_SPLIT_INDEX_REFERENCE")):
            raise ValueError("invalid GLM slot-budget schedule")
        receipt["scheduled_arms"] = arms
        for path in root.glob("placement-extra*.npy"):
            shutil.copy2(path, out / path.name)
    if (root / "canonical-control.json").is_file():
        receipt["control_reuse"] = json.loads((root / "canonical-control.json").read_text())
    for item in ("ports-comparison.json", "upstream-comparison.json", "canonical-control.json", "canonical-pair.json", "self-route-comparison.json", "count-first.json", "prefetch-comparison.json", "start-order.json", "peak-comparison.json", "sampled-pulls.json", "pair-phases.json", "split-comparison.json", "scheduled-arms.json", "main.csv", "reference-main.csv", "placement.npy", "revision", "arch-proof.json", "deepgemm-proof.json",
                 "in-process-kv-revision", "resume.json", "resume-attempts.txt", "gpu-admission.csv", "launch-comparison.json"):
        if (root / item).is_file():
            shutil.copy2(root / item, out / item)
    for name in ("historical-price", "new-price"):
        if (root / name / "scores.json").exists():
            shutil.copytree(root / name, out / name)
    if (root / "resume.json").is_file():
        previous = json.loads((root / "resume.json").read_text()).get("rr_source")
        if previous:
            first_errors(Path(previous) / "eco-extra8-try0.log", out / "previous-eco-errors.txt")
    for arm in arms:
        src = root / arm
        if (src / "result.json").exists():
            receipt["complete_arms"].append(arm)
        if not src.is_dir():
            continue
        for f in sorted(src.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(root)
            public = f.name in ("setup.json", "result.json", "memory.json", "first-step-order.json", "count-first-output.json", "prefetch-output.json", "timing-result.json", "port-output.json") or f.name.endswith((".perfetto.json", ".ranks.json"))
            if not public and receipt.get("fairness_audit") == "skipped":
                receipt["files"].append({"path": str(rel), "bytes": f.stat().st_size})
                continue
            with f.open("rb") as stream:
                h = hashlib.sha256()
                for block in iter(lambda: stream.read(1 << 20), b""):
                    h.update(block)
                digest = h.hexdigest()
            row = {"path": str(rel), "bytes": f.stat().st_size, "sha256": digest}
            if public:
                dst = out / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if row["bytes"] < 45 << 20:
                    shutil.copyfile(f, dst)
                    row["github"] = str(rel)
                else:
                    dst = dst.with_suffix(".json.gz")
                    with f.open("rb") as ip, gzip.open(dst, "wb", compresslevel=5) as op:
                        shutil.copyfileobj(ip, op)
                    if dst.stat().st_size < 90 << 20:
                        row["github"] = str(dst.relative_to(out))
                    else:
                        dst.unlink()
            receipt["files"].append(row)
    if rc:
        for log in root.glob("*-extra*-try*.log"):
            first_errors(log, out / (log.stem + "-errors.txt"))
        path = root / "run.log"
        if path.exists():
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 48000))
                tail = f.read().decode(errors="replace").splitlines()[-100:]
            (out / "failure-tail.txt").write_text(re.sub(r"\S+://\S+", "[URL]", "\n".join(tail)) + "\n")
    fast = os.getenv("GLM_FAST_GRID") == "1"
    if rc == 0 and receipt.get("streams_per_source_rank") == (256 if fast else 128) and os.getenv("GLM_GRID_ROOT"):
        collect_grid(Path(os.environ["GLM_GRID_ROOT"]), root, out, fast=fast)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("code", type=int)
    a = p.parse_args()
    collect(a.root, a.out, a.code)
