"""Stage and compare the two H20 source-BS64 ECO8 decode graphs."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/trace_layer"))
from main20_report import arm_data, auction_metrics, load, metrics, require, write_rows
from compare_ep8_linear import workload

HISTORY = (ROOT / "docs/trace_executor_20261119/sm90_ep8_rr1_eco8_eco12_6bs_results"
           / "delivery-512/bs512")


def stage(bank, group):
    require(group.name == "bs512", "expected 512 unique requests")
    # Verify each freshly computed DeepInfer map against the same archived policy.
    shutil.copyfile(HISTORY / "placement-eco8.json", bank / "placement.json")
    source = Path((HISTORY / "state-path.txt").read_text().strip()) / "replay"
    replay = link_route_bank(source, bank, HISTORY / "workload.sha256")
    (group / "reference-mode.txt").write_text(f"{int(replay)}\n")
    print(f"Using archived source bank at {source}" if replay else "The first arm will publish the common source bank")


def link_route_bank(source, bank, manifest_path):
    files = ["tokens.json", *(f"{phase}-rank{r}.pt" for phase in ("stats", "measure") for r in range(8))]
    replay = all((source / name).is_file() for name in files)
    if replay:
        manifest = dict(line.split()[::-1] for line in manifest_path.read_text().splitlines())
        for name in files:
            digest = hashlib.sha256()
            with (source / name).open("rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    digest.update(chunk)
            require(digest.hexdigest() == manifest[name], f"historical bank checksum: {name}")
        for name in files:
            (bank / name).symlink_to(source / name)
    return replay


def phase_times(folder, graph):
    rank = graph.argmax(axis=1)
    phases = np.empty((len(rank), 3))
    for r in range(8):
        with np.load(folder / f"rank{r}.npz") as z:
            phases[rank == r] = np.diff(z["clocks"][rank == r, :4], axis=1) / 1000
    return phases


def report(group):
    sha = (group.parent / "measurement.sha").read_text().strip()
    prior = HISTORY / "eco8"
    prior_run = load(prior / "run.json")
    prior_layout = load(prior / "installed-layout.json")
    expected_geometry = {"1": [20, 256], "2": [144, 384], "3": [160, 384], "4": [40, 256],
                         "5": [1, 512], "7": [1, 32], "8": [40, 256]}
    table, layers, blocks = [], [], []
    for m in (16, 64):
        label = f"eco_m{m}"
        directory = group / label
        run = load(directory / "run.json")
        control, _, native, warm, counts, spans, auction, host = arm_data(
            directory, 512, "eco", sha, with_linear=True, linear_ep8=True, trial_m=m)
        control["config"].pop("GC_MOE_SM90_ECO144_M")
        require(control["config"]["GC_MOE_SM90_PLAN_DISPATCH"] == "1" and
                control["config"]["GC_MOE_SM90_SPLIT_SHARED_M"] == "32", "invalid graph switches")
        for phase in ("stats", "measured"):
            require(all(x["role_geometry"] == expected_geometry for x in run[phase]["audit"]),
                    f"{label}: live {phase} role grids or threads changed")
        require(load(directory / "installed-layout.json") == prior_layout, "ECO8 placement changed")
        graph, routed, price = spans.transpose(2, 0, 1)
        phases = phase_times(directory, graph)
        timing = graph.max(1).reshape(1000, 40)
        if m == 16:
            reference = control, workload(run), warm
            reference_native = native
            first = timing
            historical = (workload(prior_run) == workload(run)
                          and control["hardware"] == (prior / "hardware.csv").read_text()
                          and control["runtime"] == (prior / "runtime.log").read_text())
            for r in range(8):
                with np.load(prior / f"rank{r}.npz") as z:
                    historical = (historical and np.array_equal(z["native"], native)
                                  and np.array_equal(z["counts"], counts[:, r])
                                  and np.array_equal(z["auction"], auction))
            with (HISTORY / "main_table.csv").open() as f:
                old = {row["arm"]: float(row["moe_us_per_layer"]) for row in csv.DictReader(f)}
        else:
            require(reference == (control, workload(run), warm), "paired workload, boundary or configuration mismatch")
            np.testing.assert_array_equal(native, reference_native)
        stats = metrics(counts, spans, block_m=m)
        stats.pop("moe_ms_per_step")
        errors = abs(price / price.sum(1, keepdims=True) - routed / routed.sum(1, keepdims=True))
        table.append(dict(arm=label, source_tokens=64, global_streams=512, routed_m=m, launched_ctas=144,
                          moe_us=timing.mean(), vs_m16_144_pct=100*(timing.mean()/first.mean()-1),
                          vs_historical_m16_72_pct=(100*(timing.mean()/old["eco8"]-1) if m == 16 and historical else ""),
                          historical_reference_matches=historical,
                          vs_historical_rr1_pct=(100*(timing.mean()/old["rr"]-1) if historical else ""),
                          vs_historical_vanilla_pct=(100*(timing.mean()/old["vanilla"]-1) if historical else ""),
                          step_ms=host,
                          pre_routed_us=phases[:, 0].mean(), routed_us=phases[:, 1].mean(),
                          post_routed_us=phases[:, 2].mean(), routed_mae_pp=100*errors.mean(),
                          **stats, **auction_metrics(auction)))
        for layer in range(40):
            layers.append(dict(arm=label, layer=layer, moe_us=timing[:, layer].mean(),
                               routed_us=phases[layer::40, 1].mean()))
        for start in range(0, 1000, 50):
            window = timing[start:start+50].mean()
            blocks.append(dict(arm=label, first_step=start, moe_us=window,
                               vs_m16_144_pct=100*(window/first[start:start+50].mean()-1)))
    for name, rows in (("main_table", table), ("layers", layers), ("blocks", blocks)):
        write_rows(group / f"{name}.csv", rows)
    print((group / "main_table.csv").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("stage")
    prepare.add_argument("bank", type=Path)
    prepare.add_argument("group", type=Path)
    sub.add_parser("report").add_argument("group", type=Path)
    args = parser.parse_args()
    if args.command == "stage":
        stage(args.bank, args.group)
    else:
        report(args.group)
