"""CPU-only analysis of completed H20 live-grid measurements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def costs(q, m):
    tokens = q.sum(-1)
    blocks = ((q + m - 1) // m).sum(-1)
    active = (q > 0).sum(-1)
    return tokens, blocks, active, tokens + 26 * blocks + active


def placement_headroom(q, layout, m, peak_move):
    """Subset bound and best legal one-unit move for each call of one layer."""
    if layout.shape != q.shape[1:] or np.any(layout < 0) or np.any(layout >= 384):
        raise ValueError("invalid installed H20 slot map")
    price = costs(q, m)[3]
    peak = price.max(1)
    total = price.sum(1)
    restricted = np.zeros((len(q), 256), dtype=np.int64)
    best_gain = np.zeros_like(peak)
    for expert in range(384):
        rr, jj = np.where(layout == expert)
        if not len(rr):
            raise ValueError(f"installed map misses expert {expert}")
        owners, first = np.unique(rr, return_index=True)
        expert_rows = q[:, rr, jj]
        if peak_move and (np.any(((expert_rows % m) != 0).sum(1) > 1)
                          or np.any(expert_rows[:, np.setdiff1d(np.arange(len(rr)), first)])):
            raise ValueError("whole-block ECO has a split tail or a nonempty passive copy")
        demand = expert_rows.sum(1)
        mask = sum(1 << int(r) for r in owners)
        restricted[:, mask] += demand + 26*((demand + m - 1)//m) + (demand > 0)
        if not peak_move or len(owners) < 2:
            continue
        for ri in first:
            src, si = rr[ri], jj[ri]
            qa = q[:, src, si]
            for di in first:
                dst, dj = rr[di], jj[di]
                if src == dst:
                    continue
                qb = q[:, dst, dj]
                other = price[:, [r for r in range(8) if r not in (src, dst)]].max(1)
                for amount in (m, qa % m):
                    # Whole-block ECO preserves a single tail per expert. Both outgoing
                    # full blocks and a tail carry one block of price.
                    shed = amount + 26 + (qa == amount)
                    inc = amount + 26 + (qb == 0)
                    dest = price[:, dst] + inc
                    after = np.maximum(other, np.maximum(price[:, src]-shed, dest))
                    legal = (qa >= amount) & (amount > 0) & ((dest-(m+27))*8 <= total)
                    best_gain = np.maximum(best_gain, np.where(legal, peak-after, 0))
    # Count every expert whose entire owner set is inside each subset.
    for bit in range(8):
        pairs = restricted.reshape(len(q), -1, 2, 1 << bit)
        pairs[:, :, 1] += pairs[:, :, 0]
    sizes = np.array([bin(mask).count("1") for mask in range(1, 256)])
    lower = ((restricted[:, 1:] + sizes - 1)//sizes).max(1)
    if np.any(peak - best_gain < lower):
        raise ValueError("feasible peak below the placement bound")
    out = {"placement_lower_price": lower}
    if peak_move:
        out.update(available_one_move_gain=best_gain, calls_with_move=(best_gain > 0))
    return out


def clock_metrics(c, q, m, ready, second_min_gain=0):
    g, first, last, end = (c[..., i] for i in range(4))
    tokens, blocks, active, price = costs(q, m)
    live = tokens > 0
    if (np.any(q < 0) or np.any(g <= 0) or np.any(end <= g)
            or np.any(((first < g) | (last <= first) | (end < last)) & live)):
        raise ValueError("invalid rank counts or clock intervals")
    graph = (end - g) / 1000
    routed = np.where(live, last - first, 0) / 1000
    finish = np.where(live, last - g, 0) / 1000
    idx = np.arange(len(q))
    slow = graph.argmax(1)
    if not live[idx, slow].all():
        raise ValueError("empty routed interval on the graph-critical rank")
    price_peak = price.max(1)
    peak = routed.max(1)
    metric = dict(moe_us=graph.max(1), routed_peak_us=peak, routed_mean_us=routed.mean(1),
                  routed_gap_us=peak-routed.mean(1), local_last_routed_peak_us=finish.max(1),
                  graph_slow_routed_us=routed[idx, slow], graph_slow_post_us=(end-last)[idx, slow]/1000,
                  graph_slow_is_routed_slow=(routed[idx, slow] == peak),
                  price_peak=price_peak, price_mean=price.mean(1),
                  price_peak_minus_mean=price_peak-price.mean(1), peak_m=blocks.max(1))
    by_rank = dict(graph_us=graph, routed_us=routed, finish_from_local_start_us=finish,
                   price=price, tokens=tokens, m_blocks=blocks, active_slots=active)
    if ready is not None:
        publish, enter, acquired, packed_gain, plan, before = (ready[..., i] for i in range(6))
        if (np.any(publish < g) or np.any(publish > end) or np.any(enter < g)
                or np.any(acquired < enter) or np.any(acquired > end) or np.any(packed_gain < 0)
                or np.any(plan < 0) or not (packed_gain == packed_gain[:, :1]).all()):
            raise ValueError("invalid CTA0 ready diagnostics")
        gain = packed_gain & 0xffffffff
        second_tag = packed_gain.astype(np.int64) >> 32
        second_gain = np.maximum(0, second_tag - 1)
        scanned = second_tag > 0
        if (np.any(scanned & (gain == 0)) or (not second_min_gain and np.any(scanned))
                or np.any((second_gain > 0) & (second_gain < second_min_gain))):
            raise ValueError("invalid second-move trace or gain below threshold")
        warm = before[:, 0] > 0
        if (not (before == before[:, :1]).all() or np.any(gain[~warm])
                or not np.array_equal(before[warm, 0]-gain[warm, 0]-second_gain[warm, 0], price_peak[warm])):
            raise ValueError("measured peak price differs from the selected move")
        wait = (acquired-enter)/1000
        by_rank.update(ready_publish_from_local_start_us=(publish-g)/1000,
                       ready_wait_us=wait, after_ready_us=(end-acquired)/1000)
        metric.update(ready_publish_local_peak_us=((publish-g)/1000).max(1),
                      graph_slow_ready_wait_us=wait[idx, slow], ready_wait_mean_us=wait.mean(1),
                      graph_slow_after_ready_us=(end-acquired)[idx, slow]/1000,
                      repair_gain=gain[:, 0], repair_moved=(gain[:, 0] > 0),
                      repair_evaluated=warm, plan_peak_us=plan.max(1)/1000)
        if second_min_gain:
            metric.update(second_scanned=scanned[:, 0], second_moved=second_gain[:, 0] > 0,
                          second_gain=second_gain[:, 0])
    return metric, by_rank


def means(columns, **labels):
    return dict(**labels, **{k: float(np.mean(v)) for k, v in columns.items()})


def arm_data(folder, bs, variant, study):
    run = json.loads((folder/"run.json").read_text())
    arm = "rr" if variant == "rr" else "eco"
    setup = run["setup"]
    if run["arm"] != arm or run["bs_per_rank"] != bs or len(setup) != 8:
        raise ValueError(f"unexpected run in {folder}")
    expect_peak = variant in ("eco_peak", "eco_peak2")
    second_min_gain = 7 if variant == "eco_peak2" else 0
    if study and any(not r.get("ready_clocks") or bool(r.get("peak_move")) != expect_peak
                     or r.get("second_min_gain", 0) != second_min_gain
                     for r in setup):
        raise ValueError(f"incorrect measured switch in {folder}")
    m, width = setup[0]["m"], setup[0]["slots"]
    layout = None
    if study:
        layout = np.load(folder/"installed-slots.npy", allow_pickle=False).reshape(40, 8, width)
    columns, rank_columns = {}, {}
    steps = 0
    for seg in (s for s in run["segments"] if s["phase"] == "measure"):
        off, n = seg["offset"], seg["steps"]
        if off != steps or n <= 0 or (seg["first_epoch"]-1) % 40:
            raise ValueError(f"unaligned measurement segment in {folder}")
        steps += n
        counts, clocks, diag = [], [], []
        for rank in range(8):
            with np.load(folder / f"s{off:04}-r{rank}.npz", allow_pickle=False) as data:
                q, c = data["counts"], data["clocks"]
                if (q.shape != (40*n, width) or c.shape != (40*n, 6)
                        or not np.array_equal(c[:, 4], seg["first_epoch"] + np.arange(40*n))):
                    raise ValueError("incomplete rank or epoch")
                counts.append(q)
                clocks.append(c)
                if study:
                    r = data["ready"]
                    if r.shape != (40*n, 6):
                        raise ValueError("missing ready records")
                    diag.append(r)
        q, c = np.stack(counts, axis=1), np.stack(clocks, axis=1)
        if not (q.sum((1, 2)) == bs*8*6).all():
            raise ValueError("incomplete top-6 calls")
        metric, by_rank = clock_metrics(c, q, m, np.stack(diag, axis=1) if diag else None, second_min_gain)
        if arm == "eco" and not np.array_equal(by_rank["price"], c[..., 5]):
            raise ValueError("measured plan price disagrees with final quotas")
        if study and (not expect_peak and metric["repair_moved"].any()
                      or arm == "eco" and np.any(metric["plan_peak_us"] <= 0)):
            raise ValueError("unexpected plan or move telemetry")
        if layout is not None:
            by_layer = [placement_headroom(q[l::40], layout[l], m, arm == "eco") for l in range(40)]
            metric.update({k: np.column_stack([v[k] for v in by_layer]).reshape(-1) for k in by_layer[0]})
            if second_min_gain:
                missed = (metric["repair_evaluated"] & ~metric["second_moved"]
                          & (metric["available_one_move_gain"] >= second_min_gain))
                if missed.any():
                    raise ValueError("warm plan skipped a qualifying move on its final quotas")
        for name, values in metric.items():
            columns.setdefault(name, []).append(values.reshape(n, 40))
        for name, values in by_rank.items():
            rank_columns.setdefault(name, []).append(values.reshape(n, 40, 8))
    if steps != 1000:
        raise ValueError(f"expected 1000 measured steps in {folder}")
    columns = {k: np.concatenate(v) for k, v in columns.items()}
    if study and bool(columns["repair_evaluated"].any()) != expect_peak:
        raise ValueError(f"unexpected warm peak evaluation in {folder}")
    ranks = {k: np.concatenate(v) for k, v in rank_columns.items()}
    labels = dict(bs_per_rank=bs, arm=variant)
    overall = means(columns, **labels, calls=steps*40)
    if not np.isclose(overall["moe_us"], json.loads((folder/"row.json").read_text())["moe_us"]):
        raise ValueError("complete MoE disagrees with main table")
    layers = [means({k: v[:, l] for k,v in columns.items()}, **labels, layer=l) for l in range(40)]
    windows = [means({k: v[i:i+50] for k,v in columns.items()}, **labels, step_start=i+1)
               for i in range(0, steps, 50)]
    rank_layers = [means({k: v[:, l, r] for k,v in ranks.items()}, **labels, layer=l, rank=r)
                   for l in range(40) for r in range(8)]
    return overall, layers, windows, rank_layers


def save(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        out.writerows(rows)
    temp.replace(path)


def analyze(job, out, study=None):
    tables = ([], [], [], [])
    sizes = (study,) if study else (32, 64, 128, 256, 512)
    arms = ("rr", "eco", "eco_peak") if study else ("rr", "eco")
    deltas = []
    for bs in sizes:
        group = {}
        for arm in arms:
            complete = job / f"bs{bs}" / arm / "finished"
            if not (complete/"row.json").is_file():
                if study:
                    raise ValueError(f"missing completed study arm: {complete}")
                continue
            overall, layers, windows, rank_layers = arm_data(complete, bs, arm, study is not None)
            tables[0].append(overall)
            for table, rows in zip(tables[1:], (layers, windows, rank_layers)):
                table.extend(rows)
            group[arm] = [overall, *layers]
        for left, right in (("rr", "eco"), ("eco", "eco_peak"), ("rr", "eco_peak")):
            if left in group and right in group:
                for a,b in zip(group[left], group[right]):
                    labels = ("bs_per_rank", "arm", "calls", "layer")
                    delta = {f"delta_{k}": b[k] - a[k] for k in b if k in a and k not in labels}
                    deltas.append(dict(bs_per_rank=bs, reference=left, candidate=right,
                                       layer=b.get("layer","all"), moe_change_pct=100*(b["moe_us"]/a["moe_us"]-1), **delta))
    if not deltas:
        raise ValueError("no completed RR/ECO comparison yet")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("summary","layers","windows50","rank_layers","differences"), (*tables, deltas)):
        save(out / f"{name}.csv", rows)
    if not study:
        paired = {d["bs_per_rank"] for d in deltas}
        eligible = [r for r in tables[0] if r["arm"] == "eco" and r["bs_per_rank"] in paired & {128,256}]
        if eligible:
            winner = max(eligible, key=lambda r:r["routed_gap_us"]/r["moe_us"])
            (out/"study-bs.txt").write_text(f"{winner['bs_per_rank']}\n")
    for row in tables[0]:
        print(f"BS{row['bs_per_rank']} {row['arm']}  MoE {row['moe_us']:.2f} us  "
              f"routed max {row['routed_peak_us']:.2f} us  mean {row['routed_mean_us']:.2f} us  "
              f"gap {row['routed_gap_us']:.2f} us")


def compare_second(job, out):
    """Compare one new run with the published single-move control on CPU."""
    archive = (Path(__file__).resolve().parents[2] / "docs/trace_executor_20261119"
               / "sm90_ep8_live_headroom_peak_move_results/trial")
    if (archive / "measurement.sha").read_text().strip() != "0bfd3f6048acd61cf7cee36b42b61227634851d2":
        raise ValueError("unexpected one-move reference revision")
    ref_arm = archive / "bs256/eco_peak"
    measured = job / "bs256/eco_peak2/finished"
    control = json.loads((ref_arm / "run.json").read_text())
    candidate = json.loads((measured / "run.json").read_text())
    for key in ("bs_per_rank", "global_streams", "arm", "prompt_min", "prompt_max"):
        if candidate[key] != control[key]:
            raise ValueError(f"candidate differs from one-move control: {key}")
    controls = sorted(control["setup"], key=lambda r: r["rank"])
    observed = sorted(candidate["setup"], key=lambda r: r["rank"])
    for a, b in zip(controls, observed):
        if any(a[k] != b[k] for k in ("rank", "m", "slots", "price", "geometry", "tail_l1")):
            raise ValueError("compiled candidate geometry or price differs from one-move control")

    overall, layers, windows, rank_layers = arm_data(measured, 256, "eco_peak2", study=True)
    out.mkdir(parents=True, exist_ok=True)
    differences = []
    for table, key, rows in (("summary", None, [overall]), ("layers", "layer", layers),
                             ("windows50", "step_start", windows)):
        with (archive / "analysis" / f"{table}.csv").open() as f:
            historical = {r[key] if key else "all": r for r in csv.DictReader(f)
                          if r["arm"] == "eco_peak" and r["bs_per_rank"] == "256"}
        if set(historical) != {str(r[key]) if key else "all" for r in rows}:
            raise ValueError(f"incomplete reference {table}")
        for r in rows:
            index = str(r[key]) if key else "all"
            prev = historical[index]
            old_excess = 100 * (float(prev["routed_peak_us"]) / float(prev["routed_mean_us"]) - 1)
            excess = 100 * (r["routed_peak_us"] / r["routed_mean_us"] - 1)
            old_moe = float(prev["moe_us"])
            differences.append(dict(group=key or "overall", index=index,
                                    reference_moe_us=old_moe, candidate_moe_us=r["moe_us"],
                                    delta_moe_us=r["moe_us"]-old_moe, moe_change_pct=100*(r["moe_us"]/old_moe-1),
                                    reference_routed_excess_pct=old_excess, candidate_routed_excess_pct=excess,
                                    delta_routed_excess_pp=excess-old_excess,
                                    delta_plan_us=r["plan_peak_us"]-float(prev["plan_peak_us"]),
                                    delta_ready_wait_us=r["graph_slow_ready_wait_us"]-float(prev["graph_slow_ready_wait_us"])))
        save(out / f"{table}.csv", rows)
    save(out / "rank_layers.csv", rank_layers)
    save(out / "comparison.csv", differences)
    print(f"BS256/rank, one new arm vs archived one-move ECO8: {differences[0]}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("out", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--study", type=int, choices=(128,256))
    mode.add_argument("--second-peak", action="store_true")
    args = cli.parse_args()
    if args.second_peak:
        compare_second(args.job, args.out)
    else:
        analyze(args.job, args.out, args.study)
