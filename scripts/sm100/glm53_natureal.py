"""Host adapter for unmodified Natureal GLM ECO and its device probe, EP8/BS64."""
import importlib.util
import json
import os
from pathlib import Path
from functools import lru_cache

import numpy as np

SHA = "64a95643adb15c1cc921c3d7e3ee48f35a4072a3"
REPO = Path(__file__).resolve().parents[2]
HISTORY = REPO / "docs/sm100_megamoe/glm53_formal_results/formal.b64-fjrShEpV"
CLOCK_MASK = (1 << 32) - 1


@lru_cache(maxsize=1)
def host_packer():
    # Only the base host packing convention is shared with the historic harness.
    path = REPO / "source/gc_moe/eco/meta_sm90.py"
    spec = importlib.util.spec_from_file_location("glm53_host_meta", path)
    host = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)
    return host


def host_metadata(row, unit_section):
    host = host_packer()
    ordered, _ = host.reorder_single_copy_first(row, 8)
    if not np.array_equal(ordered, row) or len(row) != 320:
        raise ValueError("GLM placement needs 40 slots/rank with single copies first")
    core = host.build_eco_meta(row, 8, 256)
    copies = core[16:16+256*16].view(np.uint16)
    copies[copies == host.K_EMPTY] = 0xffff
    core[:5] = (0x45434f31, 256, 320, 8, 32)
    core[14:16] = (2, len(core))
    assert len(core) % 4 == 0
    section = unit_section(row, 8, 256).astype(np.int32)
    return np.concatenate((core, section)), bool(section[3])


class UpstreamTelemetry:
    def __init__(self, buf, slots):
        import torch
        from gc_moe.layout.gc_moe import ECO_SIGNAL_OFFSETS, ECO_TRACE_RING_FIELDS, SIGNAL_OFFSETS, MAX_EXPERTS

        offset = (buf.layout.eco_base + ECO_SIGNAL_OFFSETS["eco_trace_ring"]) // 4
        ring = buf.buffer.view(torch.int32).flatten()[offset:offset+64*ECO_TRACE_RING_FIELDS]
        self.rows = ring.reshape(64, ECO_TRACE_RING_FIELDS)[61:64]
        self.stats = torch.empty(slots, device="cuda", dtype=torch.int32)
        self.counts = torch.empty((1001, 75, slots), device="cuda", dtype=torch.int32)
        self.ticks = torch.empty((1001, 75, 4), device="cuda", dtype=torch.int32)
        self.summary = os.getenv("GLM_FIVE_SUMMARY") == "1"
        if self.summary:
            # Role 3 reads quota bank (role3_epoch - 1) & 1 for this launch.
            # The graph copies the local planned row before the next layer reuses the workspace.
            physical = slots * 8
            if 2 * physical > MAX_EXPERTS:
                raise ValueError("five-arm Hydro needs two complete quota banks")
            words = buf.buffer.view(torch.int32).flatten()
            start = (buf.layout.eco_base + ECO_SIGNAL_OFFSETS["eco_quota"]) // 4
            self.quota_banks = words[start:start + 2 * physical].view(2, 8, slots)[:, buf.rank_idx]
            epoch = SIGNAL_OFFSETS["role3_epoch"] // 4
            self.role3_epoch = words[epoch:epoch + 1]
            self.planned = torch.empty_like(self.counts)
            self.routed = torch.empty((1001, 75, 2), device="cuda", dtype=torch.int32)
        self.lean = []
        self.calls = {}
        self.captured = set()

    def prepare(self, row):
        import torch
        from gc_moe.eco.unit_ref import unit_section

        meta, eligible = host_metadata(row, unit_section)
        self.lean.append(eligible)
        return torch.from_numpy(meta).cuda()

    def prepare_graphs(self, buf, weights, metadata, tokens):
        """Prepare the very same role arguments that the pristine public API launches."""
        import torch
        from gc_moe.apis.gc_moe import validate_call
        from gc_moe.jit_kernels.impls.sm100_fp8_fp4_gc_moe import prepare_role_binaries
        from gc_moe.runtime import gc_moe as runtime

        if torch.cuda.is_current_stream_capturing() or self.calls:
            raise RuntimeError("prepare each upstream cohort once before graph capture")
        self.context = runtime.get_context(num_ranks=buf.group.size())
        for layer, (routed, shared) in weights.items():
            y = torch.empty((tokens, buf.hidden), device=self.stats.device, dtype=torch.bfloat16)
            config = validate_call(y, *routed, buf, *shared, self.stats, recipe=(1, 1, 32),
                                   activation="swiglu", activation_clamp=None, fast_math=True,
                                   shared_recipe=(1, 128, 128), activation_alpha=None, block_m_experts=256)
            binaries, args = prepare_role_binaries(
                config, y, *routed, buf._for_call(config.shared_experts), *shared, self.stats,
                self.context, eco_meta=metadata[layer], eco_state=None, eco_logical_experts=256)
            # The output address participates in _child_key. Keep y and its exact
            # arguments alive through eager warmup, outer capture and every replay.
            packed = tuple(runtime._KernelArgs(values) for values in args)
            key = runtime._child_key(binaries, packed)
            with runtime._LIBRARY_LOCK:
                if key in self.context.graphs:
                    raise RuntimeError(f"duplicate child graph for layer {layer}")
                child = runtime._ChildGraph(self.context, binaries, packed)
                self.context.graphs[key] = child
            self.calls[layer] = (y, binaries, args, key)
        print(f"[Natureal] rank={buf.rank_idx} preinstantiated {len(self.calls)} layer graphs", flush=True)

    def launch(self, layer):
        import torch

        y, binaries, args, key = self.calls[layer]
        if self.context.graphs[key].executable is None:
            raise RuntimeError(f"unprepared upstream graph for layer {layer}")
        self.rows.zero_()
        self.stats.zero_()
        # The upstream launcher appends the cached child node when capturing.
        self.context.launch(binaries, args)
        if torch.cuda.is_current_stream_capturing():
            self.captured.add(layer)
        return y

    def save(self, layer, idx):
        import torch

        # Upstream's probe rows 63, 62, 61; earliest timestamps are complemented.
        marks = torch.stack((self.rows[2, 0], self.rows[1, 0], self.rows[0, 0], self.rows[1, 11]))
        self.ticks[:, layer].index_copy_(0, idx, marks.unsqueeze(0))
        if self.summary:
            active_bank = (self.role3_epoch.long() - 1).bitwise_and(1)
            quota = self.quota_banks.index_select(0, active_bank)
            self.planned[:, layer].index_copy_(0, idx, quota)
            routed = self.rows[1, 34:36]
            self.routed[:, layer].index_copy_(0, idx, routed.unsqueeze(0))
        self.counts[:, layer].index_copy_(0, idx, self.stats.unsqueeze(0))

    def setup(self, state, ctx, stock_uva):
        import torch
        import gc_moe
        import gc_moe.runtime.gc_moe as runtime
        from gc_moe.eco.plan import eco_unit_config

        if Path(gc_moe.__file__).resolve().parent != Path(os.environ["GLM_RUN"]).resolve() / ("natureal/gc_moe" if self.summary else "upstream/gc_moe"):
            raise RuntimeError("worker imported a different GC MoE package")
        return dict(rank=state.rank, slots=state.slots, block_m=state.bm,
                    gpu=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
                    **({"trace_level": 1, "trace_capacity": 0} if self.summary else {}),
                    kernel_revision=SHA, imported_from=gc_moe.__file__,
                    loaded_roles=sorted({int(role) for role, digest in runtime._LOADED_KERNELS}),
                    dispatch_sms=ctx.dispatch_sms, compute_sms=ctx.compute_sms,
                    unit=eco_unit_config(8, state.bm, 64, int(os.environ.get("GLM_GRID_SOURCE", "64"))), lean_layers=sum(self.lean),
                    layers=len(self.lean), stock_uva_bytes=stock_uva,
                    prepared_layers=sorted(self.calls), captured_layers=sorted(self.captured),
                    settings={k:v for k,v in os.environ.items() if k.startswith("GC_MOE_")})

    def archive(self, folder, rank):
        if self.summary:
            np.savez(folder / f"measure-rank{rank}.npz", counts=self.counts[:-1].cpu().numpy(),
                     quotas=self.planned[:-1].cpu().numpy(),
                     ticks=self.ticks[:-1].cpu().numpy(), routed_ticks=self.routed[:-1].cpu().numpy())
            return
        np.savez_compressed(folder / f"upstream-rank{rank}.npz", counts=self.counts[:-1].cpu().numpy(),
                            ticks=self.ticks[:-1].cpu().numpy())


def verify_setup(workers, block_m=32):
    if sorted(w["rank"] for w in workers) != list(range(8)):
        raise ValueError("eight distinct workers required")
    for w in workers:
        if (w["block_m"], w["slots"], w["layers"], w["unit"][-1], w["kernel_revision"]) != (block_m,40,75,1,SHA):
            raise ValueError(f"upstream setup mismatch on rank {w['rank']}")
        if block_m == 64 and (w["settings"].get("GC_MOE_LEAN_PROBE") != "1"
                              or w.get("trace_level") != 1 or w.get("trace_capacity") != 0
                              or w["dispatch_sms"] != 12 or w["compute_sms"] != 136):
            raise ValueError("upstream summary probe or SM allocation mismatch")
        layers = list(range(3, 78))
        if w["prepared_layers"] != layers or w["captured_layers"] != layers:
            raise ValueError(f"incomplete full-graph capture on rank {w['rank']}")
        if w["loaded_roles"] != [1,2,3]:
            raise ValueError(f"unexpected upstream roles {w['loaded_roles']}")


def rank_span_ns(ticks):
    if np.any(ticks == 0):
        raise ValueError("missing upstream entry or combine completion timestamp")
    unsigned = ticks.view(np.uint32).astype(np.int64)
    starts = CLOCK_MASK - unsigned[..., :3]
    # Compare all entries to the same end modulo the 32-bit globaltimer.
    elapsed = (unsigned[..., 3, None] - starts) & CLOCK_MASK
    if np.any(elapsed >= 1 << 31) or np.any(elapsed == 0):
        raise ValueError("invalid upstream device clock ordering")
    return elapsed.max(-1)


def rank_span(ticks):
    return rank_span_ns(ticks) / 1000


def summary_routed(ticks, marks, active, span):
    """Check local routed endpoints against the independently timed MoE interval, in ns."""
    if marks.shape != (*active.shape, 2) or np.any(marks[active] == 0):
        raise ValueError("missing Hydro routed probes")
    u = marks.view(np.uint32).astype(np.int64)
    start, finish = CLOCK_MASK - u[..., 0], u[..., 1]
    end = ticks[..., 3].view(np.uint32).astype(np.int64)
    routed = np.where(active, (finish - start) & CLOCK_MASK, 0)
    # Signed offsets relative to combine exit are meaningful across low-32 wrap.
    half = 1 << 31
    before = -(((start - end + half) & CLOCK_MASK) - half) - span
    after = ((finish - end + half) & CLOCK_MASK) - half
    ambiguous = (routed == 0) | (routed >= half)
    bad = active & ((before > 0) | (after > 0) | ambiguous)
    good_call = ~bad.any(axis=-1)
    samples = np.argwhere(bad)
    crosses_wrap = (end < span) | (finish < start)
    audit = dict(rank_records=int(active.sum()), invalid_rank_records=len(samples),
                 duration_exceeds_span=int(np.count_nonzero(active & (routed > span))),
                 starts_before_graph=int(np.count_nonzero(active & (before > 0))),
                 ends_after_combine=int(np.count_nonzero(active & (after > 0))),
                 ambiguous_duration=int(np.count_nonzero(active & ambiguous)),
                 affected_with_visible_wrap=int(np.count_nonzero(bad & crosses_wrap)),
                 total_calls=good_call.size, valid_ep8_calls=int(good_call.sum()),
                 max_early_start_ns=int(before[active].max(initial=0)),
                 max_late_finish_ns=int(after[active].max(initial=0)), examples=[])
    for step, layer, rank in samples[:50]:
        i = (step, layer, rank)
        audit["examples"].append(dict(step=int(step)+1, layer=int(layer)+3, rank=int(rank),
            span_ns=int(span[i]), routed_ns=int(routed[i]), before_entry_ns=int(before[i]),
            after_exit_ns=int(after[i]), tick_words=ticks[i].view(np.uint32).tolist(),
            routed_words=u[i].tolist()))
    return routed, good_call, audit


def sample_traces(root, count):
    from eco_trace import calibration

    folder = root / "eco8/perfetto"
    layers = (8, 20, 32)
    positions = np.load(root / "placement-extra8.npy").reshape(75, 8, 40)
    events = {layer: [] for layer in layers}
    paths = [folder / f"step0002-rank{r}.kineto.json" for r in range(8)]
    epoch = None
    for rank, path in enumerate(paths):
        raw = json.loads(path.read_text())
        base = int(raw["baseTimeNanoseconds"])
        if epoch is None:
            epoch = base
        offset = (base - epoch) / 1000
        anchors = np.load(folder / f"anchors-rank{rank}.npy")
        timestamp, _ = calibration(path, anchors, epoch)
        kernels = [e for e in raw["traceEvents"] if e.get("cat") == "kernel" and e.get("ph") == "X"]
        with np.load(root / "eco8" / f"upstream-rank{rank}.npz") as data:
            sample = data["ticks"][1].view(np.uint32)
        for layer in layers:
            marks = sample[layer-3]
            end = int(anchors[0]) + ((int(marks[3]) - int(anchors[0])) & CLOCK_MASK)
            start = end - round(float(rank_span(marks)) * 1000)
            lo, hi = timestamp(start), timestamp(end)
            selected = [e for e in kernels if e["ts"] + offset < hi and e["ts"] + e["dur"] + offset > lo]
            if len(selected) < 3:
                raise ValueError(f"incomplete Kineto GPU kernels, layer {layer}, rank {rank}")
            events[layer].append(dict(ph="M", name="process_name", pid=rank, tid=0, args=dict(name=f"rank {rank}")))
            for e in selected:
                events[layer].append(dict(ph="X", cat="kernel", name=e["name"], ts=e["ts"]+offset,
                                          dur=e["dur"], pid=rank, tid=e["tid"]))
    for layer in layers:
        stem = f"step0002-layer{layer:02}"
        hist = json.loads((HISTORY / "eco8/perfetto" / f"{stem}.ranks.json").read_text())
        slot = count[1, layer-3]
        ids = positions[layer-3].ravel()
        old = np.array([r["slot_counts"] for r in sorted(hist, key=lambda r:r["rank"])])
        np.testing.assert_array_equal(np.bincount(ids, weights=slot.ravel(), minlength=256),
                                      np.bincount(ids, weights=old.ravel(), minlength=256))
        rows = [dict(rank=r, tokens=int(n.sum()), m_blocks=int(((n+31)//32).sum()),
                     slot_counts=n.tolist()) for r,n in enumerate(slot)]
        (folder / f"{stem}.ranks.json").write_text(json.dumps(rows))
        (folder / f"{stem}.perfetto.json").write_text(json.dumps(dict(traceEvents=events[layer])))


def report(root):
    from glm53_self_route import baseline_rows

    folder = root / "eco8"
    old = json.loads((HISTORY / "pair-phases.json").read_text())["eco8"]
    result = json.loads((folder / "result.json").read_text())
    verify_setup(result["setup"])
    spans, counts = [], []
    for r in range(8):
        with np.load(folder / f"upstream-rank{r}.npz") as data:
            if data["counts"].shape != (1000,75,40) or data["ticks"].shape != (1000,75,4):
                raise ValueError("incomplete run")
            spans.append(rank_span(data["ticks"]))
            counts.append(data["counts"])
    count = np.stack(counts, axis=2)
    tokens = count.sum(-1)
    if (count < 0).any() or not (tokens.sum(-1) == 4096).all():
        raise ValueError("incorrect EP8 slot counts")
    sample_traces(root, count)
    blocks = ((count + 31) // 32).sum(-1)
    active = (count > 0).sum(-1)
    moe = np.max(spans, axis=0)
    windows = moe.reshape(20,50,75).mean((1,2))
    delta = windows - np.array(old["moe_us_by_50_steps"])
    value = float(moe.mean())
    row = dict(moe_us=value, token_ir=float((tokens.max(-1)/tokens.mean(-1)).mean()),
               total_m=float(blocks.sum(-1).mean()), peak_m=float(blocks.max(-1).mean()),
               m_ir=float((blocks.max(-1)/blocks.mean(-1)).mean()), active_slots=float(active.sum(-1).mean()),
               peak_active=float(active.max(-1).mean()))
    references = {k:float(v["moe_us"]) for k,v in baseline_rows().items()}
    summary = dict(upstream=SHA, historical=HISTORY.name, measurements=row, historical_moe_us=references,
                   candidate_minus_eco8_us=value-references["eco8"],
                   change_pct={k:100*(value/v-1) for k,v in references.items()},
                   faster_windows=int((delta < 0).sum()), window_delta_us=delta.tolist(),
                   moe_us_by_50_steps=windows.tolist(), calls=int(moe.size),
                   timing="rank-local earliest dispatch/compute/plan probe to last combine-warp exit; max of eight",
                   historical_probe="custom trace2", upstream_probe="Natureal LEAN_PROBE")
    (root / "upstream-comparison.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import sys
    report(Path(sys.argv[1]))
