"""GLM-DSA TP8 decoder adapter and fixed-address telemetry for the three GC arms."""

import os
import time

from functools import wraps
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from glm53_weights import GlmWeights
from glm53_matrix import BS, COUNT_FIRST, FAST_GRID, SUMMARY_FIVE, OFFLOAD_GIB, SEGMENT_STEPS, ORDERED_START, PEAK_TWO, PERFORMANCE_PAIR, SHARED_PREFETCH, SOURCE

RAW_UPSTREAM = os.getenv("GLM_RAW_NATUREAL") == "1"
ROOT = Path(os.environ["GLM_RUN"])
ARM = os.environ["GLM_ARM"]
LABEL = os.getenv("GLM_ARM_LABEL", ARM)
MODEL = Path(os.environ["GLM_MODEL"])
LAYERS = tuple(range(3, 78))
SAMPLE = () if SUMMARY_FIVE else (8, 20, 32)
STEPS = 1000
STATE = None


def translate(weights, observed=None):
    for name, tensor in weights:
        routed = ".mlp.experts." in name
        if routed and observed is not None:
            observed.add(int(name.split(".mlp.experts.", 1)[1].split(".", 1)[0]))
        if name.endswith(".scale"):
            if tensor.dtype != torch.float8_e8m0fnu:
                raise ValueError(f"expected UE8M0 for {name}")
            if routed:
                name = name[:-6] + ".weight_scale"
                tensor = tensor.view(torch.uint8)
            else:
                name = name[:-6] + ".weight_scale_inv"
                tensor = tensor.float()
        elif routed and name.endswith(".weight"):
            if tensor.dtype != torch.int8:
                raise ValueError(f"unexpected routed payload {name}")
            tensor = tensor.view(torch.uint8)
        yield name, tensor


def slot_tables(row):
    from gc_moe.eco.meta_sm90 import reorder_single_copy_first

    row, _ = reorder_single_copy_first(row, 8)
    ids = [np.flatnonzero(row == e) for e in range(256)]
    counts = np.array(list(map(len, ids)), dtype=np.int32)
    inverse = np.zeros((256, max(65, len(row) - 256 + 1)), dtype=np.int32)
    for i, slots in enumerate(ids):
        inverse[i, : len(slots)] = slots
    return row, inverse, counts


def eco_meta(placement):
    from gc_moe.eco.meta_sm100 import build_eco_meta_sm100
    if LABEL == "eco8_canonical":
        return build_eco_meta_sm100(placement, 8, 256, canonical_scan=True)
    return build_eco_meta_sm100(placement, 8, 256, combine_masks=LABEL == "eco8_combine")


class Decode:
    def __init__(self, model):
        from gc_moe import get_block_m_for_gc_moe, get_symm_buffer_for_gc_moe
        from vllm.distributed import get_tp_group
        from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE

        self.group = get_tp_group().device_group
        self.rank = dist.get_rank(self.group)
        from glm53_matrix import SLOT_BUDGETS, placement_file

        slot_budgets = os.getenv("GLM_SLOT_BUDGETS") == "1"
        extra = SLOT_BUDGETS[LABEL] if slot_budgets else None
        self.plan = None if ARM == "vanilla" else np.load(placement_file(ROOT, extra), allow_pickle=False)
        self.slots = 32 if self.plan is None else self.plan.shape[1] // 8
        shapes = ((75, 8 * (32 + extra)),) if slot_budgets else ((75, 320), (75, 288))
        if self.plan is not None and self.plan.shape not in shapes:
            raise ValueError("invalid GLM EPLB capacity")
        p = self.slots * 8
        if dist.get_world_size(self.group) != 8 or torch.cuda.get_device_capability()[0] != 10:
            raise ValueError("expected eight Blackwell ranks")
        self.buf = get_symm_buffer_for_gc_moe(self.group, p, SOURCE, 8, 6144, 2048, 1, eco=ARM == "eco")
        if not RAW_UPSTREAM and self.buf.trace_level != (1 if SUMMARY_FIVE else 2):
            raise ValueError("formal GLM cohort trace level mismatch")
        self.bm = get_block_m_for_gc_moe(
            8, 256 if ARM == "eco" else p, self.buf.num_max_tokens_per_rank, SOURCE, 8
        )
        self.reader = GlmWeights(MODEL)
        self.bank, self.maps, self.samples = {}, {}, {}
        if RAW_UPSTREAM:
            from glm53_natureal import UpstreamTelemetry
            self.upstream = UpstreamTelemetry(self.buf, self.slots)
            self.bm = int(os.environ["GC_MOE_ECO_BLOCK_M"])
            row = self.plan[0]
        else:
            row, inv, ct = slot_tables(np.arange(p) % 256)
        self.initial_layout = row.copy()
        load_start = time.monotonic()
        for layer in LAYERS:
            mlp = model.model.layers[layer].mlp
            if not isinstance(mlp, DeepseekV2MoE):
                raise TypeError(f"GLM layer {layer} did not resolve to a routed layer")
            if not any(
                type(getattr(module, "quant_method", None)).__name__ == "Mxfp4MoEMethod"
                for module in mlp.modules()
            ):
                raise ValueError(f"prefill layer {layer} did not select the MXFP4 loader")
            if RAW_UPSTREAM:
                row = self.plan[layer - 3]
                self.maps[layer] = self.upstream.prepare(row)
            elif SUMMARY_FIVE and self.plan is not None:
                # All RR/ECO arms replay the native statistics and measurement banks.
                # Their fitted placement already exists before model load.
                row, inv, ct = slot_tables(self.plan[layer - 3])
                if not np.array_equal(row, self.plan[layer - 3]):
                    raise ValueError("installed layer lost its single-copy prefix")
            self.bank[layer] = self.reader.load_gc(layer, row.reshape(8, -1)[self.rank])
            if ARM != "vanilla" and not RAW_UPSTREAM:
                self.maps[layer] = [torch.as_tensor(a, device="cuda") for a in (inv, ct)]
            if ARM == "eco" and not RAW_UPSTREAM:
                initial = eco_meta(row)
                final = initial if SUMMARY_FIVE else eco_meta(self.plan[layer - 3])
                meta = torch.zeros(max(len(initial), len(final)), dtype=torch.int32, device="cuda")
                meta[: len(initial)].copy_(torch.from_numpy(initial))
                self.maps[layer] += [meta, torch.zeros(p + 256, dtype=torch.int16, device="cuda")]
            mlp.forward = self.wrapper(mlp, layer)
            if self.rank == 0 and (layer % 10 == 0 or layer == 77):
                print(f"[GLM GC weights] layer {layer} / 77", flush=True)
        torch.cuda.synchronize()
        self.gc_load_seconds = time.monotonic() - load_start
        self.reader.close()
        self.pos = torch.zeros(1, device="cuda", dtype=torch.long)
        self.on = torch.zeros_like(self.pos)
        shape = (STEPS + 1, 75, SOURCE, 8)
        if not PERFORMANCE_PAIR:
            self.tags = torch.full((STEPS + 1, 75), -1, device="cuda", dtype=torch.int32)
        if not PERFORMANCE_PAIR or (FAST_GRID and ARM == "vanilla"):
            self.ids = torch.empty(shape, device="cuda", dtype=torch.int32)
            self.gates = torch.empty(shape, device="cuda", dtype=torch.float32)
        if ARM == "vanilla":
            self.ref_i, self.ref_w = self.ids, self.gates
        else:
            self.ref_i = torch.zeros(shape, device="cuda", dtype=torch.int32)
            self.ref_w = torch.zeros(shape, device="cuda", dtype=torch.float32)
        self.recv = torch.empty((STEPS + 1, 75, self.slots), dtype=torch.int32, device="cuda")
        self.clocks = torch.empty((STEPS + 1, 75, 21), dtype=torch.int64, device="cuda")
        if COUNT_FIRST:
            self.count_ticks = torch.empty((STEPS + 1, 75, 2), dtype=torch.int64, device="cuda")
        if ORDERED_START:
            self.gate_starts = torch.empty((STEPS + 1, 75), dtype=torch.int64, device="cuda")
        self.quota = torch.empty_like(self.recv) if ARM == "eco" and not PERFORMANCE_PAIR else None
        self.rows = torch.arange(SOURCE, device="cuda")
        tile_rows = self.rows.remainder(self.bm)
        self.shared_rows = self.rows // self.bm * 128 + tile_rows.remainder(32) * 4 + tile_rows // 32
        self.full_replays = 0
        self.setup_complete = False
        if RAW_UPSTREAM:
            self.upstream.prepare_graphs(self.buf, self.bank, self.maps, SOURCE)

    def place(self):
        from glm53_relocate import relocate

        for layer in LAYERS:
            row, inv, ct = slot_tables(self.plan[layer - 3])
            if not np.array_equal(row, self.plan[layer - 3]):
                raise ValueError("placement lost single-copy prefix")
            relocate(self.bank[layer][0], self.initial_layout, row, self.group)
            for dst, src in zip(self.maps[layer][:2], (inv, ct)):
                dst.copy_(torch.from_numpy(src))
            if ARM == "eco":
                meta = eco_meta(row)
                self.maps[layer][2][: len(meta)].copy_(torch.from_numpy(meta))
                self.maps[layer][3].zero_()

    def wrapper(self, mlp, layer):
        from gc_moe import fp8_fp4_gc_moe
        if not RAW_UPSTREAM:
            from gc_moe.eco.measurement import HEADER, snapshot
        from gc_moe.layout.gc_moe import ECO_SIGNAL_OFFSETS, SIGNAL_OFFSETS
        from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
            grouped_topk,
        )

        original = mlp.forward

        @wraps(original)
        def invoke(hidden_states, already_sequence_parallel=False):
            # In vLLM DSA TP8/DP1 the next layer performs a fused TP sum.
            # Each source returns its own rows once; the sum reconstructs the batch.
            local = already_sequence_parallel
            if self.setup_complete or hidden_states.shape[0] != (SOURCE if local else BS):
                return original(hidden_states, already_sequence_parallel=local)
            if bool(mlp.is_sequence_parallel) != local:
                raise ValueError("unexpected DSA sequence-parallel contract")
            x = hidden_states if local else hidden_states.narrow(0, self.rank * SOURCE, SOURCE)
            logits = mlp.gate(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            w, ids = grouped_topk(
                x,
                logits,
                8,
                True,
                1,
                1,
                scoring_func="sigmoid",
                routed_scaling_factor=2.5,
                e_score_correction_bias=mlp.gate.e_score_correction_bias,
            )
            col = layer - 3
            idx = torch.where(self.on.bool(), self.pos.clamp(max=STEPS), STEPS)
            if not PERFORMANCE_PAIR or (FAST_GRID and ARM == "vanilla"):
                self.ids[:, col].index_copy_(0, idx, ids.int().unsqueeze(0))
                self.gates[:, col].index_copy_(0, idx, w.float().unsqueeze(0))
            if ARM != "vanilla":
                ids = torch.where(self.on.bool(), self.ref_i[:, col].index_select(0, idx)[0], ids)
                w = torch.where(self.on.bool(), self.ref_w[:, col].index_select(0, idx)[0], w)
            buf = self.buf
            if ARM == "rr":
                inv, ct = self.maps[layer]
                copy = (self.rows[:, None] * 23333 + self.rank) % ct[ids.long()]
                ids = inv[ids.long(), copy.long()]
            blocks = x.view(SOURCE, -1, 32)
            raw = blocks.abs().float().amax(-1).clamp_min(1e-4) / 448.0
            bits = raw.view(torch.int32)
            exp = ((bits >> 23) + (bits.bitwise_and(0x7FFFFF) != 0)).clamp(1, 254)
            sf = (exp << 23).view(torch.float32)
            quant = (blocks * sf.reciprocal().unsqueeze(-1)).to(torch.float8_e4m3fn).reshape_as(x)
            packed = exp.to(torch.uint8).contiguous().view(torch.int32)
            buf.x[:SOURCE].copy_(quant)
            buf.x_sf[:SOURCE].copy_(packed)
            buf.shared_l1_acts_sf.index_copy_(0, self.shared_rows, packed)
            buf.topk_idx[:SOURCE].copy_(ids)
            buf.topk_weights[:SOURCE].copy_(w)
            if RAW_UPSTREAM:
                y = self.upstream.launch(layer)
            else:
                routed, shared = self.bank[layer]
                opts = {}
                if ARM == "eco":
                    opts.update(
                        eco_meta=self.maps[layer][2], eco_state=self.maps[layer][3], eco_logical_experts=256
                    )
                y = torch.empty_like(x)
                fp8_fp4_gc_moe(
                    y, *routed, buf, shared_l1_weights=shared[0], shared_l2_weights=shared[1],
                    shared_recipe=(1, 128, 128), **opts,
                )
            if RAW_UPSTREAM:
                self.upstream.save(col, idx)
                if layer in SAMPLE and torch.cuda.is_current_stream_capturing():
                    self.samples[layer] = True
            else:
                head = buf.trace_header[: HEADER * 8].view(torch.int64)
                counts = buf.trace_header[HEADER * 8 :].view(torch.int32)[: self.slots]
                if COUNT_FIRST:
                    ticks = buf.buffer.narrow(0, SIGNAL_OFFSETS["count_row_ticks"], 16).view(torch.int64)
                    self.count_ticks[:, col].index_copy_(0, idx, ticks.unsqueeze(0))
                if ORDERED_START:
                    gate_start = buf.buffer.narrow(0, SIGNAL_OFFSETS["first_gate_ns"], 8).view(torch.int64)
                    self.gate_starts[:, col].index_copy_(0, idx, gate_start)
                self.clocks[:, col].index_copy_(0, idx, head[:21].unsqueeze(0))
                self.recv[:, col].index_copy_(0, idx, counts.unsqueeze(0))
                if not PERFORMANCE_PAIR:
                    self.tags[:, col].index_fill_(0, idx, layer)
                if self.quota is not None:
                    off = buf.layout.eco_base + ECO_SIGNAL_OFFSETS["eco_quota"] + 4 * self.rank * self.slots
                    quotas = buf.buffer.narrow(0, off, self.slots * 4).view(torch.int32)
                    self.quota[:, col].index_copy_(0, idx, quotas.unsqueeze(0))
                if layer in SAMPLE and torch.cuda.is_current_stream_capturing():
                    self.samples[layer] = snapshot(buf)
                    if COUNT_FIRST:
                        self.samples[layer]["count_row_ticks"] = ticks.clone()
                    if ORDERED_START:
                        self.samples[layer]["gate_start_ns"] = gate_start.clone()
            if SUMMARY_FIVE and torch.cuda.is_current_stream_capturing():
                self.samples[layer] = True
            if layer == 77:
                self.pos.add_(self.on)
            if local:
                return y
            out = torch.zeros_like(hidden_states)
            out.narrow(0, self.rank * SOURCE, SOURCE).copy_(y)
            return out

        return invoke


def install():
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32ForCausalLM

    original = DeepseekV32ForCausalLM.load_weights

    @wraps(original)
    def load(model, weights):
        global STATE
        start = time.monotonic()
        observed = set()
        result = original(model, translate(weights, observed))
        torch.cuda.synchronize()
        stock_seconds = time.monotonic() - start
        STATE = Decode(model)
        if os.getenv("GLM_COMPACT_B128") == "1" or (FAST_GRID and OFFLOAD_GIB):
            # Drop free packing slabs before vLLM allocates the contiguous KV store.
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            print(f"[GLM HBM] after GC packing rank={STATE.rank} free={free} total={total}", flush=True)
        STATE.stock_load_seconds = stock_seconds
        STATE.stock_expert_ids = sorted(observed)
        print(f"[GLM load] rank={STATE.rank} vLLM read {len(observed)}/256 routed expert IDs, "
              f"vLLM={stock_seconds:.1f}s GC={STATE.gc_load_seconds:.1f}s", flush=True)
        return result

    DeepseekV32ForCausalLM.load_weights = load


install()


class GlmWorker:
    def glm_setup(self):
        from fixed_tokens import install as install_tokens

        s = STATE
        if s is None or set(s.samples) != set(LAYERS if SUMMARY_FIVE else SAMPLE):
            raise RuntimeError(
                "GLM hooks did not reach all sampled decoder layers in the captured graph"
            )
        s.setup_complete = True
        capacity = 4000 if SEGMENT_STEPS == 500 else 2400
        self.reference = install_tokens(self.model_runner, ROOT, capacity=capacity, audit=not PERFORMANCE_PAIR)
        if SEGMENT_STEPS == 500:
            for segment in (1, 2, 3):
                self.reference.keys.update({f"req{i}-s{segment}": i for i in range(BS)})
        stock_uva = sum(p.numel() * p.element_size() for p in self.model_runner.model.parameters()
                        if getattr(p, "_vllm_is_uva_offloaded", False))
        if OFFLOAD_GIB and not stock_uva:
            raise ValueError("large GLM cohort requires the stock prefill weights in vLLM UVA")
        self.phase = None
        mgr = self.model_runner.cudagraph_manager
        original = mgr.run_fullgraph

        @wraps(original)
        def replay(*a, **kw):
            result = original(*a, **kw)
            if self.phase:
                s.full_replays += 1
            return result

        mgr.run_fullgraph = replay
        from gc_moe.eco.plan import eco_unit_config
        from gc_moe.runtime.gc_moe import get_context

        ctx = get_context(num_ranks=8)
        if RAW_UPSTREAM:
            return s.upstream.setup(s, ctx, stock_uva)
        return {
            "rank": s.rank,
            "slots": s.slots,
            "block_m": s.bm,
            "gpu": str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
            "dispatch_sms": ctx.dispatch_sms,
            "compute_sms": ctx.compute_sms,
            "roles": ctx.ep8_roles,
            **({"eager_combine": ctx.last_eager_combine, "fused_dispatch": ctx.last_fused_dispatch}
               if os.getenv("GLM_PORT_PAIR") or (SUMMARY_FIVE and ARM == "eco") else {}),
            **({"count_first_active": ctx.last_count_first[0]} if COUNT_FIRST else {}),
            **({"shared_prefetch_active": ctx.last_compute_prefetch[0]} if SHARED_PREFETCH or (FAST_GRID and ARM == "eco") else {}),
            **({"self_route_active": getattr(ctx, "last_self_route", False)} if os.getenv("GLM_SELF_ROUTE_REFERENCE") else {}),
            "trace_level": s.buf.trace_level,
            **({"trace_capacity": s.buf.trace_capacity} if SUMMARY_FIVE else {}),
            "stock_load_seconds": s.stock_load_seconds,
            "stock_expert_ids": s.stock_expert_ids,
            "gc_load_seconds": s.gc_load_seconds,
            "stock_uva_bytes": stock_uva,
            "eco_unit": eco_unit_config(8, s.bm, (s.slots - 32) * 8) if ARM == "eco" else None,
        }

    def glm_kv_capacity(self):
        # Read scheduler-sized blocks (not the attention backend's kernel sub-blocks).
        # Prefix sharing is off and these GLM groups retain full token histories.
        from glm53_matrix import required_kv_blocks

        runner = self.model_runner
        states = runner.req_states
        slots = list(states.req_id_to_index.values())
        if len(slots) != BS or states.num_speculative_steps:
            raise ValueError("KV sizing requires the complete greedy cohort")
        lengths = states.total_len.gpu.cpu()[slots].tolist()
        groups = runner.kv_cache_config.kv_cache_groups
        sizes = [g.kv_cache_spec.block_size for g in groups]
        scales = [p for name, p in runner.model.named_parameters()
                  if name.rsplit(".", 1)[-1] in ("w13_weight_scale", "w2_weight_scale")
                  and getattr(p, "_vllm_is_uva_offloaded", False)]
        return dict(rank=STATE.rank, kv_budget_bytes=int(runner.vllm_config.cache_config.kv_cache_memory_bytes),
                    kv_dtype=str(runner.vllm_config.cache_config.cache_dtype),
                    group_block_sizes=sizes, available_blocks=int(runner.kv_cache_config.num_blocks),
                    required_blocks=required_kv_blocks(lengths, sizes, SEGMENT_STEPS),
                    longest_at_start=max(lengths), free_bytes=torch.cuda.mem_get_info()[0],
                    stock_uva_scale_bytes=sum(p.numel()*p.element_size() for p in scales))

    def glm_begin(self, phase):
        s = STATE
        if ARM != "vanilla":
            if phase == "measure" and not RAW_UPSTREAM and not SUMMARY_FIVE:
                s.place()
            path = ROOT / f"{phase}-reference-{s.rank}.pt"
            ri, rw = torch.load(path, weights_only=True, map_location="cpu", mmap=PERFORMANCE_PAIR)
            for dst, src in ((s.ref_i[:-1], ri), (s.ref_w[:-1], rw)):
                if dst.shape != src.shape or dst.dtype != src.dtype:
                    raise ValueError("reference bank incompatible")
                dst.copy_(src)
        if ARM == "eco" and not RAW_UPSTREAM:
            for state in s.maps.values():
                state[3].zero_()
        if not PERFORMANCE_PAIR and os.getenv("GLM_REFIT4") == "1":
            self.reference.source_batch = SOURCE
            self.reference.source_rank = s.rank
            self.reference.source_steps = 0
            self.reference.audit_source = True
        if FAST_GRID:
            self.source_slices = []
            self._sample_source_slice()
        self.phase = phase
        if not PERFORMANCE_PAIR:
            self.start_positions = self.reference.positions.clone()
        self.prefill_diff = 0
        if not PERFORMANCE_PAIR and phase == "stats" and ARM != "vanilla":
            mask = (
                torch.arange(self.reference.native.shape[1], device="cuda")[None, :]
                < self.start_positions[:, None]
            )
            self.prefill_diff = int(
                ((self.reference.native != self.reference.table) & mask).sum().item()
            )
        if s.rank == 0:
            print(f"[GLM] {LABEL} {phase}: continuing with this engine's resident KV", flush=True)
        s.full_replays = 0
        if not PERFORMANCE_PAIR:
            s.tags.fill_(-1)
        s.pos.zero_()
        s.on.fill_(1)
        torch.cuda.synchronize()
        return True

    def _sample_source_slice(self):
        ref = self.reference
        ref.audit_source_once = ref.audit_source = True
        ref.source_members = None
        ref.source_steps = 0
        ref.source_batch, ref.source_rank = SOURCE, STATE.rank

    def _save_source_slice(self):
        ref = self.reference
        if ref.source_steps != 1 or ref.source_members is None:
            raise ValueError("missing source ownership sample")
        self.source_slices.append(list(ref.source_members))

    def glm_segment_pause(self):
        s = STATE
        if self.phase not in ("stats", "measure") or s.pos.item() != 500 or s.full_replays != 500:
            raise ValueError("cannot renew KV before 500 full replays")
        self._save_source_slice()
        self.paused_phase, self.phase = self.phase, None
        s.on.zero_()
        self.warm = [row[3].clone() for row in s.maps.values()] if ARM == "eco" else []
        torch.cuda.synchronize()

    def glm_segment_resume(self, phase):
        s = STATE
        if phase != self.paused_phase or s.pos.item() != 500 or s.full_replays != 500:
            raise ValueError("KV renewal advanced the decode measurement")
        for row, saved in zip(s.maps.values(), self.warm):
            row[3].copy_(saved)
        self.warm = []
        self._sample_source_slice()
        self.phase = phase
        s.on.fill_(1)
        torch.cuda.synchronize()

    def glm_check_upstream(self):
        from glm53_natureal import rank_span
        s = STATE
        if self.phase != "stats" or s.pos.item() != 1:
            raise ValueError("missing first upstream replay")
        spans = rank_span(s.upstream.ticks[0].cpu().numpy())
        return dict(rank=s.rank, max_us=float(spans.max()),
                    tokens=s.upstream.counts[0].sum(-1).cpu().tolist())

    def glm_check_shared_prefetch(self):
        from glm53_shared_prefetch import replay_layer
        return replay_layer(STATE, count_first=COUNT_FIRST, port=os.getenv("GC_MOE_SM100_ECO_PORT"))

    def glm_check_start(self):
        from glm53_ordered_start import check_order

        # First existing statistics step, before committing the node to 2,000 steps.
        s = STATE
        if self.phase != "stats" or s.pos.item() != 1:
            raise ValueError("expected first full statistics replay")
        if COUNT_FIRST:
            from glm53_count_first import check
            return check(s.clocks[0].cpu().numpy(), s.count_ticks[0].cpu().numpy())
        return check_order(s.clocks[0].cpu().numpy(), s.gate_starts[0].cpu().numpy())

    def glm_profile(self, start):
        from eco_trace import ProfileWindow, save_sample

        s = STATE
        if start:
            self.window = ProfileWindow()
        else:
            folder = ROOT / LABEL / "perfetto"
            ticks = self.window.finish(folder / f"step0002-rank{s.rank}.kineto.json")
            if RAW_UPSTREAM:
                np.save(folder / f"anchors-rank{s.rank}.npy", ticks)
                del self.window
                return True
            for layer, sample in s.samples.items():
                if not PERFORMANCE_PAIR and (not torch.equal(sample["counts"], s.recv[1, layer - 3])
                                            or not torch.equal(sample["clocks"], s.clocks[1, layer - 3])):
                    raise ValueError("captured sample differs from replay 2 archive")
                save_sample(sample, ticks, folder, rank=s.rank, step=2, layer=layer, block_m=s.bm, peak_two=PEAK_TWO or (FAST_GRID and ARM == "eco"))
            del self.window
        return True

    def glm_end(self):
        s = STATE
        s.on.zero_()
        if (
            int(s.pos.item()) != STEPS
            or s.full_replays != STEPS
            or (not PERFORMANCE_PAIR and not torch.equal(s.tags[:-1], torch.arange(3, 78, device="cuda").expand(STEPS, -1)))
        ):
            raise ValueError(f"missing calls: steps={s.pos.item()} full_replays={s.full_replays}")
        phase = self.phase
        self.phase = None
        folder = ROOT / LABEL
        if PERFORMANCE_PAIR:
            if FAST_GRID and ARM == "vanilla":
                torch.save((s.ids[:-1].cpu(), s.gates[:-1].cpu()), ROOT / f"{phase}-reference-{s.rank}.pt")
                if phase == "stats":
                    np.savez(folder / f"stats-rank{s.rank}.npz", counts=s.recv[:-1].cpu().numpy())
            if RAW_UPSTREAM and phase == "measure":
                s.upstream.archive(folder, s.rank)
            elif phase == "measure":
                clocks = s.clocks[:-1].cpu().numpy()
                extra = {}
                if COUNT_FIRST:
                    extra["count_row_ticks"] = s.count_ticks[:-1].cpu().numpy()
                if ORDERED_START:
                    extra["gate_start_ns"] = s.gate_starts[:-1].cpu().numpy()
                if PEAK_TWO or (FAST_GRID and ARM == "eco"):
                    from glm53_peak_repair import unpack_repairs
                    extra["repairs"] = unpack_repairs(clocks, s.bm + 249 + 89)
                np.savez(folder / f"measure-rank{s.rank}.npz", counts=s.recv[:-1].cpu().numpy(),
                         clocks=clocks, bm=s.bm, **extra)
            result = {"boundary": {"kv_mode": "in_process"}, "full_replays": s.full_replays}
            if FAST_GRID:
                self._save_source_slice()
                result["source_slices"] = self.source_slices
            return result
        ids, gates = s.ids[:-1].cpu(), s.gates[:-1].cpu()
        if ARM == "vanilla":
            torch.save((ids, gates), ROOT / f"{phase}-reference-{s.rank}.pt")
        differs = (0, 0)
        if ARM != "vanilla":
            # The live banks have already been copied to host. Check reference
            # blocks outside timing without materializing a full int64 CUDA reduction.
            differs = tuple(sum(torch.count_nonzero(live[i:i+32] != ref[i:i+32].cpu()).item()
                                for i in range(0, STEPS, 32))
                            for live, ref in ((ids, s.ref_i[:-1]), (gates, s.ref_w[:-1])))
        actual = s.recv[:-1].cpu().numpy()
        if s.quota is not None and not torch.equal(s.recv[:-1], s.quota[:-1]):
            raise ValueError("ECO pull counts differ from plan quotas")
        if not torch.equal(
            self.reference.positions - self.start_positions, torch.full_like(self.start_positions, STEPS)
        ):
            raise ValueError("incomplete per-request feedback")
        ix = self.start_positions[:, None] + torch.arange(STEPS, device="cuda")
        native = self.reference.native.gather(1, ix)
        native_diff = (
            0 if ARM == "vanilla" else int((native != self.reference.table.gather(1, ix)).sum().item())
        )
        np.savez_compressed(
            folder / f"{phase}-rank{s.rank}.npz",
            counts=actual,
            clocks=s.clocks[:-1].cpu().numpy(),
            bm=s.bm,
            native=native.cpu().numpy(),
        )
        ownership = {}
        if os.getenv("GLM_REFIT4") == "1":
            self.reference.audit_source = False
            if self.reference.source_steps != STEPS or len(self.reference.source_members or ()) != SOURCE:
                raise ValueError("incomplete independent source requests")
            ownership.update(source_requests=list(self.reference.source_members), source_steps=self.reference.source_steps)
        return {
            **ownership,
            "boundary": {"kv_mode": "in_process"},
            "batch_order": self.reference.batch_hash.hexdigest(),
            "full_replays": s.full_replays,
            "raw_gate_id_diff": differs[0],
            "raw_gate_weight_diff": differs[1],
            "native_top1_diff": native_diff,
            "prefill_native_diff": self.prefill_diff,
        }
