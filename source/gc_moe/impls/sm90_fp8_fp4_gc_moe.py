"""SM90 CuTe dispatch, register-A WGMMA compute and combine roles."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Int32, Int64, Uint8, Uint16, Uint32, Uint64

from ..eco import h20_valid_cost
from ..common.math import (
    abs_f32, bits_float, f32_to_bf16_bits, f32x2_to_e4m3x2_bits, round_bf16_f32,
    ue8m0_fp8_inv, ue8m0_fp8_scale_exp,
)
from ..mma.sm90 import (
    canonical_offset, decode_fragment, smem_descriptor,
    wgmma_rs_issue, wgmma_rs_k128, wgmma_rs_k32_pair, wgmma_rs_wait,
)
from ..ptx.ld_st import (
    atom_acq_rel_add_u32, atom_acq_rel_sys_add_u32, atom_add_u32, atom_max_u32_global,
    atom_min_u32_global,
    st_global_u32,
    atom_release_gpu_add_u32,
    atom_shared_add_u32, copy_global_16, ld_acquire_gpu_u32,
    ld_acquire_sys_u32_sm90 as ld_acquire_sys_u32, ld_shared_u32x4_sm90 as load_shared_u32x4, load_bf16_8, load_scale_pair,
    load_shared_4, load_shared_8, st_release_u32, store_bf16_8,
    atom_add_u64, ld_volatile_u64, st_global_u64,
    red_global_min_u64, red_global_max_u64,
)
from ..ptx.tma import (
    bulk_g2s_1d, bulk_s2g_1d, copy_arrive, copy_async_4, copy_async_16,
    copy_commit, copy_wait, tma_global_read_fence, tma_store_fence,
)
from ..ptx.utils import (
    fence_gpu, fence_sys, sync_loader, sync_math, sync_tile,
    sync_activation, sync_weight, read_globaltimer, read_smid, sync_aligned,
    elect_one_sync, matching_lanes_u32, warp_first_set_bit,
)
from ..scheduler.sm90_gc_moe import claim_sm90_task
from ..layout.sm90_gc_moe import get_role_shared_layout


@cute.jit
def cell(base: Uint64, offset: Uint64, dtype: cutlass.Constexpr):
    return cute.make_tensor(cute.make_ptr(dtype, base + offset, cute.AddressSpace.gmem,
                                         assumed_align=1), cute.make_layout((1,)))


@cute.jit
def shared_cell(slab: cute.Pointer, offset: Uint32, dtype: cutlass.Constexpr):
    return cute.make_tensor(cute.recast_ptr(slab + offset, dtype=dtype), cute.make_layout((1,)))


@cute.jit
def wait_epoch(ptr: cute.Pointer, target: Uint32, system: cutlass.Constexpr):
    # Same-order all-rank calls and the tail rendezvous prevent skipping a
    # still-needed epoch. Equality also remains valid at uint32 wraparound.
    if cutlass.const_expr(system):
        value = ld_acquire_sys_u32(ptr)
    else:
        value = ld_acquire_gpu_u32(ptr)
    while value != target:
        if cutlass.const_expr(system):
            value = ld_acquire_sys_u32(ptr)
        else:
            value = ld_acquire_gpu_u32(ptr)


@cute.jit
def wait_count(ptr: cute.Pointer, target: Uint32):
    value = ld_acquire_gpu_u32(ptr)
    while value < target:
        value = ld_acquire_gpu_u32(ptr)


class SM90GCMoERoleKernel:
    def __init__(self, config, layout, role, schedule, has_stats, routed_n_factor=1):
        self.role = role
        self.shared_phase_start = 1 if role == 8 else 0
        self.shared_phase_end = 1 if role == 4 and schedule.split_shared else 2
        self.shared_first_trace = getattr(config, "shared_dispatch_plan", False)
        self.exchange_first = bool(self.shared_first_trace and schedule.split_shared
                                   and config.plan_dispatch and config.eco_logical_experts)
        self.plan_dispatch = bool(getattr(config, "plan_dispatch", False))
        self.direct_route_scan = schedule.direct_route_scan
        self.ranks = config.ranks
        # Logical experts per rank (for stats / weight layout) vs physical slots
        # per rank (what the dispatch loop walks). They are equal unless EPLB
        # added replica slots.
        self.logical_local = config.experts // config.ranks
        self.physical = int(getattr(config, 'physical', 0) or config.experts)
        self.local = self.physical // config.ranks
        self.replicated = self.physical > config.experts
        self.capacity, self.topk = config.capacity, config.topk
        self.hidden, self.intermediate = config.hidden, config.intermediate
        self.shared_experts = config.shared_experts
        self.shared_i = config.intermediate * config.shared_experts
        # Internal l1/l2 activation SF views store RN(originalSF *64).
        # Quantization inverse and public source x_sf retain original SF.
        self.rows = config.ranks * config.capacity
        self.fast_math, self.has_stats = config.fast_math, has_stats
        self.warp_specialized = ((role == 2 and schedule.threads[1] == 384)
                                 or role in (4, 8))
        self.max_m = schedule.tile_m
        if routed_n_factor not in (1, 2) or (routed_n_factor == 2 and not (
                role == 2 and not self.warp_specialized and self.max_m == 8
                and self.hidden % 512 == 0 and self.intermediate % 256 == 0)):
            raise ValueError('invalid SM90 routed N factor for the role geometry')
        self.routed_n_factor = routed_n_factor
        self.stream_blocks = layout.stream_blocks
        self.l1_tiles = self.intermediate // (128 * routed_n_factor)
        self.l2_tiles = self.hidden // (256 * routed_n_factor)
        shared_layout = get_role_shared_layout(self.max_m, self.warp_specialized,
                                               self.routed_n_factor)
        for name in shared_layout.__dataclass_fields__:
            setattr(self, name, getattr(shared_layout, name))
        for name, spec in layout.views.items():
            setattr(self, 'off_' + name, spec.offset)
        # ── ECO (EPLB placement + online plan) ───────────────────────────
        # [ECO-SM90] role 5 is the plan CTA. `eco_logical_experts > 0` turns
        # ECO on; the plan role only exists when it is on.
        self.eco = int(getattr(config, 'eco_logical_experts', 0)) > 0
        self.tail_l1_priority = self.eco and self.stream_blocks and role in (2, 6) and config.tail_l1_priority
        self.source_inbox = self.eco and layout.source_inbox
        self.release_trace = layout.release_trace
        self.single_push = self.eco and layout.single_push
        if self.single_push:
            self.push_words = layout.views['push_state'].shape[-1]
        self.source_index_pull = self.eco and layout.source_index_pull
        self.split_exchange = self.eco and layout.split_exchange
        self.eco_logical = int(getattr(config, 'eco_logical_experts', 0))
        self.eco_wb = int(getattr(config, 'eco_wb', 0))
        self.eco_wa = int(getattr(config, 'eco_wa', 0))
        self.eco_rounds = int(getattr(config, 'eco_rounds', 1))
        self.eco_cold_rounds = int(getattr(config, 'eco_cold_rounds', 6))
        # [T17-PERLAYER] One EcoMeta row per MoE layer, matching DeepInfer's
        # per-layer `physical_to_logical_map` / `logical_count`.
        self.eco_per_layer = layout.eco_per_layer
        self.static_replicas = role == 5 and layout.static_replicas
        self.self_route = self.eco and layout.self_route and role in (1, 9)
        if self.self_route:
            # Aligned 64-token top-k tile, inverse map, cumulative counts,
            # one histogram per warp-sized chunk, and a dedicated TMA barrier.
            self.sr_chunks = 64 * self.topk // 32
            self.sr_table_bytes = 64 * self.topk * 8
            self.sr_bar_offset = (self.sr_table_bytes + 4 * (
                self.eco_logical + self.local * (1 + self.sr_chunks)) + 7) // 8 * 8
            self.sr_bytes = (self.sr_bar_offset + 16 + 127) // 128 * 128
        self.eager_combine = role == 3 and self.eco and layout.eager_combine
        self.audit_combine = self.eager_combine and layout.n_layers > 8 and 'combine_audit' in layout.views
        self.dispatch_tables = layout.dispatch_tables and role in (1, 9)
        self.first_pull_sample = layout.first_pull_sample and role == 1
        if self.static_replicas or self.self_route or self.dispatch_tables:
            self.replica_row_words = layout.views['eco_replica_index'].shape[1]
            self.replica_shared_words = self.replica_row_words - self.physical
        self.eco_meta_stride = (16 + int(getattr(config, 'eco_logical_experts', 0) or 0) * 16
                                + int(getattr(config, 'physical', 0) or 0)
                                + int(config.ranks))
        self.eco_max_copies = layout.eco_max_copies
        self.eco_hop2_rounds = int(getattr(config, 'eco_hop2_rounds', 0))
        # [ECO-SM90] GC_MOE_ECO_DEBUG dumps the cold-start intermediates so a
        # GPU run can be diffed against the CPU reference.
        import os as _os
        # [ECO-SM90] GC_MOE_ECO_NOSPLIT is a compile-time triage switch: replica
        # slots pull their whole stream without waiting for the plan. It is
        # NEVER set in a real run (it defeats the plan); it exists so the
        # plan handshake can be isolated from the split.
        self.eco_nosplit = _os.environ.get('GC_MOE_ECO_NOSPLIT') == '1'
        # [ECO-MEAS] cost-decomposition gates (compile-time, no runtime branch)
        if (self.split_exchange or self.source_index_pull or self.self_route) and self.eco_nosplit:
            raise ValueError('split exchange requires replica pulls to wait for plan readiness')
        self.eco_null_plan = bool(getattr(config, 'eco_null_plan', False))
        self.eco_no_auction = bool(getattr(config, 'eco_no_auction', False))
        # [SM-REUSE] Role 6: a helper compute kernel that lives in the
        # DISPATCH green context.  It parks until this call's pull is finished
        # (`header[9] == epoch`, published by dispatch) and then competes for
        # the same L1/L2 task queue as role 2 via `_consume_tasks`.  The point
        # is to hand the 6 dispatch SMs to compute for the GEMM phase, which is
        # where the whole call's time actually goes (pull is 12-33% of it).
        self.sm_reuse = int(getattr(config, 'sm_reuse', 0) or 0)
        # [ECO-MEAS] timeline trace: COMPILE-TIME off unless requested, so the
        # default build carries no clock read at all.
        # [ECO-TRACE] Derived from the LAYOUT, not the env: the timeline table
        # only exists when the buffer was built with `trace=True`, and a kernel
        # that wrote it otherwise would touch an offset that was never
        # reserved (that is exactly how `off_eco_tl_ctr` went missing).
        self.eco_trace = 'eco_tl' in getattr(layout, 'views', {})
        # [IR-STEP] Per-(layer, step) rank load recorded BY THE DISPATCH ROLE.
        # Compile-time off unless the layout reserved the table AND the env
        # switch is on, so the default build pays nothing.
        self.ir_step = bool(layout.ir_steps)
        self.IR_STEPS = layout.ir_steps
        # Layers per forward: the dispatch epoch advances once per layer, so
        # this is what turns an epoch into (layer, step). Must match the
        # driver's layer count (`GC_MOE_LAYERS`, default 40).
        self.n_layers = layout.n_layers
        self.long_cost = layout.long_cost
        self.sample_tiles = layout.views["sample_tiles"].shape[0] if "sample_tiles" in layout.views else 0
        self.matrix = layout.matrix
        self.eplb_window = layout.eplb_window
        # [PULL-TRACE] Independent of ECO: measures the pull phase on the
        # plain (no-replica) path too, which had no instrumentation before.
        self.fixed_route_order = layout.fixed_route_order
        self.pull_trace = layout.pull_trace
        if 'pull_tl' in layout.views:
            self.PULL_TL_SLOTS = layout.views['pull_tl'].shape[0] // self.PULL_TL_STEPS
        # [STEP-PROFILE] aligned single-step capture (see docs/trace_executor_20261119)
        self.step_profile = 'profile_slot_counts' in getattr(layout, 'views', {})
        # [PHASES] `eco_tl_step` also exists for a pull-only build now, so the
        # compute role can name the call it is serving (see the layout).
        self.has_step_clock = 'eco_tl_step' in getattr(layout, 'views', {})
        # [ECO-PULL] A/B switch for the token copy path. Default ON (TMA); set
        # GC_MOE_SM90_PULL_TMA=0 to compile the upstream 16-byte synchronous
        # loop instead. Compile-time, so the disabled build pays nothing.
        self.pull_tma = _os.environ.get('GC_MOE_SM90_PULL_TMA', '1') == '1'
        # [ECO-BLKRDY] Publish each M block of a slot as soon as it lands, so
        # the consumer can start that block's GEMM without waiting for the
        # whole slot (SM100: `l1_full_count`, per ring block).
        #
        # DEFAULT OFF, measured: one atomic per pulled row costs 19-22% of the
        # pull phase (BS=128: pull_norep 64 -> 76 us, pull_rep 67 -> 82 us)
        # while `first_data` does not improve at all (30 -> 29 us) -- the
        # producer already had its first block available at the same moment.
        # Net effect was +5.4% ms/step. SM100 gets away with the per-token
        # atomic because it is a ring buffer with a single counter; here it is
        # one atomic per row per slot.
        self.block_ready = (not self.stream_blocks
                            and _os.environ.get('GC_MOE_SM90_BLOCK_READY', '0') == '1')
        # [ECO-FINE] Fine-grained event log for ONE representative call.
        # `GC_MOE_FINE_MOD=n` selects call n (epoch % n == 0); 0 = every call.
        # Recording is compile-time off unless the layout reserved the array.
        # [ECO-FINE-FLOOR] The fine event log costs one global atomic per
        # event (~78k events per layer at BS=256), so it must be OFF for the
        # metric sweep and ON only for the trace sweep. `GC_MOE_FINE_TRACE`
        # controls BOTH the reservation and this flag: with the buffer present
        # but the switch unset, every recorded event would still be paid for.
        self.fine_trace = ('fine_tl' in getattr(layout, 'views', {})
                           and _os.environ.get('GC_MOE_FINE_TRACE', '1') == '1')
        self.fine_mod = int(_os.environ.get('GC_MOE_FINE_MOD', '0'))
        # [MB-CLAIM] Claim granularity switch.
        #   0 (default) = historical: one active ticket per (expert, ntile); the
        #                 producer then loads EVERY M block of that tile in one
        #                 go, so a multi-block tile is serialised on one CTA.
        #   1 = one active ticket per (expert, ntile, mblock); any free CTA can
        #       take the 2nd/3rd block, which removes the tail collapse
        #       (measured BS256/ECO: 62.39 -> 58.59 ms, multi-block tiles
        #       pinned to one CTA 40/40 -> 0/60).
        # Default OFF so historical runs stay reproducible and a weight A/B is
        # not polluted by the scheduling change.
        self.mb_claim = _os.environ.get('GC_MOE_MB_CLAIM', '0') == '1'
        # [ECO-FINE-FLOOR] Number of CONSECUTIVE layer calls recorded once the
        # measured window opens. One layer is all the timeline plot needs, and
        # it is the most that fits: at BS=256 a layer carries ~39k records
        # (M blocks x 2 N tiles x begin+end) against a 65536-record log, while
        # a whole 40-layer step would need 6..23x the buffer.
        self.FINE_EPOCHS = int(_os.environ.get('GC_MOE_FINE_EPOCHS', '1'))
        # [ABSTRACE] Record capacity, must match the layout reserve above.
        self.FINE_RECS = layout.fine_records
        # [ECO-FINE] Only record calls whose epoch is >= this floor. The EPLB
        # rearrangement rewrites EcoMeta between the warm-up window and the
        # measured window, so anything captured before it describes the INITIAL
        # (identity) placement -- every expert looks like it has 2 copies and
        # one slot owns the whole stream. Set GC_MOE_FINE_MIN_EPOCH to the
        # epoch where the measured window starts.
        self.fine_min_epoch = int(_os.environ.get('GC_MOE_FINE_MIN_EPOCH', '0'))
        # [ECO-MEAS] triage: GC_MOE_ECO_TRACE_RESET=0 keeps the trace points but
        # skips the per-call window clear, to separate "the instrument's writes
        # perturb the run" from "the trace points themselves".
        self.eco_trace_reset = _os.environ.get('GC_MOE_ECO_TRACE_RESET', '1') == '1'
        # slack = wb + bm + wa (unit_ref.py L30)
        # [BLOCKS-ONLY] Make the M-BLOCK COUNT the sole term of the cost
        # function: `cost = wb*ceil(q/bm) + wa*[q>0]` with the per-token term
        # dropped. This is the answer to "is mb_IR the right optimisation
        # target?" -- the plan then optimises block balance and nothing else,
        # so whatever the timing does is attributable to that objective alone.
        #
        # The token term appears as `+ q` in `_eco_rank_time`, `+ y*bm + hp*rem`
        # in `_eco_costC`, and as `bm` inside the (wb + bm) factors of the cold
        # key and the warm-start unit size. All four are driven by `tok_w`.
        import os as _osbo
        self.eco_blocks_only = (_osbo.environ.get('GC_MOE_ECO_BLOCKS_ONLY', '0')
                                == '1')
        # [TOKENS-ONLY] The mirror experiment: drop the per-BLOCK term and keep
        # only the token term, i.e. `cost = q`. This is "make the rank's token
        # count the sole objective", the opposite pole from BLOCKS_ONLY.
        self.eco_tokens_only = (_osbo.environ.get('GC_MOE_ECO_TOKENS_ONLY', '0')
                                == '1')
        self.eco_costfn = config.eco_cost_mode != 0
        self.fine_auction = bool(role == 5 and getattr(config, "eco_fine_auction", False))
        self.auction_granularity_audit = layout.auction_granularity_audit
        if self.fine_auction and (self.eco_costfn or self.eco_blocks_only
                                  or self.eco_tokens_only or self.max_m not in (8, 16, 32, 64)):
            raise ValueError("fine auction requires the linear token + block + active price and a supported routed M")
        self.peak_move = role == 5 and getattr(config, "eco_peak_move", False) and not self.eco_no_auction and not self.eco_null_plan
        self.second_min_gain = getattr(config, "eco_second_min_gain", 0) if self.peak_move else 0
        if not 0 <= self.second_min_gain < (1 << 20):
            raise ValueError("second peak move minimum gain must fit the 20-bit price field")
        self.ready_clocks = layout.ready_clocks
        self.ready_timing = self.ready_clocks and not layout.main_table_only
        if self.peak_move and (self.ranks != 8 or self.physical // 8 * self.eco_max_copies > 512
                               or self.fine_auction or self.eco_costfn or self.eco_blocks_only or self.eco_tokens_only
                               or not (0 <= self.eco_wb and 0 <= self.eco_wa and self.max_m + self.eco_wb + self.eco_wa < 1 << 20)):
            raise ValueError('peak move requires EP8, whole blocks, a linear price and at most 512 source/copy pairs')
        self.eco_valid_cost = config.eco_cost_mode == 2
        if self.eco_valid_cost:
            geometry = (self.max_m, self.hidden, self.intermediate, schedule.threads[1])
            if role == 5 and geometry != (64, 5120, 2304, 384):
                raise ValueError('valid-cost calibration requires M64, H5120, I2304 and the 384-thread routed role')
            entries = h20_valid_cost.INTERCEPTS
            self.cf_full = h20_valid_cost.FULL
        else:
            # Reproduce the original six-price experiment in sixteenths of a CTA-us.
            entries = tuple(round(x * 16) for x in (703.2, 746.2, 849.6, 994., 1176.8, 1498.))
            self.cf_full = entries[next(i for i, end in enumerate(h20_valid_cost.BUCKETS)
                                        if self.max_m <= end)]
        (self.cf_tab0, self.cf_tab1, self.cf_tab2,
         self.cf_tab3, self.cf_tab4, self.cf_tab5) = entries
        self.cf_row = h20_valid_cost.ROW_COST if self.eco_valid_cost else 0
        # coefficient of the token term (0 => block-count objective only)
        self.eco_tok_w = 0 if self.eco_blocks_only else 1
        # [COST-FN] `slack` is "one full block's worth of cost", i.e. the
        # tolerance the auction allows above the mean rank time. The reference
        # defines it as `wb + bm + wa` -- literally cost(q=bm) -- so it MUST be
        # expressed in whatever scale `cost` uses. Under the measured model that
        # is C_block(bm) (already includes gemm+push+gap), which is ~253x the
        # old number; leaving the old value made the acceptance test
        #     (nxt - slack) * R <= tot      i.e.  nxt <= mean + slack
        # allow only +0.18% above the mean instead of +14%, so essentially
        # every move was rejected and the plan degenerated to "do nothing".
        if self.eco_costfn:
            # one full block's cost (see [COST-FN-TABLE])
            self.eco_slack = self.cf_full
        elif self.eco_tokens_only:
            self.eco_slack = self.max_m
        else:
            self.eco_slack = self.eco_wb + schedule.tile_m * self.eco_tok_w + self.eco_wa
        if self.eco:
            self._eco_smem_offsets()
        if role == 5:
            # [ECO-SM90] The plan CTA has its own resources (one CTA) and does
            # not index the three-entry role schedule.
            #
            # 512 threads = 16 warps, matching SM100's `kPlanWarps = 16`
            # (`eco_unit_kernel.cu` L27): warps 0..15 run the plan, warps 1..15
            # also gather the counts, and warp 0 stages the static tables.
            # That split is what lets the counts overlap the static tables.
            self.grid, self.threads = 1, 512
            self.smem = self.eco_smem if self.eco else 0
        elif role == 9:
            # Counting and peer index writes need no TMA staging. An exchange
            # CTA can retire independently after the local publication barrier.
            self.threads, self.smem = 128, 0
            self.grid = min(schedule.grids[0], max(1, (config.tokens * self.topk + 127) // 128))
            if self.self_route:
                self.smem = self.sr_bytes
            elif self.dispatch_tables:
                self.smem = 4  # CTA-wide last-arrival flag
        elif role == 7:
            self.grid, self.threads, self.smem = 1, 32, 0
        elif role == 6:
            # [SM-REUSE] Same resources as role 2 (the routed compute role): it
            # runs the same math, only its CTA count and green context differ,
            # and those come from the launch spec, not from here.
            self.grid, self.threads = schedule.grids[1], schedule.threads[1]
            self.smem = schedule.smem[1]
        else:
            resource_role = 1 if role in (4, 8) else role - 1
            self.grid, self.threads = schedule.grids[resource_role], schedule.threads[resource_role]
            self.smem = schedule.smem[resource_role]
        if self.eager_combine:
            # Eight math warps, each with private 512B planes and one mbarrier.
            self.smem = max(self.smem, 8 * (self.topk + 1) * 512 + 8 * 8)
        if self.self_route and role == 1 and not self.exchange_first and self.smem < self.sr_bytes:
            raise ValueError('self-route scan exceeds dispatch shared storage')
        if role == 1 and self.single_push and self.grid < 2:
            raise ValueError('source push requires a sender and an independent destination publisher')
        if self.routed_n_factor == 2 and 2 * self.stage_bytes + 128 > self.smem:
            raise ValueError('SM90 routed N512 requires two complete stages and control space')
        if role in (4, 8):
            shared_stride = (36864 + self.max_m * 144 + 1023) // 1024 * 1024
            assert 2 * shared_stride + 128 <= self.smem
        self.cleanup_grids = min(self.grid, (self.local + 127) // 128)
        self.finalize_flags = layout.views['combine_block_done'].shape[0]
        if role == 3 and self.grid > self.finalize_flags:
            raise ValueError('combine grid exceeds the SM90 completion-flag capacity')

    def _eco_smem_offsets(self) -> None:
        """# [ECO-SM90] Compile-time shared-memory layout of the plan CTA.

        Every array the plan touches is listed here; nothing is allocated at
        runtime. All offsets are byte offsets from the slab base and every
        array holds int32 words (signed values as two's complement). Each array
        has a single writer per barrier interval, so no shared-memory atomics
        are needed and the result is deterministic.
        """
        P, E, R = self.physical, self.eco_logical, self.ranks
        if E > P or P % R:
            raise ValueError('ECO needs P % R == 0 and at least one slot per expert')
        off = 0
        def take(count: int) -> int:
            nonlocal off
            here = off
            off += count * 4
            return here
        S = P // R
        self.eco_y_off = take(P)        # units per slot
        self.eco_part_off = take(E)     # slot owning the partial unit (0xFFFFFFFF = none)
        self.eco_rem_off = take(E)      # partial size, per expert
        self.eco_k_off = take(E)        # unit count, per expert
        self.eco_n_off = take(E)        # token count, per expert
        self.eco_pn_off = take(E)       # warm: the estimate's partial owner
        self.eco_x_off = take(P)        # cold: even split / warm: q0
        self.eco_g_off = take(P)        # cold: units per copy / warm: y0
        self.eco_u_off = take(P)        # warm: inherited units per copy
        self.eco_phy_off = take(P)      # slot -> logical expert
        self.eco_act_off = take(P)      # slot is an active (planned) copy
        self.eco_T_off = take(R)        # rank time
        self.eco_T0_off = take(R)       # rank time estimate (cold / warm start)
        self.eco_cks_off = take(P)      # auction: candidate destination slot
        self.eco_ckv_off = take(P)      # auction: candidate value (receiver time)
        self.eco_cki_off = take(P)      # auction: candidate receiver increase
        self.eco_ckh_off = take(P)      # auction: candidate shed (source decrease)
        self.eco_ckp_off = take(P)      # auction: candidate unit is the partial (1/0)
        self.eco_hit_off = take(P)      # auction: candidate present
        self.eco_of_off = take(P * 8)   # auction: offers, 8 words each, base r*S
        self.eco_rcnt_off = take(R)     # auction: offers per source rank
        self.eco_gcnt_off = take(R)     # auction: offers per receiver / fill cursor
        self.eco_gof_off = take(R + 1)  # auction: per-receiver segment base
        # After the auction its grouping buffer holds 16 warp winners and the first move decision.
        self.eco_grp_off = take(max(P, 17) if self.peak_move else P)
        self.eco_acc_off = take(P)      # auction: accepted flag per offer slot
        if self.matrix:
            self.eco_candidates_off = take(1)
        self.eco_nof_off = take(1)      # auction: number of offers
        self.eco_nacc_off = take(1)     # auction: number of accepted offers
        # [ECO-AUC] packed 64-bit key array: needs 8-byte alignment, so pad the
        # running offset before taking it. `take()` hands out int32-word
        # offsets, and the preceding arrays left this at a 4-byte boundary --
        # an unaligned Uint64 store silently corrupts the plan's smem.
        off = (off + 7) // 8 * 8
        self.eco_key_off = take(P * 2)  # auction: packed 64-bit total-order key
        self.eco_quota_off = take(P)    # quota per slot
        self.eco_tot_off = take(1)      # sum of T
        self.eco_flag_off = take(1)     # warm (1) / cold (0)
        if self.static_replicas:
            # Larger placements that fit the scan planner may exceed the shared
            # memory limit with a cached index. Preserve their usable plan path.
            self.static_replicas = off + 4 * self.replica_shared_words <= 200 * 1024
            if self.static_replicas:
                self.eco_index_off = take(self.replica_shared_words)
        self.eco_smem = (off + 1023) // 1024 * 1024
        if self.eco_smem > 200 * 1024:
            raise ValueError(f'ECO plan smem {self.eco_smem} exceeds the 200 KB budget')


    @cute.jit
    def _eco_s(self, slab: cute.Pointer, off: cutlass.Constexpr, idx: Uint32):
        """Read one int32 word of the plan's shared-memory slab (as Uint32).

        The explicit conversion keeps the DSL's value type stable when the same
        variable is also assigned from another expression.
        """
        return Uint32(shared_cell(slab, Uint32(off) + idx * Uint32(4), Uint32)[0])

    @cute.jit
    def _eco_set(self, slab: cute.Pointer, off: cutlass.Constexpr, idx: Uint32,
                 value: Uint32):
        shared_cell(slab, Uint32(off) + idx * Uint32(4), Uint32)[0] = value

    @cute.jit
    def _eco_inc(self, slab: cute.Pointer, off: cutlass.Constexpr, idx: Uint32,
                 value: Uint32):
        """Atomic add into shared memory; returns the previous value."""
        return atom_shared_add_u32(
            cute.recast_ptr(slab + Uint32(off) + idx * Uint32(4), dtype=Uint32),
            value)

    @cute.jit
    def _eco_meta_word(self, base: Uint64, idx: Uint32):
        """One int32 word of the host-built EcoMeta, for the CURRENT layer.

        [T17-PERLAYER] DeepInfer plans each of the 40 MoE layers separately:
        `rebalance_experts_global` takes `[steps, layers, experts]` and returns
        `[layers, physical]`, so layer L has its own copy counts and its own
        slot->expert map. The single global placement this port used before was
        measurably wrong: on the real `stats[8,40,56]` the merged placement
        gives IR 1.2803 against 1.1324 for the per-layer one (+11.5%), and the
        worst single layer went 1.95 -> 1.23.

        The layer index is `epoch % n_layers` -- the dispatch role advances the
        epoch by exactly one per MoE layer (verified on real traces). It is read
        from gmem rather than threaded through 41 call sites, so `_eco_copy` /
        `_eco_ncopies` / `_eco_slot_of` / `_eco_phy` all become per-layer with
        no change to their signatures.
        """
        if cutlass.const_expr(self.eco_per_layer):
            # [T17-OFFBYONE] `header[0]` is seeded to 1 by the buffer constructor
            # and bumped once per MoE-layer call, so the call that runs MODEL
            # LAYER i sees epoch = i + 1. The host writes the per-layer plan with
            # row == the model layer index, so the row must be (epoch - 1).
            # Taking `epoch % n_layers` (the first port) shifted every layer onto
            # its NEIGHBOUR's placement: measured on the BS256 eco arm, half the
            # layers were fine and the other half had IR ~2.0 (mean 1.5654 vs
            # 1.1736 for the same placement under RR), i.e. the EcoMeta plan
            # described a different slot->expert map than the weights that were
            # actually permuted into those slots.
            lay = ld_acquire_gpu_u32(self._field(base, 'header', Uint32))
            lay = (lay + Uint32(self.n_layers - 1)) % Uint32(self.n_layers)
            row = Uint64(lay) * Uint64(self.eco_meta_stride) + Uint64(idx)
            return cell(base, Uint64(self.off_eco_meta) + row * Uint64(4),
                        Uint32)[0]
        return cell(base, Uint64(self.off_eco_meta) + Uint64(idx) * Uint64(4),
                    Uint32)[0]

    @cute.jit
    def _eco_state_ptr(self, base: Uint64, epoch):
        """POINTER to THIS layer's row of `eco_state`.

        [T17-PERLAYER] `eco_state` holds ONE `2 * physical` row per layer. The
        warm start reads the previous call's quotas/counts, and with a per-layer
        placement the previous call served a different layer -- a different
        slot->expert map. Sharing one row across layers made the warm plan
        inherit units for slots that hold other experts (measured: the ECO arm's
        IR stayed at 1.3979 while the SAME placement under RR gave 1.1736).

        Row index is `(epoch - 1) % n_layers`, i.e. the same model-layer index
        `_eco_meta_word` uses. `epoch` is passed in by the caller (the plan
        already read `header[0]` once) so no extra acquire is needed and the
        row cannot change under us mid-call.

        Returns a raw pointer, NOT `cell(...)[0]`: `cell` builds a shape-(1,)
        tensor, so indexing it with a slot id would read/write out of bounds.
        An earlier version of this helper did that and hung the first forward.
        """
        if cutlass.const_expr(self.eco_per_layer):
            lay = (Uint32(epoch) + Uint32(self.n_layers - 1)) % Uint32(self.n_layers)
            return (self._field(base, 'eco_state', Uint32)
                    + lay * Uint32(2 * self.physical))
        return self._field(base, 'eco_state', Uint32)

    @cute.jit
    def _eco_copy(self, base: Uint64, e: Uint32, k):
        """copies[e][k] as an int16 half-word (spec §6.3: SM90 has no Uint16).

        Constant copy indices fold the half-word selection at compile time.
        The small-bid scan also uses runtime indices up to the active count.
        """
        word = self._eco_meta_word(base, Uint32(16) + e * Uint32(16)
                                   + Uint32(k // 2))
        # select the half-word without branching: the DSL forbids an early
        # return inside a staged `if`
        return (word >> (Uint32(k % 2) * Uint32(16))) & Uint32(0xFFFF)

    @cute.jit
    def _eco_slot_of(self, base: Uint64, e: Uint32, j):
        """Physical slot of the expert's j-th ACTIVE copy."""
        return self._eco_copy(base, e, j) & Uint32(0x7FFF)

    @cute.jit
    def _eco_ncopies(self, base: Uint64, e: Uint32):
        """Number of ACTIVE copies of expert `e` (unit_ref.py L36).

        `copies[e]` lists the active copies first and then the passive ones
        (bit 15 set); passive copies are never planned, so they must not be
        counted here.
        """
        # [ECO-FINE] COUNT the active copies instead of remembering the last
        # hit's index+1. Both agree while active copies are a prefix, but the
        # count is exact even if a passive entry sits between them, and it
        # cannot report "2" for an expert that really has one copy.
        # [ECO-FINE] Plain running count; `range_constexpr` unrolls it at
        # code-read time so each `k` is a literal and `_eco_copy` folds the
        # half-word selection.
        n = Uint32(0)
        for k in cutlass.range_constexpr(self.eco_max_copies):
            raw = self._eco_copy(base, e, k)
            if raw != Uint32(0x7FFF) and (raw & Uint32(0x8000)) == Uint32(0):
                n = Uint32(n + Uint32(1))
        return n

    @cute.jit
    def _eco_phy(self, base: Uint64, slot: Uint32):
        """phy2log[slot]."""
        return self._eco_meta_word(
            base, Uint32(16) + Uint32(self.eco_logical) * Uint32(16) + slot)

    @cute.jit
    def _eco_num_fixed(self, base: Uint64, rank: Uint32):
        """EcoMeta.num_fixed[rank]: single-copy slots are the rank's prefix."""
        return self._eco_meta_word(
            base, Uint32(16) + Uint32(self.eco_logical) * Uint32(16)
            + Uint32(self.physical) + rank)

    @cute.jit
    def _eco_rank_time(self, slab: cute.Pointer, quota_off: cutlass.Constexpr,
                       out_off: cutlass.Constexpr):
        """T[r] = sum_slots [wb*ceil(q/bm) + wa*(q>0) + q]  (unit_ref L49-51)."""
        tid, _, _ = cute.arch.thread_idx()
        R, P = self.ranks, self.physical
        S = P // R
        for r in cutlass.range(tid, R, self.threads):
            self._eco_set(slab, out_off, r, Uint32(0))
        cute.arch.sync_threads()
        for s in cutlass.range(tid, P, self.threads):
            q = self._eco_s(slab, quota_off, s)
            blocks = (q + Uint32(self.max_m - 1)) // Uint32(self.max_m)
            active = Uint32(1) if q > Uint32(0) else Uint32(0)
            if cutlass.const_expr(self.eco_costfn):
                # [COST-FN] full blocks + the remainder as its own partial block
                nb_full = q // Uint32(self.max_m)
                rem_q = q - nb_full * Uint32(self.max_m)
                cost = self._eco_block_cost(Uint32(self.max_m)) * nb_full
                if rem_q != Uint32(0):
                    cost = cost + self._eco_block_cost(rem_q)
            else:
                tok = q if cutlass.const_expr(self.eco_tok_w) else Uint32(0)
                if cutlass.const_expr(self.eco_tokens_only):
                    # [TOKENS-ONLY] no block term, no active-slot term
                    cost = tok
                else:
                    cost = Uint32(self.eco_wb) * blocks + Uint32(self.eco_wa) * active + tok
            self._eco_inc(slab, out_off, s // Uint32(S), cost)
        cute.arch.sync_threads()

    @cute.jit
    def _eco_emit_quota(self, slab: cute.Pointer):
        """quota[s] = y[s]*bm + (rem[e] if part[e] == s else 0) (unit_ref L80-84)."""
        tid, _, _ = cute.arch.thread_idx()
        P = self.physical
        bm = self.max_m
        for s in cutlass.range(tid, P, self.threads):
            phy = self._eco_s(slab, self.eco_phy_off, s)
            y = self._eco_s(slab, self.eco_y_off, s)
            part = self._eco_s(slab, self.eco_part_off, phy)
            rem = self._eco_s(slab, self.eco_rem_off, phy)
            q = y * Uint32(bm)
            if part == s:
                q = q + rem
            self._eco_set(slab, self.eco_quota_off, s, q)
        cute.arch.sync_threads()

    # ---- costs (unit_ref L53-78) --------------------------------------
    @cute.jit
    def _eco_block_cost(self, v: Uint32):
        """Look up the padded compute shape, then charge for the actual valid rows."""
        c = Uint32(self.cf_tab5)
        if v <= Uint32(48):
            c = Uint32(self.cf_tab4)
            if v <= Uint32(40):
                c = Uint32(self.cf_tab3)
                if v <= Uint32(32):
                    c = Uint32(self.cf_tab2)
                    if v <= Uint32(16):
                        c = Uint32(self.cf_tab1)
                        if v <= Uint32(8):
                            c = Uint32(self.cf_tab0)
        if cutlass.const_expr(self.eco_valid_cost):
            c = c + Uint32(self.cf_row) * v
            if v == Uint32(0):
                c = Uint32(0)
        return c

    @cute.jit
    def _eco_costC(self, slab: cute.Pointer, s: Uint32, y: Uint32, hp: Uint32):
        """wb*(y+hp) + wa*[y+hp>0] + y*bm + hp*rem[phy[s]] (unit_ref L53-55)."""
        e = self._eco_s(slab, self.eco_phy_off, s)
        rem = self._eco_s(slab, self.eco_rem_off, e)
        blk = y + hp
        if cutlass.const_expr(self.eco_costfn):
            # [COST-FN-TABLE] y full blocks + at most one partial. `rem` is the
            # expert's leftover row count, i.e. the partial block's valid, so it
            # is costed at its own (much cheaper) table entry.
            # `hp` is 0/1, so `hp * C(rem)` replaces the branch (the DSL cannot
            # stage a value across `if hp != 0`).
            return (self._eco_block_cost(Uint32(self.max_m)) * y
                    + self._eco_block_cost(rem) * hp)
        if cutlass.const_expr(self.eco_tokens_only):
            # [TOKENS-ONLY] the unit's own token count is the whole cost
            return y * Uint32(self.max_m) + hp * rem
        tok = Uint32(0)
        if cutlass.const_expr(self.eco_tok_w):
            tok = y * Uint32(self.max_m) + hp * rem
        return (Uint32(self.eco_wb) * blk
                + (Uint32(self.eco_wa) if blk > Uint32(0) else Uint32(0))
                + tok)

    @cute.jit
    def _eco_hp(self, slab: cute.Pointer, s: Uint32):
        """1 when slot `s` owns its expert's partial unit."""
        e = self._eco_s(slab, self.eco_phy_off, s)
        return Uint32(self._eco_s(slab, self.eco_part_off, e) == s)

    @cute.jit
    def _eco_has_unit(self, slab: cute.Pointer, s: Uint32):
        """y[s] > 0 or s owns the partial unit (unit_ref L57)."""
        return Uint32(self._eco_s(slab, self.eco_y_off, s) > Uint32(0)) | self._eco_hp(slab, s)

    @cute.jit
    def _eco_out(self, slab: cute.Pointer, s: Uint32):
        """Shed when one unit leaves `s` = cost(before) - cost(after) > 0 (L60-64).

        Returns (shed, is_partial); shed is non-negative because a unit's
        contribution to its rank's time is strictly positive.
        """
        y = self._eco_s(slab, self.eco_y_off, s)
        hp = self._eco_hp(slab, s)
        # Both branches are pre-declared: the DSL requires values used after a
        # staged `if` to exist before it. cost(partial) - cost(no partial) is
        # what leaves when the partial is shed; otherwise one full unit leaves.
        d_part = (self._eco_costC(slab, s, y, Uint32(1))
                  - self._eco_costC(slab, s, y, Uint32(0)))
        d_full = (self._eco_costC(slab, s, y, Uint32(0))
                  - self._eco_costC(slab, s, y - Uint32(1), Uint32(0)))
        shed = d_part if hp == Uint32(1) else d_full
        return shed, hp

    @cute.jit
    def _eco_in(self, slab: cute.Pointer, s: Uint32, ispart: Uint32):
        """Increase when one unit of type `ispart` enters `s` (L66-68)."""
        y = self._eco_s(slab, self.eco_y_off, s)
        hp = self._eco_hp(slab, s)
        y2 = y if ispart == Uint32(1) else y + Uint32(1)
        return (self._eco_costC(slab, s, y2, hp + ispart)
                - self._eco_costC(slab, s, y, hp))

    @cute.jit
    def _eco_move(self, slab: cute.Pointer, a: Uint32, b: Uint32, ispart: Uint32):
        """Move the partial (a owns it) or one full unit from slot a to slot b (L70-78)."""
        e = self._eco_s(slab, self.eco_phy_off, a)
        if ispart == Uint32(1):
            self._eco_set(slab, self.eco_part_off, e, b)
        else:
            self._eco_set(slab, self.eco_y_off, a,
                          self._eco_s(slab, self.eco_y_off, a) - Uint32(1))
            self._eco_set(slab, self.eco_y_off, b,
                          self._eco_s(slab, self.eco_y_off, b) + Uint32(1))

    # ---- cold start (unit_ref L107-129) -------------------------------
    @cute.jit
    def _plan_ncopies(self, base, slab, e):
        if cutlass.const_expr(self.static_replicas):
            return self._eco_s(slab, self.eco_index_off, e) & Uint32(255)
        return self._eco_ncopies(base, e)

    @cute.jit
    def _plan_slot(self, base, slab, e, k):
        # Callers supply an active copy ordinal.
        if cutlass.const_expr(self.static_replicas):
            start = self._eco_s(slab, self.eco_index_off, e) >> Uint32(8)
            return self._eco_s(slab, self.eco_index_off, Uint32(self.eco_logical) + start + Uint32(k))
        return self._eco_slot_of(base, e, k)

    @cute.jit
    def _plan_replica_count(self, slab):
        if cutlass.const_expr(self.static_replicas):
            return self._eco_s(slab, self.eco_index_off, Uint32(self.eco_logical + self.physical))
        return Uint32(self.eco_logical)

    @cute.jit
    def _plan_replica_expert(self, slab, i):
        if cutlass.const_expr(self.static_replicas):
            return self._eco_s(slab, self.eco_index_off, Uint32(self.eco_logical + self.physical + 1) + i)
        return Uint32(i)

    @cute.jit
    def _eco_cold_key(self, base: Uint64, slab: cute.Pointer, e: Uint32,
                      xs, j: cutlass.Constexpr):
        """t0[rank]*bm - (x%bm)*(wb+bm) (unit_ref L118)."""
        s = self._plan_slot(base, slab, e, j)
        S = self.physical // self.ranks
        t0 = self._eco_s(slab, self.eco_T0_off, s // Uint32(S))
        x = xs[j]
        # SIGNED: unit_ref's key `t0*bm - (x%bm)*(wb+bm)` is routinely negative,
        # and a Uint32 subtraction would wrap it to a huge positive value and
        # invert the ordering.
        # [COST-FN] the cold key's ordering is "how much does one more block
        # cost on this rank"; under the measured model that marginal price is
        # C_block(bm) with the measured coefficients instead of wb + bm.
        if cutlass.const_expr(self.eco_valid_cost):
            # T0 already includes the tentative split's tail. Remove its exact
            # charge before comparing destinations for the same full unit.
            return Int32(t0) - Int32(self._eco_block_cost(x % Uint32(self.max_m)))
        if cutlass.const_expr(self.eco_costfn):
            # [COST-FN-TABLE] no token term in the table model, so the whole
            # per-block price is cf_full; the caller adds nothing back.
            _blk_w = Uint32(self.cf_full)
            return (Int32(t0 * Uint32(self.max_m))
                    - Int32((x % Uint32(self.max_m)) * Uint32(_blk_w)))
        else:
            _blk_w = Uint32(0) if cutlass.const_expr(self.eco_tokens_only) \
                else Uint32(self.eco_wb)
        return (Int32(t0 * Uint32(self.max_m))
                - Int32((x % Uint32(self.max_m))
                        * Uint32(_blk_w + self.max_m * self.eco_tok_w)))

    @cute.jit
    def _eco_do_cold(self, base: Uint64, slab: cute.Pointer):
        """Even split, load-aware rounding to units, partial owner (L107-129)."""
        tid, _, _ = cute.arch.thread_idx()
        P, E = self.physical, self.eco_logical
        bm = self.max_m

        # x[s]: even split over the ACTIVE copies; the first copy takes the rest
        for s in cutlass.range(tid, P, self.threads):
            phy = self._eco_s(slab, self.eco_phy_off, s)
            nc = self._plan_ncopies(base, slab, phy)
            n = self._eco_s(slab, self.eco_n_off, phy)
            x = Uint32(0)
            if self._eco_s(slab, self.eco_act_off, s) != Uint32(0) and nc > Uint32(0):
                x = n // nc
                if self._plan_slot(base, slab, phy, 0) == s:
                    x = x + (n - (n // nc) * nc)
            self._eco_set(slab, self.eco_x_off, s, x)
        cute.arch.sync_threads()
        self._eco_rank_time(slab, self.eco_x_off, self.eco_T0_off)
        # [ECO-SM90] debug: expose the cold-start estimate (x and T0) so a GPU
        # run can be diffed against the CPU reference bit for bit.
        # per replicated expert (one thread each)
        for irep in cutlass.range(tid, self._plan_replica_count(slab), self.threads):
            e = self._plan_replica_expert(slab, irep)
            n = self._eco_s(slab, self.eco_n_off, e)
            nc = self._plan_ncopies(base, slab, e)
            if nc > Uint32(1) and n > Uint32(0):
                k = self._eco_s(slab, self.eco_k_off, e)
                g = cute.make_rmem_tensor((self.eco_max_copies,), Uint32)
                xs = cute.make_rmem_tensor((self.eco_max_copies,), Uint32)
                keys = cute.make_rmem_tensor((self.eco_max_copies,), Int32)
                total_g = Uint32(0)
                for j in cutlass.range_constexpr(self.eco_max_copies):
                    v = Uint32(0)
                    xv = Uint32(0)
                    if Uint32(j) < nc:
                        s = self._plan_slot(base, slab, e, j)
                        xv = self._eco_s(slab, self.eco_x_off, s)
                        v = xv // Uint32(bm)
                    g[j] = v
                    xs[j] = xv
                    total_g = total_g + v
                    keys[j] = Int32(0)
                    if Uint32(j) < nc:
                        keys[j] = Int32(self._eco_cold_key(base, slab, e, xs, j))
                # sum(floor(x/bm)) <= ceil(n/bm) always holds, so left >= 0.
                left = Uint32(0) if k < total_g else k - total_g
                # Give leftover units to the first "left" copies in (key, copy)
                # order. Keep indices static and compute each slot's key once.
                for i in cutlass.range_constexpr(self.eco_max_copies):
                    if Uint32(i) < nc:
                        ahead = Uint32(0)
                        for j in cutlass.range_constexpr(self.eco_max_copies):
                            if Uint32(j) < nc:
                                if cutlass.const_expr(j < i):
                                    ahead = ahead + Uint32(keys[j] <= keys[i])
                                elif cutlass.const_expr(j > i):
                                    ahead = ahead + Uint32(keys[j] < keys[i])
                        if ahead < left:
                            g[i] = g[i] + Uint32(1)
                # jp = argmax (g*bm - x), ties to the lowest copy index. The
                # difference is SIGNED (it is negative whenever a copy was
                # rounded down), so it must not be compared as Uint32.
                jp = Uint32(0)
                best_val = Int32(0)
                seen = Uint32(0)
                for j in cutlass.range_constexpr(self.eco_max_copies):
                    if Uint32(j) < nc and g[j] > Uint32(0):
                        val = Int32(g[j] * Uint32(bm)) - Int32(xs[j])
                        if seen == Uint32(0) or val > best_val:
                            best_val = val
                            jp = Uint32(j)
                            seen = Uint32(1)
                for j in cutlass.range_constexpr(self.eco_max_copies):
                    if Uint32(j) < nc:
                        s = self._plan_slot(base, slab, e, j)
                        self._eco_set(slab, self.eco_y_off, s,
                                      g[j] - (Uint32(1) if j == jp else Uint32(0)))
                self._eco_set(slab, self.eco_part_off, e,
                              self._plan_slot(base, slab, e, jp))
        cute.arch.sync_threads()

    # ---- warm start (unit_ref L131-173) -------------------------------
    @cute.jit
    def _eco_do_warm(self, base: Uint64, slab: cute.Pointer,
                     epoch: Uint32):
        """Congruent inverse of the previous plan, then delta adjust (L131-173).

        The previous canonical quotas live in `eco_state[0:P]` and the previous counts in
        `eco_state[P:P+E]`, both written at the end of the previous call. One
        thread per replicated expert; the unit arrays are registers.
        """
        tid, _, _ = cute.arch.thread_idx()
        P, E = self.physical, self.eco_logical
        bm = self.max_m
        if cutlass.const_expr(self.eco_costfn):
            # [COST-FN] the "unit" of the warm-start delta loop is the marginal
            # cost of one more full block, which is exactly C_block(max_m).
            unit = self._eco_block_cost(Uint32(self.max_m))
        else:
            _uw = Uint32(0) if cutlass.const_expr(self.eco_tokens_only) \
                else Uint32(self.eco_wb)
            unit = Uint32(_uw + self.max_m * self.eco_tok_w)
        S = P // self.ranks
        # [T17-PERLAYER] this layer's own row (see `_eco_state_ptr`)
        state = self._eco_state_ptr(base, epoch)

        # y0 / part0 start from the fixed single-copy state (plan step 4)
        for s in cutlass.range(tid, P, self.threads):
            self._eco_set(slab, self.eco_g_off, s, self._eco_s(slab, self.eco_y_off, s))
            self._eco_set(slab, self.eco_u_off, s, Uint32(0))
        for e in cutlass.range(tid, E, self.threads):
            self._eco_set(slab, self.eco_pn_off, e,
                          self._eco_s(slab, self.eco_part_off, e))
        cute.arch.sync_threads()

        # (1) congruent inverse: which copy held the previous partial?
        #     u[j] = (qs[j] - [j == own] * remp) / bm + [j == own]
        #     own == -1 (inconsistent previous plan) drops the expert's units.
        for irep in cutlass.range(tid, self._plan_replica_count(slab), self.threads):
            e = self._plan_replica_expert(slab, irep)
            n = self._eco_s(slab, self.eco_n_off, e)
            nc = self._plan_ncopies(base, slab, e)
            if nc > Uint32(1) and n > Uint32(0):
                npv = state[P + e]
                kp = (npv + Uint32(bm - 1)) // Uint32(bm)
                own = Uint32(0xFFFFFFFF)
                remp = Uint32(0)
                if kp > Uint32(0):
                    remp = npv - (kp - Uint32(1)) * Uint32(bm)
                    for j in cutlass.range_constexpr(self.eco_max_copies):
                        if Uint32(j) < nc:
                            qs = state[self._plan_slot(base, slab, e, j)]
                            # only the partial owner has (quota - remp) % bm == 0
                            if (own == Uint32(0xFFFFFFFF) and qs >= remp
                                    and (qs - remp) % Uint32(bm) == Uint32(0)):
                                own = Uint32(j)
                if own != Uint32(0xFFFFFFFF):
                    for j in cutlass.range_constexpr(self.eco_max_copies):
                        if Uint32(j) < nc:
                            s = self._plan_slot(base, slab, e, j)
                            qs0 = state[s] - (remp if j == own else Uint32(0))
                            u = qs0 // Uint32(bm) + (Uint32(1) if j == own else Uint32(0))
                            self._eco_set(slab, self.eco_u_off, s, u)
                            self._eco_set(slab, self.eco_g_off, s,
                                          u - (Uint32(1) if j == own else Uint32(0)))
                    self._eco_set(slab, self.eco_pn_off, e,
                                  self._plan_slot(base, slab, e, own))
        cute.arch.sync_threads()

        # (2) rank-time estimate from the kept units + this call's partial sizes
        for s in cutlass.range(tid, P, self.threads):
            e = self._eco_s(slab, self.eco_phy_off, s)
            q0 = self._eco_s(slab, self.eco_g_off, s) * Uint32(bm)
            if self._eco_s(slab, self.eco_pn_off, e) == s:
                q0 = q0 + self._eco_s(slab, self.eco_rem_off, e)
            self._eco_set(slab, self.eco_x_off, s, q0)
        cute.arch.sync_threads()
        self._eco_rank_time(slab, self.eco_x_off, self.eco_T0_off)

        # (3) delta = k - sum(u) against ONE estimate, then move the partial
        for irep in cutlass.range(tid, self._plan_replica_count(slab), self.threads):
            e = self._plan_replica_expert(slab, irep)
            n = self._eco_s(slab, self.eco_n_off, e)
            nc = self._plan_ncopies(base, slab, e)
            if nc > Uint32(1) and n > Uint32(0):
                u = cute.make_rmem_tensor((self.eco_max_copies,), Uint32)
                add = cute.make_rmem_tensor((self.eco_max_copies,), Uint32)
                t0 = cute.make_rmem_tensor((self.eco_max_copies,), Uint32)
                total_u = Uint32(0)
                own = Uint32(0xFFFFFFFF)
                pn = self._eco_s(slab, self.eco_pn_off, e)
                for j in cutlass.range_constexpr(self.eco_max_copies):
                    v = Uint32(0)
                    t = Uint32(0)
                    if Uint32(j) < nc:
                        s = self._plan_slot(base, slab, e, j)
                        v = self._eco_s(slab, self.eco_u_off, s)
                        t = self._eco_s(slab, self.eco_T0_off, s // Uint32(S))
                        if s == pn:
                            own = Uint32(j)
                    u[j] = v
                    add[j] = Uint32(0)
                    t0[j] = t
                    total_u = total_u + v
                k = self._eco_s(slab, self.eco_k_off, e)
                # SM100 iterates only over the change, including zero iterations
                # when the previous plan already has exactly k units.
                if total_u < k:
                    for _step in cutlass.range(k - total_u):
                        bj = Uint32(0)
                        bk = Uint32(0xFFFFFFFF)
                        for j in cutlass.range_constexpr(self.eco_max_copies):
                            if Uint32(j) < nc:
                                key = t0[j] + add[j] * unit
                                if key < bk:
                                    bk = key
                                    bj = Uint32(j)
                        u[bj] = u[bj] + Uint32(1)
                        add[bj] = add[bj] + Uint32(1)
                # delta < 0: take units from the highest (t0 + additions * unit)
                if total_u > k:
                    for _step in cutlass.range(total_u - k):
                        bj = Uint32(0)
                        bk = Uint32(0)
                        found = Uint32(0)
                        for j in cutlass.range_constexpr(self.eco_max_copies):
                            if Uint32(j) < nc and u[j] > Uint32(0):
                                key = t0[j] + add[j] * unit
                                # max (estimate, -j): ties pick the LOWEST index
                                if found == Uint32(0) or key > bk:
                                    bk = key
                                    bj = Uint32(j)
                                    found = Uint32(1)
                        if found != Uint32(0):
                            u[bj] = u[bj] - Uint32(1)
                            add[bj] = add[bj] - Uint32(1)
                # the partial stays with its owner while it holds a unit, else it
                # moves to the holding copy on the highest-estimate rank
                # A newly active expert has no previous owner. CuTe may stage
                # both operands of a boolean expression, so never index by -1.
                safe_owner = Uint32(0) if own == Uint32(0xFFFFFFFF) else own
                if own == Uint32(0xFFFFFFFF) or u[safe_owner] == Uint32(0):
                    bj = Uint32(0)
                    bk = Uint32(0)
                    found = Uint32(0)
                    for j in cutlass.range_constexpr(self.eco_max_copies):
                        if Uint32(j) < nc and u[j] > Uint32(0):
                            if found == Uint32(0) or t0[j] > bk:
                                bk = t0[j]
                                bj = Uint32(j)
                                found = Uint32(1)
                    own = bj
                for j in cutlass.range_constexpr(self.eco_max_copies):
                    if Uint32(j) < nc:
                        s = self._plan_slot(base, slab, e, j)
                        self._eco_set(slab, self.eco_y_off, s,
                                      u[j] - (Uint32(1) if j == own else Uint32(0)))
                self._eco_set(slab, self.eco_part_off, e,
                              self._plan_slot(base, slab, e, own))
        cute.arch.sync_threads()

    # ---- auction (unit_ref L176-265, one-hop rounds) -------------------
    @cute.jit
    def _eco_of(self, slab: cute.Pointer, idx: Uint32, field: cutlass.Constexpr):
        """Offer word `field` of offer `idx`."""
        return self._eco_s(slab, self.eco_of_off, idx * Uint32(8) + Uint32(field))

    @cute.jit
    def _eco_setof(self, slab: cute.Pointer, idx: Uint32, field: cutlass.Constexpr,
                   value: Uint32):
        self._eco_set(slab, self.eco_of_off, idx * Uint32(8) + Uint32(field), value)

    @cute.jit
    def _eco_transfer_cost(self, qa: Uint32, qb: Uint32, amount: Uint32):
        m = Uint32(self.max_m)
        removed = (qa + m - Uint32(1)) // m - (qa - amount + m - Uint32(1)) // m
        added = (qb + amount + m - Uint32(1)) // m - (qb + m - Uint32(1)) // m
        shed = amount + Uint32(self.eco_wb) * removed + Uint32(self.eco_wa) * Uint32(qa == amount)
        inc = amount + Uint32(self.eco_wb) * added + Uint32(self.eco_wa) * Uint32(qb == Uint32(0))
        return shed, inc, added <= removed

    @cute.jit
    def _eco_small_bid(self, base: Uint64, slab: cute.Pointer, e: Uint32, src: Uint32,
                       load: Uint32, total: Uint32, hit: Uint32, dst: Uint32, value: Uint32,
                       inc: Uint32, shed: Uint32, kind: Uint32):
        # Start with the old whole-unit bid. Compare the peak of the two ranks,
        # then destination load and slot. An exact tie keeps the whole unit.
        width = Uint32(self.physical // self.ranks)
        qa = self._eco_s(slab, self.eco_quota_off, src)
        whole = self._eco_s(slab, self.eco_rem_off, e) if kind == Uint32(1) else Uint32(self.max_m)
        if (Int32(value) - Int32(self.eco_slack)) * Int32(self.ranks) > Int32(total):
            hit = Uint32(0)
        peak = max(load - shed, value)
        nc = self._plan_ncopies(base, slab, e)
        for j in cutlass.range(nc):
            other = self._plan_slot(base, slab, e, j)
            if other // width != src // width:
                qb = self._eco_s(slab, self.eco_quota_off, other)
                recv = self._eco_s(slab, self.eco_T_off, other // width)
                for level in cutlass.range_constexpr(3):
                    amount = Uint32((self.max_m // 8) << level)
                    if amount <= qa and amount != whole:
                        relief, charge, fits = self._eco_transfer_cost(qa, qb, amount)
                        v = recv + charge
                        score = max(load - relief, v)
                        if (fits and v < load and
                                (Int32(v) - Int32(self.eco_slack)) * Int32(self.ranks) <= Int32(total)):
                            if (hit == Uint32(0) or score < peak or
                                    (score == peak and (v < value or (v == value and other < dst)))):
                                hit, dst, value, inc, shed, kind, peak = (
                                    Uint32(1), other, v, charge, relief, amount + Uint32(1), score)
        return hit, dst, value, inc, shed, kind

    @cute.jit
    def _eco_commit_bid(self, slab: cute.Pointer, src: Uint32, dst: Uint32, kind: Uint32, total: Uint32):
        # Several winners may touch a rank or slot. Reprice against committed
        # quotas in deterministic accept order before changing either ledger.
        width = Uint32(self.physical // self.ranks)
        e = self._eco_s(slab, self.eco_phy_off, src)
        # Values 0 and 1 encode the original full block and tail bids.
        amount = kind - Uint32(1)
        if kind <= Uint32(1):
            amount = self._eco_s(slab, self.eco_rem_off, e) if kind == Uint32(1) else Uint32(self.max_m)
        qa = self._eco_s(slab, self.eco_quota_off, src)
        qb = self._eco_s(slab, self.eco_quota_off, dst)
        committed = Uint32(0)
        if amount <= qa and amount > Uint32(0):
            relief, charge, fits = self._eco_transfer_cost(qa, qb, amount)
            load = self._eco_s(slab, self.eco_T_off, src // width)
            v = self._eco_s(slab, self.eco_T_off, dst // width) + charge
            if (fits and v < load and load * Uint32(self.ranks) > total and
                    (Int32(v) - Int32(self.eco_slack)) * Int32(self.ranks) <= Int32(total)):
                self._eco_set(slab, self.eco_quota_off, src, qa - amount)
                self._eco_set(slab, self.eco_quota_off, dst, qb + amount)
                self._eco_set(slab, self.eco_T_off, src // width, load - relief)
                self._eco_set(slab, self.eco_T_off, dst // width, v)
                if kind <= Uint32(1):
                    self._eco_move(slab, src, dst, kind)
                committed = Uint32(1)
                if cutlass.const_expr(self.auction_granularity_audit):
                    if kind > Uint32(1):
                        committed = committed + Uint32(1 << 16)
        return committed

    @cute.jit
    def _ready_row(self, base: Uint64, epoch: Uint32):
        return self._field(base, 'ready_clocks', Uint64) + (epoch % Uint32(1000 * self.n_layers)) * Uint32(6)

    @cute.jit
    def _eco_peak_ranks(self, slab: cute.Pointer):
        """Read the current rank prices after the preceding move has committed."""
        high, second, donor, total = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        for r in cutlass.range_constexpr(self.ranks):
            load = self._eco_s(slab, self.eco_T_off, Uint32(r))
            total += load
            if load > high:
                second, high, donor = high, load, Uint32(r)
            else:
                second = max(second, load)
        return high, second, donor, total

    @cute.jit
    def _eco_peak_move(self, base: Uint64, slab: cute.Pointer, epoch: Uint32,
                       high: Uint32, second: Uint32, donor: Uint32, total: Uint32,
                       second_pass: cutlass.Constexpr):
        """Commit at most one legal full block or canonical tail."""
        tid = Uint32(cute.arch.thread_idx()[0])
        width = self.physical // self.ranks
        key = Uint32(0)
        local = tid // Uint32(self.eco_max_copies)
        copy_idx = tid % Uint32(self.eco_max_copies)
        src = donor * Uint32(width) + local
        if high > second and local < Uint32(width):
            qa = self._eco_s(slab, self.eco_quota_off, src)
            if qa > Uint32(0) and self._eco_s(slab, self.eco_act_off, src) != Uint32(0):
                e = self._eco_s(slab, self.eco_phy_off, src)
                if cutlass.const_expr(self.static_replicas):
                    dst = Uint32(0x7fff)
                    if copy_idx < self._plan_ncopies(base, slab, e):
                        dst = self._plan_slot(base, slab, e, copy_idx)
                else:
                    dst = self._eco_copy(base, e, copy_idx)
                if dst < Uint32(self.physical) and dst // Uint32(width) != donor:
                    qb = self._eco_s(slab, self.eco_quota_off, dst)
                    before = self._eco_s(slab, self.eco_T_off, dst // Uint32(width))
                    for part in cutlass.range_constexpr(2):
                        amount = qa % Uint32(self.max_m) if part else Uint32(self.max_m)
                        if amount > Uint32(0) and amount <= qa:
                            shed, inc, fits = self._eco_transfer_cost(qa, qb, amount)
                            after = before + inc
                            peak = max(second, max(high - shed, after))
                            improves = peak < high
                            if cutlass.const_expr(second_pass):
                                improves = improves and high - peak >= Uint32(self.second_min_gain)
                            if fits and improves and (Int32(after) - Int32(self.eco_slack)) * Int32(self.ranks) <= Int32(total):
                                # Prefer an already active destination, then stable slot/copy/unit order.
                                tie = Uint32(2047) - (tid * Uint32(2) + Uint32(part))
                                key = max(key, ((high - peak) << Uint32(12)) |
                                          (Uint32(qb > Uint32(0)) << Uint32(11)) | tie)
        best_warp = cute.arch.warp_redux_sync(key, 'max')
        if tid % Uint32(32) == Uint32(0):
            self._eco_set(slab, self.eco_grp_off, tid // Uint32(32), best_warp)
        cute.arch.sync_threads()
        if tid < Uint32(32):
            selected = Uint32(0)
            if tid < Uint32(self.threads // 32):
                selected = self._eco_s(slab, self.eco_grp_off, tid)
            selected = cute.arch.warp_redux_sync(selected, 'max')
            if tid == Uint32(0):
                if cutlass.const_expr(self.second_min_gain > 0 and not second_pass):
                    # Outside the warp-reduction slots; read after the existing CTA barrier.
                    self._eco_set(slab, self.eco_grp_off, Uint32(self.threads // 32), selected)
                if cutlass.const_expr(self.ready_clocks):
                    ready_record = self._ready_row(base, epoch)
                    gain = Uint64(selected >> Uint32(12))
                    if cutlass.const_expr(second_pass):
                        # High word: zero means skipped, otherwise 1 + accepted gain.
                        ready_record[3] = ready_record[3] | ((gain + Uint64(1)) << Uint32(32))
                    else:
                        ready_record[3] = gain
                        ready_record[5] = Uint64(high)
                if selected != Uint32(0):
                    choice = Uint32(2047) - (selected & Uint32(2047))
                    pair, part = choice // Uint32(2), choice % Uint32(2)
                    a = donor * Uint32(width) + pair // Uint32(self.eco_max_copies)
                    e = self._eco_s(slab, self.eco_phy_off, a)
                    b = self._plan_slot(base, slab, e, pair % Uint32(self.eco_max_copies))
                    qa, qb = self._eco_s(slab, self.eco_quota_off, a), self._eco_s(slab, self.eco_quota_off, b)
                    amount = qa % Uint32(self.max_m) if part else Uint32(self.max_m)
                    shed, inc, _ = self._eco_transfer_cost(qa, qb, amount)
                    self._eco_move(slab, a, b, part)
                    self._eco_set(slab, self.eco_quota_off, a, qa - amount)
                    self._eco_set(slab, self.eco_quota_off, b, qb + amount)
                    recv = b // Uint32(width)
                    self._eco_set(slab, self.eco_T_off, donor, high - shed)
                    self._eco_set(slab, self.eco_T_off, recv, self._eco_s(slab, self.eco_T_off, recv) + inc)
        cute.arch.sync_threads()

    @cute.jit
    def _eco_do_auction_round(self, base: Uint64, slab: cute.Pointer, fine_round: Uint32):
        """One auction round; returns the number of accepted moves (L182-265).

        This is `unit_ref._auction_round` with hop2 = False. EP8/EP16 have a
        complete rank graph, so every two-hop path has an equivalent one-hop
        move; the SM100 build also uses zero two-hop rounds at these EP sizes
        (`eco_unit_config`), so nothing is simplified away.

        Offer layout (8 words): 0 receiver, 1 -t_source, 2 value,
        3 source slot, 4 limit (= t_source), 5 destination slot,
        6 receiver increase, 7 unit kind (0 full, 1 canonical tail, or 8/16/32 rows).
        """
        tid, _, _ = cute.arch.thread_idx()
        P, E, R = self.physical, self.eco_logical, self.ranks
        S = P // R
        # ---- 0. total time (L184) ----------------------------------------
        if tid == 0:
            tot = Uint32(0)
            for r in cutlass.range_constexpr(R):
                tot = tot + self._eco_s(slab, self.eco_T_off, Uint32(r))
            self._eco_set(slab, self.eco_tot_off, Uint32(0), tot)
            if cutlass.const_expr(self.matrix):
                self._eco_set(slab, self.eco_candidates_off, Uint32(0), Uint32(0))
            self._eco_set(slab, self.eco_nof_off, Uint32(0), Uint32(0))
        cute.arch.sync_threads()
        tot = self._eco_s(slab, self.eco_tot_off, Uint32(0))

        # ---- 1. per slot: its best destination (L196-217) ----------------
        # One thread per slot; parallel-safe because each writes only its own.
        for s0 in cutlass.range(tid, P, self.threads):
            e = self._eco_s(slab, self.eco_phy_off, s0)
            nc = self._plan_ncopies(base, slab, e)
            r0 = s0 // Uint32(S)
            tmax = self._eco_s(slab, self.eco_T_off, r0)
            hit = Uint32(0)
            if (nc > Uint32(1)
                    and self._eco_s(slab, self.eco_act_off, s0) != Uint32(0)
                    and tmax * Uint32(R) > tot
                    and (self._eco_s(slab, self.eco_y_off, s0) > Uint32(0)
                         or self._eco_hp(slab, s0) == Uint32(1))):
                shed, ip = self._eco_out(slab, s0)
                bv = Uint32(0)
                bs = Uint32(0)
                bi = Uint32(0)
                for k in cutlass.range_constexpr(self.eco_max_copies):
                    if k < nc:
                        s1 = self._plan_slot(base, slab, e, k)
                        if s1 != s0:
                            in1 = self._eco_in(slab, s1, ip)
                            v = self._eco_s(slab, self.eco_T_off, s1 // Uint32(S)) + in1
                            # keep the receiver below the source (L204)
                            if v < tmax:
                                if (hit == Uint32(0) or v < bv
                                        or (v == bv and s1 < bs)):
                                    hit = Uint32(1)
                                    bv = v
                                    bs = s1
                                    bi = in1
                if cutlass.const_expr(self.fine_auction):
                    if fine_round != Uint32(0):
                        hit, bs, bv, bi, shed, ip = self._eco_small_bid(
                            base, slab, e, s0, tmax, tot, hit, bs, bv, bi, shed, ip)
                if cutlass.const_expr(self.matrix):
                    # P=448: the low 16 bits count eligible donors, high bits count
                    # donors with any destination strictly below the source after adding a unit.
                    self._eco_inc(slab, self.eco_candidates_off, Uint32(0), Uint32(1) + (hit << Uint32(16)))
                if hit != Uint32(0):
                    self._eco_set(slab, self.eco_cks_off, s0, bs)
                    self._eco_set(slab, self.eco_ckv_off, s0, bv)
                    self._eco_set(slab, self.eco_cki_off, s0, bi)
                    self._eco_set(slab, self.eco_ckh_off, s0, shed)
                    self._eco_set(slab, self.eco_ckp_off, s0, ip)
                    # Preserve the full two cost words. The measured models
                    # can exceed 20 bits; slot tie breakers are compared below.
                    after0 = tmax - shed
                    kk = after0 if after0 > bv else bv
                    self._eco_key_set(
                        slab, s0,
                        (Uint64(kk) << Uint64(32)) | Uint64(bv))
            self._eco_set(slab, self.eco_hit_off, s0, hit)
        cute.arch.sync_threads()

        # ---- 2'. offers: each slot self-determines the prefix (SM100 L138-175)
        # The reference sorts a rank's candidates and offers them while the
        # accumulated shed is still below the rank's excess. That is equivalent
        # to, for each candidate independently:
        #     shed of all candidates with a SMALLER key  <  excess   ->  offer
        # (strict `<` matches unit_ref's sorted-prefix truncation exactly). The
        # outer "which offer number" loop therefore disappears: one thread per
        # slot instead of one per source rank, 60 iterations instead of 3600.
        if tid == 0:
            self._eco_set(slab, self.eco_nof_off, Uint32(0), Uint32(0))
        cute.arch.sync_threads()
        for s0 in cutlass.range(tid, P, self.threads):
            if self._eco_s(slab, self.eco_hit_off, s0) != Uint32(0):
                r0 = s0 // Uint32(S)
                tmax = self._eco_s(slab, self.eco_T_off, r0)
                if tmax * Uint32(R) > tot:
                    # unit_ref breaks out of its sorted offer loop at
                    # `shed * R >= excess`, i.e. it offers while
                    # `shed * R < tmax * R - tot`. (SM100 L316 writes exactly
                    # this as `excl * kR < tmax * kR - tot`.) Comparing raw
                    # sheds without the `* R` scale keeps far too many offers.
                    excess = tmax * Uint32(R) - tot
                    my_key = self._eco_key_get(slab, s0)
                    my_dest = self._eco_s(slab, self.eco_cks_off, s0)
                    excl = Uint32(0)
                    for j in cutlass.range(S):
                        sj = r0 * Uint32(S) + Uint32(j)
                        if self._eco_s(slab, self.eco_hit_off, sj) != Uint32(0):
                            key = self._eco_key_get(slab, sj)
                            before = key < my_key
                            if key == my_key:
                                dest = self._eco_s(slab, self.eco_cks_off, sj)
                                before = dest < my_dest or (dest == my_dest and sj < s0)
                            if before:
                                excl = excl + self._eco_s(slab, self.eco_ckh_off, sj)
                    if excl * Uint32(R) < excess:
                        # `nof` lives in the plan's smem slab, so the atomic is
                        # a shared-memory one (same helper stage 3 uses).
                        idx = self._eco_inc(slab, self.eco_nof_off, Uint32(0),
                                            Uint32(1))
                        self._eco_setof(slab, idx, 0,
                                        self._eco_s(slab, self.eco_cks_off, s0) // Uint32(S))
                        self._eco_setof(slab, idx, 1, Uint32(0) - tmax)
                        self._eco_setof(slab, idx, 2,
                                        self._eco_s(slab, self.eco_ckv_off, s0))
                        self._eco_setof(slab, idx, 3, s0)
                        self._eco_setof(slab, idx, 4, tmax)
                        self._eco_setof(slab, idx, 5,
                                        self._eco_s(slab, self.eco_cks_off, s0))
                        self._eco_setof(slab, idx, 6,
                                        self._eco_s(slab, self.eco_cki_off, s0))
                        self._eco_setof(slab, idx, 7,
                                        self._eco_s(slab, self.eco_ckp_off, s0))
        cute.arch.sync_threads()
        cute.arch.sync_threads()

        # ---- 3. group the offers by receiver (L253-254) ------------------
        # Step 3a: count the offers of every receiver. Step 3b: prefix sums of
        # those COUNTS give each receiver's segment base. (Using the per-source
        # counts here instead would hand several receivers overlapping
        # segments and silently mix up their offers.)
        if tid == 0:
            total_offers = Uint32(0)
            for r in cutlass.range_constexpr(R):
                self._eco_set(slab, self.eco_gcnt_off, Uint32(r), Uint32(0))
            self._eco_set(slab, self.eco_nacc_off, Uint32(0), Uint32(0))
        cute.arch.sync_threads()
        # [ECO-AUC] Offers are now COMPACT (stage 2 claims them with a global
        # atomic on `nof`), so the scan is 0..nof instead of all R*S slots, and
        # the per-source `rcnt` guard is no longer needed.
        nof_now = self._eco_s(slab, self.eco_nof_off, Uint32(0))
        if nof_now > Uint32(P):
            nof_now = Uint32(P)
        for item in cutlass.range(tid, nof_now, self.threads):
            rcv = self._eco_of(slab, item, 0)
            if rcv < Uint32(R):
                self._eco_inc(slab, self.eco_gcnt_off, rcv, Uint32(1))
        cute.arch.sync_threads()
        if tid == 0:
            total_offers = Uint32(0)
            for r in cutlass.range_constexpr(R):
                self._eco_set(slab, self.eco_gof_off, Uint32(r), total_offers)
                total_offers = total_offers + self._eco_s(slab, self.eco_gcnt_off, Uint32(r))
                self._eco_set(slab, self.eco_gcnt_off, Uint32(r), Uint32(0))
            self._eco_set(slab, self.eco_gof_off, Uint32(R), total_offers)
            self._eco_set(slab, self.eco_nof_off, Uint32(0), total_offers)
        cute.arch.sync_threads()
        for item in cutlass.range(tid, nof_now, self.threads):
            rcv = self._eco_of(slab, item, 0)
            if rcv < Uint32(R):
                pos = self._eco_inc(slab, self.eco_gcnt_off, rcv, Uint32(1))
                self._eco_set(slab, self.eco_grp_off,
                              self._eco_s(slab, self.eco_gof_off, rcv) + pos, item)
        cute.arch.sync_threads()

        # ---- 4. one thread per receiver: sort its offers, accept a prefix -
        for rcv in cutlass.range(tid, R, self.threads):
            b = self._eco_s(slab, self.eco_gof_off, rcv)
            cnt = self._eco_s(slab, self.eco_gof_off, rcv + Uint32(1)) - b
            # selection sort on (-t_source, value, source slot); the source
            # slot makes the key a total order, so ties never matter
            for i in cutlass.range(cnt):
                oi = self._eco_s(slab, self.eco_grp_off, b + i)
                bi = i
                bk0 = self._eco_of(slab, oi, 1)
                bk1 = self._eco_of(slab, oi, 2)
                bk2 = self._eco_of(slab, oi, 3)
                for j in cutlass.range(cnt):
                    if j > i:
                        oj = self._eco_s(slab, self.eco_grp_off, b + j)
                        k0 = self._eco_of(slab, oj, 1)
                        k1 = self._eco_of(slab, oj, 2)
                        k2 = self._eco_of(slab, oj, 3)
                        if (k0 < bk0 or (k0 == bk0 and (k1 < bk1
                                or (k1 == bk1 and k2 < bk2)))):
                            bk0 = k0
                            bk1 = k1
                            bk2 = k2
                            bi = j
                if bi != i:
                    swap = self._eco_s(slab, self.eco_grp_off, b + i)
                    self._eco_set(slab, self.eco_grp_off, b + i,
                                  self._eco_s(slab, self.eco_grp_off, b + bi))
                    self._eco_set(slab, self.eco_grp_off, b + bi, swap)
            # accept the prefix; two breaks stop before the receiver passes
            # the source or mean + slack (L257-259)
            cur = self._eco_s(slab, self.eco_T_off, rcv)
            nacc = Uint32(0)
            stopped = Uint32(0)
            for i in cutlass.range(cnt):
                oi = self._eco_s(slab, self.eco_grp_off, b + i)
                inc = self._eco_of(slab, oi, 6)
                lim = self._eco_of(slab, oi, 4)
                nxt = cur + inc
                # The two acceptance constraints (unit_ref L257-259): never
                # push the receiver past the source, never past mean + slack.
                # A staged loop cannot `break`, so `stopped` gates the body.
                if (stopped == Uint32(0) and nxt < lim
                        and (Int32(nxt) - Int32(self.eco_slack)) * Int32(R) <= Int32(tot)):
                    cur = nxt
                    self._eco_set(slab, self.eco_grp_off, b + nacc, oi)
                    nacc = nacc + Uint32(1)
                elif stopped == Uint32(0):
                    stopped = Uint32(1)
            self._eco_set(slab, self.eco_acc_off, rcv, nacc)
        cute.arch.sync_threads()

        # ---- 5. apply every accepted move, in accept order (L261-265) ----
        # One thread: a receiver's moves are order-dependent (a partial unit
        # can leave a slot another offer fills), and the reference applies them
        # serially. Accepted counts are tiny (bounded by the excess).
        if tid == 0:
            for rcv in cutlass.range_constexpr(R):
                b = self._eco_s(slab, self.eco_gof_off, Uint32(rcv))
                nacc = self._eco_s(slab, self.eco_acc_off, Uint32(rcv))
                committed = Uint32(0)
                for i in cutlass.range(nacc):
                    oi = self._eco_s(slab, self.eco_grp_off, b + i)
                    src = self._eco_of(slab, oi, 3)
                    dst = self._eco_of(slab, oi, 5)
                    kind = self._eco_of(slab, oi, 7)
                    if cutlass.const_expr(self.fine_auction):
                        if fine_round != Uint32(0):
                            committed = committed + self._eco_commit_bid(slab, src, dst, kind, tot)
                        else:
                            self._eco_move(slab, src, dst, kind)
                    else:
                        self._eco_move(slab, src, dst, kind)
                if cutlass.const_expr(self.fine_auction):
                    if fine_round != Uint32(0):
                        self._eco_set(slab, self.eco_acc_off, Uint32(rcv), committed)
        cute.arch.sync_threads()
        if tid == 0:
            n = Uint32(0)
            for rcv in cutlass.range_constexpr(R):
                n = n + self._eco_s(slab, self.eco_acc_off, Uint32(rcv))
            self._eco_set(slab, self.eco_nacc_off, Uint32(0), n)
        cute.arch.sync_threads()
        cute.arch.sync_threads()
        return self._eco_s(slab, self.eco_nacc_off, Uint32(0))

    @cute.jit
    def _eco_plan(self, base: Uint64, peers: cute.Pointer, rank: Uint32,
                  tokens: Uint32, slab: cute.Pointer):
        """Compute this call's per-slot quota and publish it (spec §5.4).

        Mirrors eco_ref/plan_port.py::_eco_plan_assign:
          wait for counts -> static tables -> D_e over ALL ranks ->
          unit count / partial size -> single-copy units -> cold or warm ->
          auction rounds -> publish quota / quota_start / next warm state.
        """
        tid, _, _ = cute.arch.thread_idx()
        P, E, R = self.physical, self.eco_logical, self.ranks
        bm = self.max_m
        ready = self._field(base, 'eco_ready', Uint32)
        epoch = ld_acquire_gpu_u32(self._field(base, 'header', Uint32))
        if cutlass.const_expr(self.plan_dispatch):
            if tid == 0:
                st_release_u32(ready + 3, epoch + Uint32(1), False)
        # [T17-PERLAYER] read/write THIS layer's row of the warm-plan state.
        # Must come AFTER `epoch` is read: the row is (epoch - 1) % n_layers.
        state = self._eco_state_ptr(base, epoch)
        plan_start = Uint64(0)
        if cutlass.const_expr(self.ready_timing):
            if tid == 0:
                plan_start = read_globaltimer()

        # ---- 1. wait until every rank published its eco_counts row ---------
        # slot 3 = plan entry (before the wait), slot 4 = counts seen.
        # 4-3 is the cost of the counts channel itself.
        if tid == 0:
            self._eco_trace(base, 3)   # (older 30-slot view) plan entry
            self._eco_tl_write_tag(base, epoch, epoch)                 # step_tag
            self._eco_tl_write(base, epoch, 2, read_globaltimer())     # plan_start
        if tid == 0:
            wait_epoch(ready, epoch + Uint32(1), False)
        cute.arch.sync_threads()
        if tid == 0:
            self._eco_trace(base, 4)   # (older view) counts seen
            self._eco_tl_write(base, epoch, 3, read_globaltimer())     # counts_seen

        # ══════════════════════════════════════════════════════════════════
        # [ECO-WARP] Warp specialisation, exactly like SM100
        # (`eco_unit_kernel.cu` L132-360):
        #
        #   warp 0        -> stage the static tables      (96 threads in SM100)
        #   warps 1..15   -> counts + broadcast + peer wait (`helper_sync`)
        #   bar.sync 1,512 -> the single join point (`plan_sync`)
        #
        # Both halves run at the same time; the CTA only meets again at the
        # join. SM100 names the barriers 1 (plan, 512) and 2 (helper, 480).
        # ══════════════════════════════════════════════════════════════════
        warp = tid // Uint32(32)
        gen = epoch & Uint32(1)
        peer_table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
        head = self._field(base, 'header', Uint32)

        if warp == Uint32(0):
            # ---- static tables: phy[slot] and act[slot] -------------------
            # `act` marks the copies the plan may split an expert over; the
            # passive duplicates a rank holds are never planned (unit_ref L36).
            if cutlass.const_expr(self.static_replicas):
                index = self._field(base, 'eco_replica_index', Uint32)
                if cutlass.const_expr(self.eco_per_layer):
                    layer = (epoch + Uint32(self.n_layers - 1)) % Uint32(self.n_layers)
                    index = index + Uint64(layer) * Uint64(self.replica_row_words)
                for i in cutlass.range(tid, self.replica_shared_words, 32):
                    self._eco_set(slab, self.eco_index_off, i, index[i])
                for s in cutlass.range(tid, P, 32):
                    packed = index[Uint32(self.replica_shared_words) + s]
                    self._eco_set(slab, self.eco_phy_off, s, packed & Uint32(0xffff))
                    self._eco_set(slab, self.eco_act_off, s, packed >> Uint32(16))
            else:
                for s in cutlass.range(tid, P, 32):
                    phy = self._eco_phy(base, s)
                    self._eco_set(slab, self.eco_phy_off, s, phy)
                    nc = self._eco_ncopies(base, phy)
                    act = Uint32(0)
                    for k in cutlass.range_constexpr(self.eco_max_copies):
                        if k < nc:
                            if self._eco_slot_of(base, phy, k) == s:
                                act = Uint32(1)
                    self._eco_set(slab, self.eco_act_off, s, act)
        else:
            # ---- counts + broadcast (warps 1..15, helper barriers only) ---
            self._eco_count_and_broadcast(base, peers, rank, tokens, tid, gen)
            # After the helper barrier every helper has written its row.
            if tid == Uint32(32):
                st_release_u32(head + Uint32(24), epoch, True)

        # plan_sync: every warp meets here (SM100 `bar.sync 1, 512`).
        sync_aligned(512, 1)
        # ---- wait for every peer's row (all warps) -------------------------
        if tid < self.ranks:
            wait_epoch(self._field(Uint64(peer_table[tid]), 'header', Uint32)
                       + Uint32(24), epoch, True)
        cute.arch.sync_threads()

        # ---- 3. demand per logical expert, summed over ALL ranks -----------
        # Every active copy of an expert receives that expert's complete route
        # stream, so one copy's per-source histogram sums to D_e. Reading only
        # this rank's row would make D_e 1/R of the truth (spec §5.5).
        # [ECO-SM90] Read LOCAL only: every rank broadcast its row into OUR
        # buffer before the barrier (SM100 L293 write / L304-341 read).
        for e in cutlass.range(tid, E, self.threads):
            if cutlass.const_expr(self.static_replicas):
                s0 = self._plan_slot(base, slab, Uint32(e), 0)
            else:
                s0 = self._eco_copy(base, Uint32(e), 0)
            running = Uint32(0)
            if s0 != Uint32(0x7FFF):
                slot = s0 & Uint32(0x7FFF)
                for r in cutlass.range_constexpr(R):
                    # [ECO-DBUF] only this call's half of the double buffer
                    running += self._field(base, 'eco_counts', Uint32)[
                        gen * Uint32(R * P) + r * P + slot]
            self._eco_set(slab, self.eco_n_off, e, running)
        cute.arch.sync_threads()
        if tid == 0:
            self._eco_trace(base, 17)  # [ECO-MEAS] static tables + D_e done
            self._eco_tl_write(base, epoch, 4, read_globaltimer())     # static_done

        # ---- 4'. NULL PLAN gate [ECO-MEAS] ---------------------------------
        # Cost decomposition only: keep step 1-3 (wait / static tables / D_e)
        # and replace everything downstream with the trivial split -- every
        # active copy of an expert gets nothing except the FIRST one, which
        # takes the expert's whole stream. This is NOT a policy: it measures
        # what the plan's cold/warm + auction + fine-publish section costs.
        if cutlass.const_expr(self.eco_null_plan):
            quota_f = self._field(base, 'eco_quota', Uint32)
            qstart_f = self._field(base, 'eco_quota_start', Uint32)
            for e in cutlass.range(tid, E, self.threads):
                n = self._eco_s(slab, self.eco_n_off, e)
                first = Uint32(0xFFFFFFFF)
                # NOTE: `range_constexpr` unrolls in Python, so it cannot hold
                # a `continue`; the skip conditions are nested instead.
                for k in cutlass.range_constexpr(self.eco_max_copies):
                    raw = self._eco_copy(base, Uint32(e), k)
                    if raw != Uint32(0x7FFF):
                        sl = raw & Uint32(0x7FFF)
                        if self._eco_s(slab, self.eco_act_off, sl) != Uint32(0):
                            if first == Uint32(0xFFFFFFFF):
                                first = sl
                for k in cutlass.range_constexpr(self.eco_max_copies):
                    raw = self._eco_copy(base, Uint32(e), k)
                    if raw != Uint32(0x7FFF):
                        sl = raw & Uint32(0x7FFF)
                        is_first = Uint32(1) if sl == first else Uint32(0)
                        quota_f[sl] = n * is_first
                        qstart_f[sl] = Uint32(0)
            # Keep the warm-start state coherent so the next call still takes
            # the warm path: this gate must not silently turn steady state
            # into cold (that would inflate the very cost being measured).
            # (helper call: a `self._field(...)` expression inside a dynamic
            # `for` makes the DSL try to stage the kernel object itself)
            for e in cutlass.range(tid, E, self.threads):
                self._eco_publish_count_state(base, slab, e, epoch)
            cute.arch.sync_threads()
            fence_sys()
            if cutlass.const_expr(self.split_exchange):
                self._send_replica_indices(base, peers, rank, tokens, epoch)
            if tid == 0:
                # [ECO-DBUF] No "counts consumed" token any more: the panel is
                # double buffered, so there is nothing for the next call to
                # wait on. `eco_ready[1]` is still the plan-published token the
                # replica slots wait for.
                st_release_u32(ready + Uint32(1), epoch + Uint32(1), False)
            return

        # ---- 4. plan state: no partial, no units, k / rem per expert ------
        for e in cutlass.range(tid, E, self.threads):
            self._eco_set(slab, self.eco_part_off, e, Uint32(0xFFFFFFFF))
            n = self._eco_s(slab, self.eco_n_off, e)
            k = (n + Uint32(bm - 1)) // Uint32(bm)
            self._eco_set(slab, self.eco_k_off, e, k)
            self._eco_set(slab, self.eco_rem_off, e,
                          Uint32(0) if n == Uint32(0)
                          else n - (k - Uint32(1)) * Uint32(bm))
        for s in cutlass.range(tid, P, self.threads):
            self._eco_set(slab, self.eco_y_off, s, Uint32(0))
        cute.arch.sync_threads()

        # ---- 5. single-copy experts: their units are fixed up front -------
        for s in cutlass.range(tid, P, self.threads):
            phy = self._eco_s(slab, self.eco_phy_off, s)
            if (self._eco_s(slab, self.eco_act_off, s) != Uint32(0)
                    and self._plan_ncopies(base, slab, phy) == Uint32(1)):
                n = self._eco_s(slab, self.eco_n_off, phy)
                if n > Uint32(0):
                    self._eco_set(slab, self.eco_y_off, s,
                                  self._eco_s(slab, self.eco_k_off, phy) - Uint32(1))
                    self._eco_set(slab, self.eco_part_off, phy, s)
        cute.arch.sync_threads()

        # ---- 6. warm iff the previous call left counts (unit_ref L102-105) -
        if tid == 0:
            prev = Uint32(0)
            for e in cutlass.range_constexpr(E):
                prev = prev + state[P + e]
            self._eco_set(slab, self.eco_flag_off, Uint32(0),
                          Uint32(1) if prev > Uint32(0) else Uint32(0))
        cute.arch.sync_threads()
        warm = self._eco_s(slab, self.eco_flag_off, Uint32(0)) != Uint32(0)
        rounds = Uint32(0)
        if warm:
            self._eco_do_warm(base, slab, epoch)
            rounds = Uint32(self.eco_rounds)
        else:
            self._eco_do_cold(base, slab)
            rounds = Uint32(self.eco_cold_rounds)
        if tid == 0:
            self._eco_trace(base, 18)  # [ECO-MEAS] cold/warm done
            self._eco_tl_write(base, epoch, 5, read_globaltimer())     # coldwarm_done

        # [ECO-MEAS] Publish which path this call took, so the host can prove
        # steady state is warm (a cold steady state would run 6 auction rounds
        # instead of 1 and silently charge that to the plan's cost).
        if cutlass.const_expr(self.eco_trace):
            if tid == 0:
                tr = self._field(base, 'eco_trace', Uint64)
                st_global_u64(tr + Uint64(30), Uint64(1) if warm else Uint64(0))
                st_global_u64(tr + Uint64(31), Uint64(rounds))

        # ---- 7. auction rounds (stops early when nothing is accepted) -----
        auction_start = Uint64(0)
        if cutlass.const_expr(self.auction_granularity_audit):
            if tid == 0:
                auction_start = read_globaltimer()
        self._eco_emit_quota(slab)
        # [ECO-MEAS] `eco_no_auction` is a compile-time gate: the whole block
        # disappears from the cubin, so it measures the auction itself and
        # nothing else (cold/warm still run above).
        actual_rounds, offers, accepted = Uint32(0), Uint32(0), Uint32(0)
        donors, feasible, empty_rounds, rejected_rounds = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
        small = Uint32(0)
        if not cutlass.const_expr(self.eco_no_auction):
            more = Uint32(1)
            for _it in cutlass.range(rounds):
                if more != Uint32(0):
                    self._eco_rank_time(slab, self.eco_quota_off, self.eco_T_off)
                    fine_round = Uint32(0)
                    if cutlass.const_expr(self.fine_auction):
                        fine_round = Uint32(warm and _it + Uint32(1) == rounds)
                    moves = self._eco_do_auction_round(base, slab, fine_round)
                    if cutlass.const_expr(self.auction_granularity_audit and self.fine_auction):
                        small = small + (moves >> Uint32(16))
                        moves = moves & Uint32(65535)
                    if cutlass.const_expr(self.matrix):
                        actual_rounds = actual_rounds + Uint32(1)
                        submitted = self._eco_s(slab, self.eco_nof_off, Uint32(0))
                        candidates = self._eco_s(slab, self.eco_candidates_off, Uint32(0))
                        donors = donors + (candidates & Uint32(65535))
                        feasible = feasible + (candidates >> Uint32(16))
                        offers = offers + submitted
                        empty_rounds = empty_rounds + Uint32(submitted == Uint32(0))
                        rejected_rounds = rejected_rounds + Uint32(submitted > Uint32(0) and moves == Uint32(0))
                        accepted = accepted + moves
                    if moves == Uint32(0):
                        more = Uint32(0)
                    elif fine_round == Uint32(0):
                        self._eco_emit_quota(slab)
        if cutlass.const_expr(self.matrix):
            if tid == 0:
                off = (epoch % Uint32(1000 * self.n_layers)) * Uint32(7)
                counters = self._field(base, 'auction_counts', Uint32) + off
                counters[0], counters[1], counters[2] = actual_rounds, offers, accepted
                counters[3], counters[4] = donors, feasible
                counters[5], counters[6] = empty_rounds, rejected_rounds
                if cutlass.const_expr(self.auction_granularity_audit):
                    small_counts = self._field(base, 'auction_small', Uint32)
                    row = epoch % Uint32(1000 * self.n_layers)
                    small_counts[row] = small
                    auction_ns = self._field(base, 'auction_ns', Uint32)
                    auction_ns[row] = Uint32(read_globaltimer() - auction_start)
        if tid == 0:
            self._eco_trace(base, 19)  # [ECO-MEAS] auction rounds done
            self._eco_tl_write(base, epoch, 6, read_globaltimer())     # auction_done

        if cutlass.const_expr(self.peak_move):
            # Reuse the final price reduction that traced runs already perform.
            self._eco_rank_time(slab, self.eco_quota_off, self.eco_T_off)
            if warm:
                high, second, donor, total = self._eco_peak_ranks(slab)
                self._eco_peak_move(base, slab, epoch, high, second, donor, total, False)
                if cutlass.const_expr(self.second_min_gain > 0):
                    if self._eco_s(slab, self.eco_grp_off, Uint32(self.threads // 32)) != Uint32(0):
                        high, second, donor, total = self._eco_peak_ranks(slab)
                        # A single donor cannot lower the global peak below the runner-up.
                        if high - second >= Uint32(self.second_min_gain):
                            self._eco_peak_move(base, slab, epoch, high, second, donor, total, True)
        # ---- 8. publish quota / quota_start and the next warm state -------
        # quota_start is the offset of this copy's slice inside the expert's
        # canonical order: the sum of the quotas of the active copies that
        # precede it (unit_ref's ascending-slot copy order).
        for s in cutlass.range(tid, P, self.threads):
            self._eco_publish_slot(base, slab, s, epoch)
        for e in cutlass.range(tid, E, self.threads):
            self._eco_publish_count_state(base, slab, e, epoch)
        cute.arch.sync_threads()
        # ---- [PLAN-PRED] Export the FINAL T[r] BEFORE releasing the plan --
        # `ready[1]` is what every replica slot waits on; publishing it and
        # THEN doing more cooperative work (which contains a `sync_threads`)
        # lets the peers start pulling while this CTA is still inside the plan,
        # and the layer never completes (observed: stuck at Iteration 0 with
        # the GPUs at 100% for 15 min). All the plan's work must finish first.
        if cutlass.const_expr(self.eco_trace or self.long_cost):
            if not cutlass.const_expr(self.peak_move):
                self._eco_rank_time(slab, self.eco_quota_off, self.eco_T_off)
            if tid == Uint32(0):
                if cutlass.const_expr(self.long_cost):
                    long_row = self._long_row(base, epoch)
                    long_row[4] = Uint64(epoch)
                    long_row[5] = Uint64(self._eco_s(slab, self.eco_T_off, rank))
                if cutlass.const_expr(self.eco_trace):
                    for _r in cutlass.range_constexpr(self.ranks):
                        self._pull_tl_write_raw(base, epoch, Uint32(24) + Uint32(_r),
                                                Uint32(self._eco_s(slab, self.eco_T_off, Uint32(_r))))
        cute.arch.sync_threads()
        fence_sys()
        if cutlass.const_expr(self.split_exchange):
            self._send_replica_indices(base, peers, rank, tokens, epoch)
        if tid == 0:
            self._fine(base, epoch, 21, rank, Uint32(0), Uint32(0), Uint32(0))
            self._eco_trace(base, 5)   # [ECO-MEAS] quota + warm state published
            self._eco_tl_write(base, epoch, 7, read_globaltimer())     # plan_end
            if cutlass.const_expr(self.ready_timing):
                ready_record = self._ready_row(base, epoch)
                ready_record[4] = read_globaltimer() - plan_start
            st_release_u32(ready + Uint32(1), epoch + Uint32(1), False)


    # [ECO-TRACE] per-step x per-rank raw timeline geometry
    ECO_TL_STEPS = 256
    ECO_TL_SLOTS = 21

    @cute.jit
    def _fine(self, base: Uint64, epoch: Uint32, kind: cutlass.Constexpr,
              ident: Uint32, a0: Uint32, a1: Uint32, a2: Uint32,
              a3: Uint32 = Uint32(0), a4: Uint32 = Uint32(0),
              use_step: cutlass.Constexpr = False):
        """[ECO-FINE] Append one 8-word record to the flat `fine_tl` log.

        One global atomic per event gives each record a slot, so the array
        order is the emission order and the analyser can merge events from
        different CTAs/slots by timestamp without any per-type sort.
        Every record carries its `epoch`, so no reset is needed between
        captured calls.
        """
        if cutlass.const_expr(self.fine_trace):
            # [ECO-FINE] The CALLER owns the "one writer" predicate: dispatch
            # sites use `tid == 0`, the consumer uses `tid == 128` (its own
            # thread 0). Filtering on `tid == 0` here would silently drop every
            # consumer record (measured: zero type 6/7 rows).
            if cutlass.const_expr(use_step):
                # [ECO-FINE] The consumer is a RESIDENT CTA: its `epoch` was
                # captured once at kernel entry and is stale. `eco_tl_step` is
                # republished by dispatch every call, so read it HERE -- not at
                # the call site, where a staged `if tid == 0:` block cannot
                # carry the resulting value across.
                self._fine_emit(base, Uint32(self._field(base, 'eco_tl_step', Uint32)[0]),
                                kind, ident, a0, a1, a2, a3, a4)
            else:
                self._fine_emit(base, epoch, kind, ident, a0, a1, a2, a3, a4)

    @cute.jit
    def _fine_emit(self, base: Uint64, epoch: Uint32, kind: cutlass.Constexpr,
                   ident: Uint32, a0: Uint32, a1: Uint32, a2: Uint32,
                   a3: Uint32 = Uint32(0), a4: Uint32 = Uint32(0)):
        """[ECO-FINE] Body of `_fine`; only thread 0 of a CTA reaches here."""
        if cutlass.const_expr(self.fine_trace):
            # A staged `if` cannot `return`, so the floor is nested instead.
            if cutlass.const_expr(self.fine_min_epoch > 0):
                if epoch >= Uint32(self.fine_min_epoch):
                    self._fine_body(base, epoch, kind, ident, a0, a1, a2, a3, a4)
            else:
                self._fine_body(base, epoch, kind, ident, a0, a1, a2, a3, a4)

    @cute.jit
    def _fine_body(self, base: Uint64, epoch: Uint32, kind: cutlass.Constexpr,
                   ident: Uint32, a0: Uint32, a1: Uint32, a2: Uint32,
                   a3: Uint32 = Uint32(0), a4: Uint32 = Uint32(0)):
        """[ECO-FINE] The write itself, after the epoch gates.

        Gating is by EPOCH FLOOR (`fine_floor`, published by the host right
        before the measured loop), not by `epoch % mod`:

          * `fine_ctr` is monotonic and the log holds 65536 records, so with
            `GC_MOE_FINE_MOD=0` the prefill calls alone filled the buffer
            (measured: the log stopped at epoch 4, i.e. four prefill layers,
            and the entire 1000-step measured window recorded NOTHING -- the
            plot then showed 12996 "M blocks" per rank where the real value is
            ~128, and a 6.7 ms "pull done" that was really a prefill call).
          * A floor keeps every call above it, so the log now holds decode
            calls from the measured window and nothing else.

        `floor == 0` (no measurement armed) means "record everything", which
        is what the standalone CPU/GPU trace scripts expect.
        """
        if cutlass.const_expr(self.fine_trace):
            floor = Uint32(self._field(base, 'fine_floor', Uint32)[0])
            if floor == Uint32(0):
                # No window armed: record everything (standalone trace runs).
                self._fine_store(base, epoch, kind, ident, a0, a1, a2, a3, a4)
            else:
                # EXACTLY the first `FINE_EPOCHS` layer calls at/after the
                # measured-window anchor. One decode step is 40 layer calls and
                # each carries ~38 task rows per M block, so a whole step is
                # ~390k records (BS=32) to ~1.5M (BS=256) -- 6..23x the 65536
                # records the log holds, and the counter never wraps. Restricting
                # to one layer keeps ~10k (BS=32) .. ~39k (BS=256) records, which
                # fits with margin and is exactly what the timeline plot needs
                # ("one representative rank, one step, one layer").
                if epoch >= floor:
                    if epoch < floor + Uint32(self.FINE_EPOCHS):
                        self._fine_store(base, epoch, kind, ident, a0, a1, a2,
                                         a3, a4)

    @cute.jit
    def _fine_store(self, base: Uint64, epoch: Uint32, kind: cutlass.Constexpr,
                    ident: Uint32, a0: Uint32, a1: Uint32, a2: Uint32,
                    a3: Uint32 = Uint32(0), a4: Uint32 = Uint32(0)):
        """[ECO-FINE] Append one record; the caller has already gated it."""
        if cutlass.const_expr(self.fine_trace):
            ctr = self._field(base, 'fine_ctr', Uint32)
            # [ABSTRACE] RING, not a prefix: one BS256 layer emits ~59k records
            # and 262144 slots hold only ~4, so a prefix dump would return the
            # FIRST epochs (prefill leftovers) and miss the measured window
            # entirely. Wrapping the index keeps the most recent layer.
            idx = atom_add_u32(ctr, Uint32(1))
            slot = idx % Uint32(self.FINE_RECS)
            if True:
                rec = self._field(base, 'fine_tl', Uint32) + slot * Uint32(10)
                # The aligned collector seeds a device-clock origin before
                # launch. Legacy standalone tracing still latches on idx 0.
                t0p = self._field(base, 'fine_t0', Uint32)
                now_us = Uint32(read_globaltimer() // Uint64(1000))
                if idx == Uint32(0) and t0p[1] == Uint32(0):
                    t0p[0] = now_us
                    rec[0] = Uint32(0)
                else:
                    rec[0] = now_us - t0p[0]
                rec[1] = Uint32(kind)
                rec[2] = ident
                rec[3] = a0
                rec[4] = a1
                rec[5] = a2
                rec[6] = a3
                rec[7] = a4
                rec[8] = epoch

    @cute.jit
    def _fine_spin(self, base: Uint64, epoch: Uint32, blk: Uint32,
                   waiting: Uint32, slot: Uint32, seen: Uint32):
        """[ECO-FINE] Edge-triggered spinstreak marker for one consumer CTA.

        `waiting != 0` means the CTA just found no published work; the marker
        only fires on the transition into waiting (per-CTA state in
        `fine_spin`), so a tight "still nothing" loop does not flood the log.
        `waiting == 0` closes the streak (type 5).
        """
        if cutlass.const_expr(self.fine_trace):
            st = self._field(base, 'fine_spin', Uint32)
            trace_epoch = ld_acquire_gpu_u32(self._field(base, 'eco_tl_step', Uint32))
            if waiting != Uint32(0):
                if st[blk] != Uint32(1):
                    st[blk] = Uint32(1)
                    self._fine_emit(base, trace_epoch,
                                    4, blk, Uint32(0), slot, seen)
            else:
                st[blk] = Uint32(0)
                self._fine_emit(base, trace_epoch,
                                5, blk, Uint32(0), slot, Uint32(0))

    @cute.jit
    def _eco_tl_write(self, base: Uint64, step: Uint32,
                      slot: cutlass.Constexpr, ts: Uint64):
        """[ECO-TRACE] Plain store into `eco_tl[step][slot]` (us since boot).

        No min/max/sum reduction and no atomics: every call keeps its own row
        and every rank keeps its own buffer, so the analyser can still tell
        WHICH rank was slow and average over steps offline. A reduced value
        would throw exactly that information away.

        Microseconds, not nanoseconds: raw `globaltimer` ns does not fit int32
        past ~2.1 s of device uptime.
        """
        if cutlass.const_expr(self.eco_trace):
            tl = self._field(base, 'eco_tl', Uint32)
            # [ECO-TRACE] The row is the caller's OWN epoch, never a shared
            # gmem counter. Since the plan is woken BEFORE the push, call N's
            # plan can still be running when call N+1's dispatch starts; a
            # shared `eco_tl_step` would then have moved on and two different
            # calls would write into the same row (measured: rows whose
            # `plan_start` was 159 ms earlier than their own `plan_wake`, i.e.
            # timestamps from two calls mixed into one row). Each role already
            # knows its epoch: dispatch reads it from `header[0]`, and the plan
            # waits for `eco_ready[0] == epoch + 1`, which is exactly the token
            # that same dispatch published. So passing it in keeps the row
            # per-call and race-free.
            row = Uint32(step) % Uint32(self.ECO_TL_STEPS)
            tl[row * Uint32(self.ECO_TL_SLOTS) + Uint32(slot)] = \
                Uint32(ts // Uint64(1000))

    # [PULL-TRACE] Pull-phase timing for every arm (ECO or not).
    PULL_TL_STEPS = 256
    # [ECO-TRACE] 8 pull slots + slots 8/9 for combine, so a NON-ECO arm can
    # measure combine too (`eco_trace` only exists in an ECO layout, so the
    # combine marks could not be written at all in the vanilla arm).
    #   [8] first role-3 CTA enters combine
    #   [9] last role-3 CTA bumps the epoch (combine done)
    PULL_TL_SLOTS = 32

    @cute.jit
    def _pull_trace_on(self):
        return cutlass.const_expr(self.pull_trace)

    @cute.jit
    def _pull_tl_min(self, base: Uint64, epoch: Uint32,
                     slot: cutlass.Constexpr):
        """[PHASES] Keep the EARLIEST timestamp of this call in a slot.

        Used for "when did the first compute CTA get a task": every CTA may
        report, and `red.global.min.u32` keeps the earliest. The slot must be
        primed to 0xFFFFFFFF first (see _pull_tl_prime).
        """
        if cutlass.const_expr(self.pull_trace):
            row = Uint32(epoch) % Uint32(self.PULL_TL_STEPS)
            ptr = cute.make_ptr(Uint32, base + Uint64(self.off_pull_tl)
                                + (Uint64(row) * Uint64(self.PULL_TL_SLOTS)
                                   + Uint64(slot)) * 4,
                                cute.AddressSpace.gmem, assumed_align=4)
            atom_min_u32_global(ptr, Uint32(read_globaltimer() // Uint64(1000)))

    @cute.jit
    def _pull_tl_prime(self, base: Uint64, epoch: Uint32,
                       slot: cutlass.Constexpr):
        """[PHASES] Prime a min-reduced slot to 0xFFFFFFFF for this call."""
        if cutlass.const_expr(self.pull_trace):
            row = Uint32(epoch) % Uint32(self.PULL_TL_STEPS)
            tl = self._field(base, 'pull_tl', Uint32)
            tl[row * Uint32(self.PULL_TL_SLOTS) + Uint32(slot)] = Uint32(0xFFFFFFFF)

    @cute.jit
    def _pull_tl_min_first(self, base: Uint64, epoch: Uint32,
                           slot: cutlass.Constexpr):
        """[PHASES] "first compute CTA got a task" stamp, min-reduced.

        `red.global.min` against a leftover 0 always wins (0 < any
        timestamp), which read back as a bogus ~57k us. Treat 0 and
        0xFFFFFFFF as "unset" and store directly: this is the first task of
        the call for this CTA, and any later CTA can only be later.
        """
        if cutlass.const_expr(self.pull_trace):
            row = Uint32(epoch) % Uint32(self.PULL_TL_STEPS)
            ptr = cute.make_ptr(Uint32, base + Uint64(self.off_pull_tl)
                                + (Uint64(row) * Uint64(self.PULL_TL_SLOTS)
                                   + Uint64(slot)) * 4,
                                cute.AddressSpace.gmem, assumed_align=4)
            cur = ld_acquire_gpu_u32(ptr)
            mine = Uint32(read_globaltimer() // Uint64(1000))
            if cur == Uint32(0) or cur == Uint32(0xFFFFFFFF):
                st_global_u32(ptr, mine)
            else:
                atom_min_u32_global(ptr, mine)

    @cute.jit
    def _pull_tl_write_raw(self, base: Uint64, epoch: Uint32,
                           slot: Uint32, val: Uint32):
        """[PLAN-PRED] Store a raw Uint32 into `pull_tl[epoch%256][slot]`."""
        if cutlass.const_expr(self.pull_trace):
            tl = self._field(base, 'pull_tl', Uint32)
            row = Uint32(epoch) % Uint32(self.PULL_TL_STEPS)
            tl[row * Uint32(self.PULL_TL_SLOTS) + slot] = val

    @cute.jit
    def _pull_tl_max(self, base: Uint64, epoch: Uint32,
                     slot: cutlass.Constexpr):
        """[RANK-TS] Record the LATEST timestamp of this call into a slot.

        Every CTA of the kernel may call this, so a plain store would let an
        early CTA overwrite a late one; `red.global.max.u32` keeps the maximum,
        which is exactly "the last CTA to leave".
        """
        if cutlass.const_expr(self.pull_trace):
            row = Uint32(epoch) % Uint32(self.PULL_TL_STEPS)
            ptr = cute.make_ptr(Uint32, base + Uint64(self.off_pull_tl)
                                + (Uint64(row) * Uint64(self.PULL_TL_SLOTS)
                                   + Uint64(slot)) * 4,
                                cute.AddressSpace.gmem, assumed_align=4)
            atom_max_u32_global(ptr, Uint32(read_globaltimer() // Uint64(1000)))

    def _pull_tl_write(self, base: Uint64, epoch: Uint32,
                       slot: cutlass.Constexpr, ts: Uint64):
        """One cell of `pull_tl[epoch % 256][slot]`, in microseconds."""
        if cutlass.const_expr(self.pull_trace or self.eco_trace):
            if cutlass.const_expr(self.pull_trace):
                tl = self._field(base, 'pull_tl', Uint32)
                row = Uint32(epoch) % Uint32(self.PULL_TL_STEPS)
                tl[row * Uint32(self.PULL_TL_SLOTS) + Uint32(slot)] = \
                    Uint32(ts // Uint64(1000))
                # [PULL-TL-EPOCH] Slot 0 was never written, so the analyser had
                # no way to tell WHICH layer a row belongs to. Rows are indexed
                # by `epoch % 256` and a 1000-step window wraps ~157 times, so
                # matching rows across ranks by ROW INDEX silently pairs layer
                # L of step i with layer L' of step j (measured: the naive
                # row-index alignment reported a MoE layer of 713 us and an IR
                # of 1.0017 for every run, because it was averaging unrelated
                # calls). Writing the epoch here makes the pairing exact.
                if cutlass.const_expr(slot == 3):
                    tl[row * Uint32(self.PULL_TL_SLOTS)] = Uint32(epoch)
            # [ECO-TRACE] Mirror into the shared timeline so a NON-ECO arm
            # produces the same columns as ECO (10/12/13 are the pull slots).
            # `slot` is a Constexpr int, but the tracer may still symbolically
            # reach this line for slots 8/9 (combine), so branch explicitly
            # instead of indexing a tuple with `slot - 3`.
            if cutlass.const_expr(slot == 3):
                self._eco_tl_write(base, epoch, 10, ts)
            elif cutlass.const_expr(slot == 4):
                self._eco_tl_write(base, epoch, 12, ts)
            elif cutlass.const_expr(slot == 5):
                self._eco_tl_write(base, epoch, 13, ts)

    @cute.jit
    def _eco_key_set(self, slab: cute.Pointer, s: Uint32, v: Uint64):
        """[ECO-MEAS] Store the packed 64-bit total-order key of slot `s`."""
        shared_cell(slab, Uint32(self.eco_key_off) + s * Uint32(8), Uint64)[0] = v

    @cute.jit
    def _eco_key_get(self, slab: cute.Pointer, s: Uint32):
        """[ECO-MEAS] Load the packed 64-bit key of slot `s`."""
        return shared_cell(slab, Uint32(self.eco_key_off) + s * Uint32(8), Uint64)[0]

    @cute.jit
    def _eco_add_slot(self, base: Uint64, slot: cutlass.Constexpr, delta_ns: Uint64):
        """[ECO-MEAS] Accumulate a duration (ns input) into trace `slot`, in us.

        Accumulating across rounds AND calls keeps the per-call cost at one
        atomic; the host divides by `acc_calls` (slot 21).
        """
        if cutlass.const_expr(self.eco_trace and self.eco):
            tr = self._field(base, 'eco_trace', Uint64)
            atom_add_u64(tr + Uint64(slot), delta_ns // Uint64(1000))

    @cute.jit
    def _eco_tl_row(self, base: Uint64, epoch: Uint32):
        """[ECO-TRACE] Authoritative row index for this call.

        Written by dispatch before it wakes the plan, so every role agrees on
        the row even though the plan may read `header[0]` at a different moment.
        """
        return Uint32(self._field(base, 'eco_tl_step', Uint32)[0])

    @cute.jit
    def _eco_tl_mark_epoch(self, base: Uint64, epoch: Uint32, which: cutlass.Constexpr,
                           slot: cutlass.Constexpr):
        """[ECO-TRACE] First-writer mark, accepted only within this call's epoch.

        Resident roles (compute, plan) may reach the mark for call N while call
        N-1 is still running. Requiring `header[0] == epoch` at the moment of
        the mark keeps each row's timestamps inside its own call.
        """
        if cutlass.const_expr(self.eco_trace and self.eco):
            tid, _, _ = cute.arch.thread_idx()
            # Gate on "this call's plan has already been woken", not on
            # header[0] == epoch: a resident role keeps the epoch it read at
            # kernel entry, so that test stays true while the NEXT call is
            # still preparing.
            if tid == 0:
                ready = self._field(base, 'eco_ready', Uint32)
                if ld_acquire_gpu_u32(ready) == epoch + Uint32(1):
                    ctr = self._field(base, 'eco_tl_ctr', Uint32)
                    prev = atom_add_u32(ctr + Uint32(which), Uint32(1))
                    if prev == Uint32(0):
                        self._eco_tl_write(base, epoch, slot, read_globaltimer())

    @cute.jit
    def _eco_tl_write_tag(self, base: Uint64, step: Uint32, tag: Uint32):
        """[ECO-TRACE] Store the raw epoch as this row's tag (not a timestamp)."""
        if cutlass.const_expr(self.eco_trace):
            tl = self._field(base, 'eco_tl', Uint32)
            # Same rule as `_eco_tl_write`: the row is this call's own epoch.
            row = Uint32(step) % Uint32(self.ECO_TL_STEPS)
            tl[row * Uint32(self.ECO_TL_SLOTS)] = tag

    @cute.jit
    def _eco_tl_mark(self, base: Uint64, step: Uint32, which: cutlass.Constexpr,
                     target: Uint32, slot: cutlass.Constexpr,
                     want_first: cutlass.Constexpr):
        """[ECO-TRACE] First- or last-arriver marker on counter `which`.

        `target` is the number of arrivals that completes the phase (so
        `want_first=False` fires on arrival `target-1`). One atomic per CTA and
        one plain store by the winner: no barrier, so this never perturbs the
        schedule it is measuring.
        """
        if cutlass.const_expr(self.eco_trace and self.eco):
            tid, _, _ = cute.arch.thread_idx()
            if tid == 0:
                ctr = self._field(base, 'eco_tl_ctr', Uint32)
                prev = atom_add_u32(ctr + Uint32(which), Uint32(1))
                hit = (prev == Uint32(0)) if cutlass.const_expr(want_first) \
                    else (prev + Uint32(1) == target)
                if hit:
                    self._eco_tl_write(base, step, slot, read_globaltimer())

    @cute.jit
    def _eco_trace_reset(self, base: Uint64):
        """[ECO-MEAS] Zero the trace window and prime the min-slots (block 0).

        The rendezvous right after this orders the clear before any CTA's
        min/max write.
        """
        if cutlass.const_expr(not self.eco_trace_reset):
            return
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        if block == 0:
            # 32 words, one per thread: a single thread doing 32 serialized
            # global stores delayed block 0 enough to perturb the very timing
            # this instrumentation is meant to observe.
            if tid < 32:
                self._eco_write_slot(base, tid, Uint64(0))
            cute.arch.sync_threads()
            if tid == 0:
                # [ECO-TRACE] Clear the per-call first/last-arrival counters.
                # They are monotonic across calls: leaving them would make
                # every `want_first` mark fire only in the very first call of
                # the whole run (measured: pull_norep/pull_rep durations of
                # 0.1 us because slots 10/12 were written once per run).
                ctr = self._field(base, 'eco_tl_ctr', Uint32)
                for c in cutlass.range_constexpr(16):
                    ctr[c] = Uint32(0)
                for c in cutlass.range_constexpr(6):
                    self._eco_write_slot(base, (0, 6, 9, 10, 11, 14)[c],
                                         Uint64(0xFFFFFFFFFFFFFFFF))
                self._eco_trace(base, 24, 0)

    @cute.jit
    def _eco_write_slot(self, base: Uint64, slot: cutlass.Constexpr, value: Uint64):
        """[ECO-MEAS] Unconditional raw write of one trace word (reset path)."""
        tr = self._field(base, 'eco_trace', Uint64)
        st_global_u64(tr + Uint64(slot), value)

    @cute.jit
    def _eco_trace(self, base: Uint64, slot: cutlass.Constexpr,
                   mode: cutlass.Constexpr = 0):
        """[ECO-MEAS] Timeline trace point (globaltimer ns).

        mode 0 = store  (single writer: overwrite)
        mode 1 = min    (many writers: "the earliest one")
        mode 2 = max    (many writers: "the last one")

        min/max go through red.global.*, so they are safe against a stale zero
        being smaller than a real timestamp -- that is exactly why the
        many-writer slots use min instead of a plain store.
        Cross-rank comparisons must use this device-wide timer, never clock64().
        """
        # `eco_trace` only exists in an ECO layout, so the guard must include
        # `self.eco`; otherwise the vanilla arm (eco=False) faults.
        if cutlass.const_expr(self.eco_trace and self.eco):
            tr = self._field(base, 'eco_trace', Uint64)
            now = read_globaltimer()
            if cutlass.const_expr(mode == 0):
                st_global_u64(tr + Uint64(slot), now)
            elif cutlass.const_expr(mode == 1):
                red_global_min_u64(tr + Uint64(slot), now)
            else:
                red_global_max_u64(tr + Uint64(slot), now)

    @cute.jit
    def _eco_is_active(self, base: Uint64, e: Uint32, slot: Uint32):
        """[ECO-SM90] Is `slot` one of the expert's ACTIVE copies?

        EcoMeta lists the active copies first and the passive duplicates after
        them (bit 15 set). Only active copies are planned and only they pull.
        """
        active = Uint32(0)
        for k in cutlass.range_constexpr(self.eco_max_copies):
            raw = self._eco_copy(base, e, k)
            if raw != Uint32(0x7FFF) and (raw & Uint32(0x8000)) == Uint32(0):
                if (raw & Uint32(0x7FFF)) == slot:
                    active = Uint32(1)
        return active

    @cute.jit
    def _eco_count_and_broadcast(self, base: Uint64, peers: cute.Pointer,
                                 rank: Uint32, tokens: Uint32, tid: Uint32,
                                 gen: Uint32):
        """[ECO-MOVE] Build this rank's route histogram and broadcast it.

        Runs inside the PLAN kernel (role 5, one CTA), not in dispatch. It used
        to run in dispatch, where it sat in front of the single-copy slots'
        pull for no reason: those slots need neither the histogram nor the
        plan. Moving it here means dispatch goes

            wake plan -> push -> pull(single-copy slots)

        and the ECO-only work happens while the push and the single-copy pull
        are already running.

        SM100 does the same thing in one kernel
        (`eco_unit_kernel.cu` L278-283 count -> L293 broadcast -> L304-341 read
        back), which is possible because everything there is in one CTA. Here
        the plan owns a whole CTA with `self.threads` threads, so the count is
        parallel across all of them and the clear needs only a CTA-local
        `sync_threads()` -- no grid rendezvous, which is exactly the cost this
        change removes from the critical path.
        """
        # [ECO-WARP] This body only runs on warps 1..15 (helper threads
        # 32..511). Warp 0 is staging the static tables at the same time, so
        # every barrier here must be a HELPER-ONLY named barrier -- a CTA-wide
        # `sync_threads()` would wait for warp 0 and destroy the overlap
        # SM100 gets from `helper_sync()` (`bar.sync 2, 480`).
        # `cutlass.range`'s bounds must be static ints; the helper subset is
        # expressed as a REBASED thread index so the loop shape stays the same
        # as the CTA-wide version (`helpers` below is the helper count).
        helpers = self.threads - 32          # 480 helper threads
        helper = Uint32(0)
        helper = tid - Uint32(32)            # rebased index inside the helpers
        hist = self._field(base, 'eco_hist', Uint32)
        for e in cutlass.range(helper, self.eco_logical, helpers):
            hist[e] = Uint32(0)
        sync_aligned(480, 2)
        for route in cutlass.range(helper, tokens * self.topk, helpers):
            expert_id = cell(base, Uint64(self.off_topk_idx) + Uint64(route) * 8,
                             Int64)[0]
            if expert_id >= 0 and expert_id < Int64(self.eco_logical):
                atom_add_u32(hist + Uint32(expert_id), Uint32(1))
        sync_aligned(480, 2)
        # Broadcast into every peer's `eco_counts[rank][*]` row, then wait for
        # every peer to have done the same. This is ONE cross-rank barrier
        # instead of the two dispatch used to need.
        counts_out = self._field(base, 'eco_counts', Uint32)
        peer_table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
        # [ECO-DBUF] This call's half of the panel (SM100 `gen * kR * kP`).
        gen_off = Uint64(gen) * Uint64(self.ranks) * Uint64(self.physical)
        base_off = (gen_off + Uint64(rank) * Uint64(self.physical))
        # Bind the raw addresses BEFORE the dynamic loop. A `self._field(...)`
        # / `cute.make_ptr(...)` expression built from a loop variable is
        # evaluated once by the DSL front end and the loop then reads a stale
        # value (the same trap the rest of this file warns about); the observed
        # symptom was `conserved=False` from the very first call.
        local_row = counts_out + base_off
        local_row_off = Uint64(self.off_eco_counts) + base_off * 4
        for shard in cutlass.range(helper, Uint32(self.physical), helpers):
            value = hist[self._eco_phy(base, shard)]
            local_row[Uint64(shard)] = value
            # Use the same `cell(...)` helper `_eco_publish_count` uses: it is a
            # frozen function, so the DSL emits one store per peer. Building a
            # `make_ptr` from the loop variable instead made the front end
            # hoist a single address and only some peers got the row
            # (measured: rows 3..7 stayed zero while 0..2 were right).
            for r in cutlass.range_constexpr(self.ranks):
                if r != rank:
                    cell(Uint64(peer_table[r]), local_row_off + Uint64(shard) * 4,
                         Uint32)[0] = value
        fence_sys()
        # [ECO-WARP] HELPER-only: warp 0 is staging the static tables in the
        # other branch and never reaches this line. A CTA-wide
        # `sync_threads()` here waits for warp 0 forever -- that was the hang.
        sync_aligned(480, 2)

    @cute.jit
    def _eco_has_replica(self, base: Uint64, expert: Uint32):
        second = self._eco_copy(base, expert, 1)
        return second < Uint32(0x7FFF)

    @cute.jit
    def _send_replica_indices(self, base: Uint64, peers: cute.Pointer, rank: Uint32,
                              tokens: Uint32, epoch: Uint32):
        tid, _, _ = cute.arch.thread_idx()
        table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
        # Dispatch has saved the exact source ordinals (including warmup).
        if tid == 0:
            wait_epoch(self._field(base, 'header', Uint32) + 1, epoch, True)
            self._fine(base, epoch, 18, rank, Uint32(0), Uint32(0), Uint32(0))
        cute.arch.sync_threads()
        gen = (epoch & Uint32(1)) * Uint32(self.ranks * self.physical)
        for route in cutlass.range(tid, tokens * self.topk, self.threads):
            raw = cell(base, Uint64(self.off_topk_idx) + Uint64(route) * 8, Int64)[0]
            if raw >= 0 and raw < Int64(self.eco_logical):
                expert = Uint32(raw)
                if self._eco_has_replica(base, expert):
                    first = self._eco_slot_of(base, expert, 0)
                    if cutlass.const_expr(self.fixed_route_order):
                        ordinal = cell(base, Uint64(self.off_used_route_ordinal) + Uint64(route) * 4, Uint32)[0]
                    else:
                        ordinal = cell(base, Uint64(self.off_replica_ordinal) + Uint64(route) * 4, Uint32)[0]
                    pos = Uint32(ordinal)
                    for src in cutlass.range_constexpr(self.ranks):
                        if src < rank:
                            pos += self._field(base, 'eco_counts', Uint32)[gen + src * self.physical + first]
                    for k in cutlass.range_constexpr(self.eco_max_copies):
                        slot = self._eco_copy(base, expert, k)
                        if slot < Uint32(0x7FFF):
                            lo = self._field(base, 'eco_quota_start', Uint32)[slot]
                            count = self._field(base, 'eco_quota', Uint32)[slot]
                            if pos >= lo and pos < lo + count:
                                addr = (Uint64(self.off_source_index)
                                        + ((Uint64(slot % Uint32(self.local)) * self.ranks + rank)
                                           * self.capacity + ordinal) * 4)
                                dst_index = cell(Uint64(table[slot // self.local]), addr, Uint32)
                                dst_index[0] = Uint32(route)
        fence_sys()
        cute.arch.sync_threads()
        if tid == 0:
            st_release_u32(self._field(base, 'eco_ready', Uint32) + 2, epoch + Uint32(1), True)
        if tid < self.ranks:
            wait_epoch(self._field(Uint64(table[tid]), 'eco_ready', Uint32) + 2, epoch + Uint32(1), True)
        cute.arch.sync_threads()
        if tid == 0:
            self._fine(base, epoch, 19, rank, Uint32(0), Uint32(0), Uint32(0))

    @cute.jit
    def _eco_publish_count(self, base: Uint64, peers: cute.Pointer, rank: Uint32,
                           shard: Uint32):
        """[ECO-SM90] Broadcast slot `shard`'s canonical count to EVERY rank.

        SM100 equivalent: eco_unit_kernel.cu L293. Writing into every peer's
        buffer is what lets the plan read only LOCAL memory afterwards -- no
        remote loads inside the plan's critical path.
        """
        shard_expert = self._eco_phy(base, shard)
        value = self._field(base, 'eco_hist', Uint32)[shard_expert]
        offset = (Uint64(self.off_eco_counts)
                  + (Uint64(rank) * Uint64(self.physical) + Uint64(shard)) * 4)
        cell(base, offset, Uint32)[0] = value              # local
        peer_table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
        for r in cutlass.range_constexpr(self.ranks):
            cell(Uint64(peer_table[r]), offset, Uint32)[0] = value

    @cute.jit
    def _eco_publish_slot(self, base: Uint64, slab: cute.Pointer, s: Uint32,
                          epoch: Uint32):
        """Publish one slot's quota, its quota_start and its warm-start quota.

        quota_start is the sum of the quotas of the active copies that precede
        `s` in the expert's canonical (ascending slot) order.
        """
        q = self._eco_s(slab, self.eco_quota_off, s)
        e = self._eco_s(slab, self.eco_phy_off, s)
        nc = self._plan_ncopies(base, slab, e)
        start = Uint32(0)
        for k in cutlass.range_constexpr(self.eco_max_copies):
            if Uint32(k) < nc:
                c = self._plan_slot(base, slab, e, k)
                if c < s:
                    start = start + self._eco_s(slab, self.eco_quota_off, c)
        self._field(base, 'eco_quota', Uint32)[s] = q
        self._field(base, 'eco_quota_start', Uint32)[s] = start
        warm_q = q
        if cutlass.const_expr(self.fine_auction):
            # _eco_do_warm inverts whole units plus one canonical tail per
            # logical expert. The dispatch quotas above may have multiple tails.
            warm_q = self._eco_s(slab, self.eco_y_off, s) * Uint32(self.max_m)
            if self._eco_s(slab, self.eco_part_off, e) == s:
                warm_q = warm_q + self._eco_s(slab, self.eco_rem_off, e)
        self._eco_state_ptr(base, epoch)[s] = warm_q

    @cute.jit
    def _eco_publish_count_state(self, base: Uint64, slab: cute.Pointer,
                                e: Uint32, epoch: Uint32):
        """Record this call's per-expert token count for the next warm start."""
        self._eco_state_ptr(base, epoch)[Uint32(self.physical) + e] = \
            self._eco_s(slab, self.eco_n_off, e)

    @cute.jit
    def _ir_step_write(self, base: Uint64, epoch: Uint32, expert: Uint32,
                       count: Uint32):
        """[IR-STEP] Record this rank's token count for (layer, step).

        Called from the dispatch role right where it updates `stats`, so the
        value is exactly what the old window-summed table received -- only now
        tagged by the step it belongs to, which is what makes a per-(step,
        layer) IR possible at all.

        `epoch` advances by ONE PER LAYER (verified on real traces: contiguous
        across all 8 ranks and `epoch % 40` cycles 0..39), therefore

            layer = epoch % layers
            k     = (epoch - epoch0) // layers          # step inside the window

        where `epoch0` is published by `irstep_begin()` when the measured
        window opens. Rows outside [0, IR_STEPS) are ignored, so warmup,
        prefill and the post-window teardown write nothing.

        The cell is OVERWRITTEN, not accumulated: each (layer, step) pair is
        written exactly once per forward.
        """
        if cutlass.const_expr(self.ir_step):
            mark = cell(base, Uint64(self.off_ir_step_mark), Uint32)
            e0 = mark[0]
            n_layers = Uint32(self.n_layers)
            if e0 != Uint32(0):
                if epoch >= e0:
                    k = (epoch - e0) // n_layers
                    if k < Uint32(self.IR_STEPS):
                        # [T17-OFFBYONE] same `epoch = layer + 1` shift as
                        # `_eco_meta_word`; without it every row of the IR table
                        # was labelled with the NEXT layer's name (the aggregate
                        # is unchanged -- it is a permutation -- but per-layer
                        # reporting pointed at the wrong layer).
                        layer = (epoch + Uint32(self.n_layers - 1)) % n_layers
                        idx = layer * Uint32(self.IR_STEPS) + k
                        # [IR-STEP] ACCUMULATE, never store. The dispatch role
                        # is a 24-CTA grid and each CTA owns a SLICE of this
                        # rank's slots, so all 24 of them reach this line with
                        # their own `owned` for the SAME (layer, step) cell.
                        # Storing kept only the last CTA's slice (measured:
                        # 102 instead of 24 tokens per rank per layer), which
                        # turned the IR into noise about one slot rather than
                        # about this rank. `atom_add` makes the cell the rank's
                        # TOTAL for that layer and step -- the quantity the IR
                        # definition needs.
                        atom_add_u32(
                            self._field(base, 'ir_step', Uint32) + idx,
                            count)
                        # count is the actual number of rows this physical
                        # slot pulled, which is also the routed GEMM input.
                        unit = Uint32(self.max_m)
                        atom_add_u32(
                            self._field(base, 'ir_step_mb', Uint32) + idx,
                            (count + unit - Uint32(1)) // unit)
                        if expert == Uint32(0):
                            epoch_out = cell(base, Uint64(self.off_ir_step_epoch) + Uint64(idx) * 4, Uint32)
                            epoch_out[0] = epoch
                        if count > Uint32(0):
                            atom_add_u32(
                                self._field(base, 'ir_step_ae', Uint32) + idx,
                                Uint32(1))

    @cute.jit
    def _field(self, base: Uint64, name: cutlass.Constexpr, dtype: cutlass.Constexpr):
        return cute.make_ptr(dtype, base + Uint64(getattr(self, 'off_' + name)),
                             cute.AddressSpace.gmem, assumed_align=16)

    @cute.jit
    def _dispatch_grid(self, base: Uint64, head: cute.Pointer, epoch: Uint32,
                         counter: cutlass.Constexpr, signal: cutlass.Constexpr,
                         publish_source: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(publish_source):
            fence_sys()
        else:
            fence_gpu()
        cute.arch.sync_threads()
        if tid == 0:
            arrived = atom_acq_rel_add_u32(head + counter, Uint32(1))
            if arrived == self.grid - 1:
                if cutlass.const_expr(publish_source):
                    if cutlass.const_expr(self.single_push and self.pull_trace):
                        stamp = read_globaltimer()
                        self._pull_tl_write(base, epoch, 3, stamp)
                        self._pull_tl_write(base, epoch, 21, stamp)
                    st_release_u32(head + 1, epoch, True)
                st_release_u32(head + signal, epoch, False)
            wait_epoch(head + signal, epoch, False)
        cute.arch.sync_threads()

    @cute.jit
    def _publish_l1_batch(self, base: Uint64, head: cute.Pointer, epoch: Uint32,
                          expert: Uint32, mblk: Uint32, valid: Uint32, rank: Uint32):
        batch = atom_add_u32(head + 7, Uint32(1))
        if cutlass.const_expr(self.single_push):
            valid_out = cell(base, Uint64(self.off_batch_valid) + Uint64(batch) * 4, Uint32)
            valid_out[0] = valid
        # [DSL-INDEX] `self._field(...)[i] = v` with a runtime index is rejected
        # by the CuTe DSL inside a staged loop (TYPE_DYNAMIC_EXPR_UNSUPPORTED).
        # Use the raw cell store that this file already uses for these fields.
        cell(base, Uint64(self.off_active_expert) + Uint64(batch) * 4,
             Uint32)[0] = expert
        cell(base, Uint64(self.off_active_mb) + Uint64(batch) * 4,
             Uint32)[0] = mblk
        cell(base, Uint64(self.off_stream_l1_done) + Uint64(batch) * 4,
             Uint32)[0] = Uint32(0)
        l1_next = self._field(base, 'stream_l1_next', Uint32)
        l2_next = self._field(base, 'stream_l2_next', Uint32)
        l1_next[batch] = Uint32(0)
        l2_next[batch] = Uint32(0)
        if cutlass.const_expr(self.fine_trace):
            self._fine(base, epoch, 14, rank * Uint32(self.local) + expert,
                       expert, mblk, valid, batch)
        st_release_u32(self._field(base, 'active_ready', Uint32) + batch, epoch, False)
        if cutlass.const_expr(self.release_trace):
            self._pull_tl_min(base, epoch, 8)
            if valid == self.max_m:
                self._pull_tl_min(base, epoch, 9)

    @cute.jit
    def _copy_activation(self, base: Uint64, remote: Uint64, token: Uint32, expert: Uint32,
                         local_row: Uint32, stage: cute.Pointer, warp_row: Uint32,
                         pull_bar: cute.Pointer, pull_phase_smem: cute.Pointer, sample_pull=None):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        src = remote + Uint64(self.off_x) + Uint64(token) * self.hidden
        dst = base + Uint64(self.off_l1_acts) + \
            (Uint64(expert) * self.rows + Uint64(local_row)) * self.hidden
        if cutlass.const_expr(sample_pull is not None and self.first_pull_sample):
            self._copy_hidden(src, dst, stage, warp_row, pull_bar, pull_phase_smem,
                              self._field(base, 'sample_roles', Uint64), sample_pull)
        else:
            self._copy_hidden(src, dst, stage, warp_row, pull_bar, pull_phase_smem)
        # [ECO-BLKRDY] Publish this M block as soon as its last row has
        # landed. SM100 does exactly this with
        # `l1_full_count[ring_block]` (sm100_fp8_fp4_gc_moe.py L1330):
        #   full_increment = block_m - (pull_token % block_m)
        #                                   if is_last_token else 1
        # Here the rows of one slot arrive one warp-row at a time, so
        # the increment is 1 per row and the producer compares the
        # running total against `block_m * (blocks_done + 1)`.
        if cutlass.const_expr(self.block_ready):
            if lane == Uint32(0):
                atom_release_gpu_add_u32(
                    self._field(base, 'l1_block_ready', Uint32) + expert,
                    Uint32(1))
        # scales: 160 B per token, small enough to keep the direct path
        remote_sf = remote + Uint64(self.off_x_sf) + \
            Uint64(token) * Uint64(self.hidden // 128 * 4)
        for sf_k in cutlass.range(lane, self.hidden // 128, 32):
            sf_value = cell(Uint64(remote_sf), Uint64(sf_k) * 4, Float32)[0]
            sf_out = cell(base, Uint64(self.off_l1_acts_sf) +
                          ((Uint64(expert) * (self.hidden // 128) + Uint32(sf_k))
                           * self.rows + Uint64(local_row)) * 4, Float32)
            sf_out[0] = sf_value * Float32(64)

    @cute.jit
    def _copy_hidden(self, src: Uint64, dst: Uint64, stage: cute.Pointer, warp_row: Uint32,
                     pull_bar: cute.Pointer, pull_phase_smem: cute.Pointer, sample_out=None, sample=False):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem_row = stage + warp_row
        my_bar = pull_bar + Uint64(warp)
        if cutlass.const_expr(self.pull_tma):
          if elect_one_sync():
            if cutlass.const_expr(sample_out is not None):
                issue = Uint64(0)
                if sample:
                    issue = read_globaltimer()
            bulk_g2s_1d(smem_row,
                        cute.make_ptr(Uint8, src, cute.AddressSpace.gmem,
                                      assumed_align=16),
                        Uint32(self.hidden), my_bar)
            cute.arch.mbarrier_arrive_and_expect_tx(
                my_bar, Uint32(self.hidden))
            ph = pull_phase_smem[warp]
            cute.arch.mbarrier_wait(my_bar, ph)
            pull_phase_smem[warp] = ph ^ Uint32(1)
            bulk_s2g_1d(cute.make_ptr(Uint8, dst, cute.AddressSpace.gmem,
                                      assumed_align=16),
                        smem_row, Uint32(self.hidden))
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0)
            if cutlass.const_expr(sample_out is not None):
                if sample:
                    red_global_min_u64(sample_out, issue)
        else:
            # upstream path: 320 synchronous 16-byte ld/st per row
            for k in cutlass.range(lane, self.hidden // 16, 32):
                copy_global_16(dst + Uint64(k) * 16, src + Uint64(k) * 16)
        cute.arch.sync_warp()

    @cute.jit
    def _pull_replica_rows(self, base: Uint64, peer_table: cute.Tensor, prefix: cute.Pointer,
                           stage: cute.Pointer, pull_bar: cute.Pointer, pull_phase_smem: cute.Pointer,
                           warp_row_bytes: cutlass.Constexpr, meta_base: Uint64, weight_base: Uint64,
                           expert: Uint32, logical: Uint32, lo: Uint32, row_lo: Uint32,
                           row_hi: Uint32, epoch: Uint32):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        warp_row = Uint32(warp) * Uint32(warp_row_bytes)
        # Each warp resolves a small contiguous group independently. Other
        # warps can issue activation copies without a CTA-wide metadata barrier.
        for start in cutlass.range(row_lo + warp * 4, row_hi, (self.threads // 32) * 4):
            row = Uint32(start) + lane
            route = Uint32(0)
            source = Uint32(0)
            if lane < 4 and row < row_hi:
                for candidate in cutlass.range_constexpr(1, self.ranks):
                    if row >= prefix[candidate]:
                        source = Uint32(candidate)
                ordinal = row - prefix[source]
                remote = Uint64(peer_table[source])
                route = Uint32(cell(remote, Uint64(self.off_source_routes) +
                             (Uint64(logical) * self.capacity + ordinal) * 4, Uint32)[0])
                local_row = row - lo
                meta = cute.make_tensor(cute.make_ptr(Uint32, base + meta_base + Uint64(local_row) * 12,
                                                      cute.AddressSpace.gmem), cute.make_layout((3,)))
                meta[0] = source
                meta[1] = route // self.topk
                meta[2] = route % self.topk
                weight = cell(base, weight_base + Uint64(local_row) * 4, Float32)
                weight[0] = cell(remote, Uint64(self.off_topk_weights) + Uint64(route) * 4, Float32)[0]
            for offset in cutlass.range(0, cute.math.min(Uint32(4), row_hi - Uint32(start))):
                src_rank = cute.arch.shuffle_sync(source, offset)
                token = cute.arch.shuffle_sync(route, offset) // self.topk
                if cutlass.const_expr(self.fine_trace):
                    if lane == 0 and row_lo == lo and start == row_lo + warp * 4 and offset == 0:
                        self._fine(base, epoch, 20, expert, warp, Uint32(0), Uint32(0))
                self._copy_activation(base, Uint64(peer_table[src_rank]), token, expert,
                                      Uint32(start) + Uint32(offset) - lo, stage, warp_row,
                                      pull_bar, pull_phase_smem)
        fence_gpu()
        cute.arch.sync_threads()

    @cute.jit
    def _pull_slot_rows(self, base: Uint64, peer_table: cute.Tensor, prefix: cute.Pointer,
                        stage: cute.Pointer, pull_bar: cute.Pointer, pull_phase_smem: cute.Pointer,
                        warp_row_bytes: cutlass.Constexpr, meta_base: Uint64, weight_base: Uint64,
                        expert: Uint32, lo: Uint32, row_lo: Uint32, row_hi: Uint32, replica: Uint32, epoch: Uint32, sample_pull=False):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        for row in cutlass.range(row_lo + tid, row_hi, self.threads):
            source = Uint32(0)
            for candidate in cutlass.range_constexpr(1, self.ranks):
                if row >= prefix[candidate]:
                    source = Uint32(candidate)
            source_slot = Uint32(row) - prefix[source]
            route = cell(base, Uint64(self.off_source_index) + ((Uint64(expert) * self.ranks + source) * self.capacity + source_slot) * 4, Uint32)[0]
            source_token, route_slot = route // self.topk, route % self.topk
            local_row = Uint32(row) - lo
            rank_out = cell(base, meta_base + Uint64(local_row * 3) * 4, Uint32)
            rank_out[0] = source
            token_out = cell(base, meta_base + Uint64(local_row * 3 + 1) * 4, Uint32)
            token_out[0] = source_token
            slot_out = cell(base, meta_base + Uint64(local_row * 3 + 2) * 4, Uint32)
            slot_out[0] = route_slot
            weight_out = cell(base, weight_base + Uint64(local_row) * 4, Float32)
            weight_out[0] = cell(Uint64(peer_table[source]), Uint64(self.off_topk_weights) + Uint64(route) * 4, Float32)[0]
        cute.arch.sync_threads()
        # A warp retains one source/token pair while copying an entire
        # route, avoiding metadata reloads for every sixteen data bytes.
        # [ECO-PULL] TMA copy, structurally identical to SM100
        # (impls/sm100_fp8_fp4_gc_moe.py L1184-1200):
        #
        #     if (elect_one_sync()) {
        #         bulk_g2s_1d(smem, src, N, bar);        // issue the TMA
        #         mbarrier_arrive_and_expect_tx(bar, N); // THEN expect
        #         mbarrier_wait(bar, phase);             // drain
        #         phase ^= 1;
        #         bulk_s2g_1d(dst, smem, N);             // write back
        #         cp_async_bulk_commit_group();
        #         cp_async_bulk_wait_group(0);
        #     }
        #
        # The old loop moved a token with 320 synchronous
        # `ld.global.v4`/`st.global.v4` pairs of 16 bytes (one per lane per
        # row) and measured 4.4 GB/s -- about 90x below NVLink.
        #
        # Order matters: the arrive/expect goes AFTER the bulk issue, and
        # `elect_one_sync()` pins the work to one lane so `pull_phase`
        # (hoisted above the slot loop, as in SM100 L1072) advances once
        # per row.
        warp_row = Uint32(warp) * Uint32(warp_row_bytes)
        for pull_row in cutlass.range(row_lo + warp, row_hi, self.threads // 32):
            local_row = Uint32(pull_row) - lo
            source_rank = cell(base, meta_base + Uint64(local_row * 3) * 4, Uint32)[0]
            token = cell(base, meta_base + Uint64(local_row * 3 + 1) * 4, Uint32)[0]
            remote = Uint64(peer_table[source_rank])
            if cutlass.const_expr(self.fine_trace and self.eco):
                if lane == 0 and replica and row_lo == lo and pull_row == row_lo + warp:
                    self._fine(base, epoch, 20, expert, warp, Uint32(0), Uint32(0))
            self._copy_activation(base, remote, token, expert, local_row, stage,
                                  warp_row, pull_bar, pull_phase_smem,
                                  sample_pull and local_row == Uint32(warp))
        fence_gpu()
        cute.arch.sync_threads()

    @cute.jit
    def _push_state(self, base: Uint64, epoch: Uint32, expert: Uint32):
        slot = (epoch & Uint32(1)) * self.local + expert
        return self._field(base, 'push_state', Uint32) + slot * self.push_words

    @cute.jit
    def _announce_singletons(self, base: Uint64, peers: cute.Tensor, rank: Uint32,
                             epoch: Uint32, senders: cutlass.Constexpr, finish: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        for logical in cutlass.range(block + tid * senders, self.eco_logical, self.threads * senders):
            e = Uint32(logical)
            if not self._eco_has_replica(base, e):
                physical = self._eco_slot_of(base, e, 0)
                dst = Uint64(peers[physical // self.local])
                state = self._push_state(dst, epoch, physical % Uint32(self.local))
                n = self._field(base, 'send_count', Uint32)[e]
                if cutlass.const_expr(finish):
                    if n != Uint32(0):
                        st_release_u32(state + rank, (n + Uint32(1)) | Uint32(0x80000000), True)
                else:
                    # Zero contributors close immediately. Zero in memory means unseen.
                    word = n + Uint32(1)
                    if n == Uint32(0):
                        word |= Uint32(0x80000000)
                    st_release_u32(state + rank, word, True)
                    if cutlass.const_expr(not self.source_inbox):
                        if n != Uint32(0):
                            first = atom_acq_rel_sys_add_u32(state + self.ranks, n)
                            saved = cell(base, Uint64(self.off_push_base) + Uint64(e) * 4, Uint32)
                            saved[0] = first

    @cute.jit
    def _publish_push_blocks(self, base: Uint64, rank: Uint32, epoch: Uint32):
        tid, _, _ = cute.arch.thread_idx()
        head = self._field(base, 'header', Uint32)
        # Independent lane per local slot for the BS256 geometry (56 slots).
        for slot in cutlass.range(tid, self.local, self.threads):
            expert = Uint32(slot)
            physical = rank * self.local + expert
            logical = self._eco_phy(base, physical)
            if self._eco_is_active(base, logical, physical):
                state = self._push_state(base, epoch, expert)
                if cutlass.const_expr(self.fine_trace):
                    tag = self._field(base, 'fine_epx', Uint32) + expert
                    tag[0] = epoch
                released = Uint32(0)
                closed = False
                while not closed:
                    known, finished, expected = Uint32(0), Uint32(0), Uint32(0)
                    for src in cutlass.range_constexpr(self.ranks):
                        word = ld_acquire_sys_u32(state + src)
                        if word != Uint32(0):
                            known += Uint32(1)
                            expected += (word & Uint32(0x7fffffff)) - Uint32(1)
                            finished += word >> Uint32(31)
                    reserved = ld_acquire_sys_u32(state + self.ranks)
                    for start in cutlass.range(Uint32(0), reserved, self.max_m):
                        mblk = Uint32(start) // self.max_m
                        counter = state + self.ranks + 2 + mblk
                        arrived = ld_acquire_sys_u32(counter)
                        valid = Uint32(self.max_m)
                        if known == self.ranks:
                            valid = cute.math.min(valid, expected - Uint32(start))
                        if arrived == valid:
                            self._fine(base, epoch, 24, expert, mblk, valid, known, finished)
                            self._publish_l1_batch(base, head, epoch, expert, mblk, valid, rank)
                            # All writers of this block retired before this mark.
                            st_release_u32(counter, Uint32(0xffffffff), True)
                            released += valid
                    closed = finished == self.ranks and released == expected
                st_release_u32(state + self.ranks + 1, released + Uint32(1), False)

    @cute.jit
    def _push_row(self, base: Uint64, dst: Uint64, rank: Uint32, expert: Uint32, row: Uint32,
                  route: Uint32, epoch: Uint32, stage: cute.Pointer, pull_bar: cute.Pointer,
                  phases: cute.Pointer, warp_row_bytes: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        warp, lane = tid // 32, tid % 32
        token = route // Uint32(self.topk)
        self._copy_activation(dst, base, token, expert, row, stage,
                              Uint32(warp * warp_row_bytes), pull_bar, phases)
        if lane == 0:
            index = Uint64(expert) * self.rows + Uint64(row)
            meta = cute.make_ptr(Uint32, dst + Uint64(self.off_route_meta) + index * 12,
                                 cute.AddressSpace.gmem, assumed_align=4)
            meta[0] = rank
            meta[1] = token
            meta[2] = Uint32(route) % Uint32(self.topk)
            weight = cell(dst, Uint64(self.off_route_weight) + index * 4, Float32)
            weight[0] = self._field(base, 'topk_weights', Float32)[route]
        fence_sys()
        cute.arch.sync_warp()
        if lane == 0:
            state = self._push_state(dst, epoch, expert)
            atom_acq_rel_sys_add_u32(state + self.ranks + 2 + row // self.max_m, Uint32(1))

    @cute.jit
    def _inbox_send(self, base: Uint64, dst: Uint64, rank: Uint32, expert: Uint32,
                    ordinal: Uint32, route: Uint32, stage: cute.Pointer, pull_bar: cute.Pointer,
                    phases: cute.Pointer, warp_row_bytes: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        warp, lane = tid // 32, tid % 32
        token = route // self.topk
        index = Uint64(rank) * self.capacity * self.topk + Uint64(route)
        self._copy_hidden(base + self.off_x + Uint64(token) * self.hidden,
                          dst + self.off_inbox_x + index * self.hidden,
                          stage, Uint32(warp * warp_row_bytes), pull_bar, phases)
        scales = self.hidden // 128
        for k in cutlass.range(lane, scales, 32):
            out = cell(dst, self.off_inbox_sf + (index * scales + Uint64(k)) * 4, Float32)
            out[0] = cell(base, self.off_x_sf + (Uint64(token) * scales + Uint64(k)) * 4, Float32)[0]
        if lane == 0:
            weight = cell(dst, self.off_inbox_weight + index * 4, Float32)
            weight[0] = self._field(base, 'topk_weights', Float32)[route]
        fence_sys()
        cute.arch.sync_warp()
        if lane == 0:
            entry = (expert * self.ranks + rank) * self.capacity + ordinal
            st_release_u32(self._field(dst, 'inbox_route', Uint32) + entry, route + Uint32(1), True)

    @cute.jit
    def _inbox_publish(self, base: Uint64, epoch: Uint32, rank: Uint32,
                       expert: Uint32, block: Uint32, valid: Uint32):
        if cutlass.const_expr(self.fine_trace):
            tag = self._field(base, 'fine_epx', Uint32) + expert
            st_release_u32(tag, epoch, False)
        self._publish_l1_batch(base, self._field(base, 'header', Uint32),
                               epoch, expert, block, valid, rank)

    @cute.jit
    def _inbox_receive(self, base: Uint64, rank: Uint32, epoch: Uint32, stage: cute.Pointer,
                       pull_bar: cute.Pointer, phases: cute.Pointer, warp_row_bytes: cutlass.Constexpr):
        # Adjacent warps serve different sources of the same expert. Each
        # (slot, source) cursor has exactly one owner. A delayed source is
        # revisited on the next pass rather than stalling the other queues.
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        warps = self.threads // 32
        first = (block - self.grid // 2) * warps + warp
        workers = (self.grid - self.grid // 2) * warps
        pairs = self.local * self.ranks
        groups = (pairs + workers - 1) // workers
        cursors = cute.make_rmem_tensor((groups,), Uint32)
        closed = Uint32(0xffffffff)
        for g in cutlass.range_constexpr(groups):
            cursors[g] = closed
            pair = Uint32(first + g * workers)
            if pair < pairs:
                physical = rank * self.local + Uint32(pair) // self.ranks
                if self._eco_is_active(base, self._eco_phy(base, physical), physical):
                    cursors[g] = Uint32(0)
        pending = Boolean(True)
        while pending:
            pending = Boolean(False)
            for g in cutlass.range_constexpr(groups):
                cursor = Uint32(cursors[g])
                if cursor != closed:
                    pending = Boolean(True)
                    pair = Uint32(first + g * workers)
                    expert, src = pair // self.ranks, pair % self.ranks
                    state = self._push_state(base, epoch, expert)
                    directory = self._field(base, 'inbox_route', Uint32) + pair * self.capacity
                    item = Uint32(0)
                    if lane < 8 and cursor + lane < self.capacity:
                        item = ld_acquire_sys_u32(directory + cursor + lane)
                    # Lanes 8..31 are always clear. The first zero bit gives
                    # the consecutive ready prefix, even on a partial arrival.
                    mask = Uint32(cute.arch.vote_ballot_sync(item != Uint32(0)))
                    count = warp_first_set_bit(~mask)
                    row = Uint32(0)
                    if count != Uint32(0):
                        if lane == 0:
                            row = atom_acq_rel_add_u32(state + self.ranks, count)
                        row = cute.arch.shuffle_sync(row, 0)
                        cute.arch.sync_warp()
                        for j in cutlass.range(count):
                            route = cute.arch.shuffle_sync(item, Uint32(j)) - Uint32(1)
                            index = Uint64(src) * self.capacity * self.topk + Uint64(route)
                            target = Uint64(expert) * self.rows + Uint64(row + j)
                            self._copy_hidden(base + self.off_inbox_x + index * self.hidden,
                                              base + self.off_l1_acts + target * self.hidden,
                                              stage, Uint32(warp * warp_row_bytes), pull_bar, phases)
                            scales = self.hidden // 128
                            for k in cutlass.range(lane, scales, 32):
                                value = cell(base, self.off_inbox_sf + (index * scales + Uint64(k)) * 4, Float32)[0]
                                out = cell(base, self.off_l1_acts_sf + ((Uint64(expert) * scales + Uint64(k))
                                           * self.rows + Uint64(row + j)) * 4, Float32)
                                out[0] = value * Float32(64)
                            if lane == 0:
                                meta = cute.make_ptr(Uint32, base + self.off_route_meta + target * 12,
                                                     cute.AddressSpace.gmem, assumed_align=4)
                                meta[0], meta[1], meta[2] = src, route // self.topk, route % self.topk
                                weight = cell(base, self.off_route_weight + target * 4, Float32)
                                weight[0] = cell(base, self.off_inbox_weight + index * 4, Float32)[0]
                        if lane < count:
                            st_release_u32(directory + cursor + lane, Uint32(0), True)
                        fence_gpu()
                        cute.arch.sync_warp()
                        if lane == 0:
                            # A reservation can straddle a physical block.
                            # Only completed writes contribute to readiness.
                            end = row + count
                            for mblk in cutlass.range(row // self.max_m, (end - 1) // self.max_m + 1):
                                lo = Uint32(mblk) * self.max_m
                                n = cute.math.min(end, lo + self.max_m) - cute.math.max(row, lo)
                                old = atom_acq_rel_add_u32(state + self.ranks + 2 + mblk, n)
                                if old + n == self.max_m:
                                    self._inbox_publish(base, epoch, rank, expert, Uint32(mblk), Uint32(self.max_m))
                        cursor += count
                    declared = Uint32(0)
                    if lane == 0:
                        declared = ld_acquire_sys_u32(state + src) & Uint32(0x7fffffff)
                    if cute.arch.shuffle_sync(declared, 0) == cursor + Uint32(1):
                        if lane == 0:
                            prev = atom_acq_rel_add_u32(state + self.push_words - 1, Uint32(1))
                            if prev + Uint32(1) == self.ranks:
                                total = ld_acquire_gpu_u32(state + self.ranks)
                                tail = total % self.max_m
                                if tail != Uint32(0):
                                    self._inbox_publish(base, epoch, rank, expert, total // self.max_m, tail)
                                st_release_u32(state + self.ranks + 1, total + Uint32(1), False)
                        cursor = closed
                    cursors[g] = cursor

    @cute.jit
    def _push_replica_work(self, base: Uint64, peers: cute.Tensor, rank: Uint32, epoch: Uint32,
                           scratch: cute.Pointer, stage: cute.Pointer, pull_bar: cute.Pointer,
                           phases: cute.Pointer, warp_row_bytes: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        ticket = self._field(base, 'push_ticket', Uint32)
        wait_epoch(self._field(base, 'eco_ready', Uint32) + 1, epoch + Uint32(1), False)
        gen = (epoch & Uint32(1)) * Uint32(self.ranks * self.physical)
        running = Boolean(True)
        while running:
            if tid == 0:
                scratch[0] = atom_add_u32(ticket, Uint32(1))
            cute.arch.sync_threads()
            physical = Uint32(scratch[0])
            cute.arch.sync_threads()
            if physical >= self.physical:
                running = Boolean(False)
            else:
                e = self._eco_phy(base, physical)
                if self._eco_has_replica(base, e) and self._eco_is_active(base, e, physical):
                    first = self._eco_slot_of(base, e, 0)
                    prefix = Uint32(0)
                    for src in cutlass.range_constexpr(self.ranks):
                        if src < rank:
                            prefix += self._field(base, 'eco_counts', Uint32)[gen + src * self.physical + first]
                    stop = prefix + self._field(base, 'send_count', Uint32)[e]
                    lo = Uint32(self._field(base, 'eco_quota_start', Uint32)[physical])
                    hi = lo + self._field(base, 'eco_quota', Uint32)[physical]
                    begin = cute.math.max(lo, prefix)
                    end = cute.math.min(hi, stop)
                    count = Uint32(cute.math.max(end, begin) - begin)
                    expert = physical % Uint32(self.local)
                    dst = Uint64(peers[physical // self.local])
                    state = self._push_state(dst, epoch, expert)
                    if tid == 0:
                        word = count + Uint32(1)
                        if count == 0:
                            word |= Uint32(0x80000000)
                        st_release_u32(state + rank, word, True)
                        if count != 0:
                            if cutlass.const_expr(not self.source_inbox):
                                scratch[1] = atom_acq_rel_sys_add_u32(state + self.ranks, count)
                            self._fine(base, epoch, 25, physical, Uint32(block), count, Uint32(0))
                    cute.arch.sync_threads()
                    for offset in cutlass.range(tid // 32, count, self.threads // 32):
                        ordinal = begin - prefix + Uint32(offset)
                        route = self._field(base, 'source_routes', Uint32)[e * self.capacity + ordinal]
                        if cutlass.const_expr(self.source_inbox):
                            self._inbox_send(base, dst, rank, expert, Uint32(offset), Uint32(route),
                                             stage, pull_bar, phases, warp_row_bytes)
                        else:
                            self._push_row(base, dst, rank, expert, Uint32(scratch[1]) + Uint32(offset),
                                           Uint32(route), epoch, stage, pull_bar, phases, warp_row_bytes)
                    cute.arch.sync_threads()
                    if tid == 0 and count != 0:
                        if cutlass.const_expr(not self.source_inbox):
                            st_release_u32(state + rank, (count + Uint32(1)) | Uint32(0x80000000), True)
                        self._fine(base, epoch, 26, physical, Uint32(block), count, Uint32(0))
                    cute.arch.sync_threads()

    @cute.jit
    def _push_single_rows(self, base: Uint64, peers: cute.Tensor, rank: Uint32,
                          tokens: Uint32, epoch: Uint32, by_warp: cute.Pointer, stage: cute.Pointer, pull_bar: cute.Pointer,
                          phases: cute.Pointer, warp_row_bytes: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        warps = self.threads // 32
        senders = min(8, self.grid // 2 if self.source_inbox else self.grid)
        if block < senders:
            self._announce_singletons(base, peers, rank, epoch, senders, False)
            cute.arch.sync_threads()
            if tid == 0:
                self._fine(base, epoch, 22, Uint32(block), Uint32(0), Uint32(0), Uint32(0))
            pushed = Uint32(0)
            for route in cutlass.range(warp, tokens * self.topk, warps):
                logical = cell(base, Uint64(self.off_topk_idx) + Uint64(route) * 8, Int64)[0]
                if logical >= 0 and logical < self.eco_logical:
                    e = Uint32(logical)
                    if e % senders == block and not self._eco_has_replica(base, e):
                        physical = self._eco_slot_of(base, e, 0)
                        dst = Uint64(peers[physical // self.local])
                        expert = physical % Uint32(self.local)
                        if cutlass.const_expr(self.fixed_route_order):
                            ordinal = self._field(base, 'used_route_ordinal', Uint32)[route]
                        else:
                            ordinal = self._field(base, 'push_ordinal', Uint32)[route]
                        if cutlass.const_expr(self.source_inbox):
                            self._inbox_send(base, dst, rank, expert, ordinal, Uint32(route),
                                             stage, pull_bar, phases, warp_row_bytes)
                        else:
                            prefix = self._field(base, 'push_base', Uint32)[e]
                            self._push_row(base, dst, rank, expert, prefix + ordinal, Uint32(route),
                                           epoch, stage, pull_bar, phases, warp_row_bytes)
                        if cutlass.const_expr(self.fine_trace):
                            pushed += Uint32(1)
            cute.arch.sync_threads()
            if cutlass.const_expr(not self.source_inbox):
                self._announce_singletons(base, peers, rank, epoch, senders, True)
            if cutlass.const_expr(self.fine_trace):
                # Copy barriers are idle and the counts/prefix area is still unused.
                if lane == 0:
                    by_warp[warp] = pushed
                cute.arch.sync_threads()
                if tid == 0:
                    total = Uint32(0)
                    for w in cutlass.range_constexpr(warps):
                        total += by_warp[w]
                    self._fine(base, epoch, 23, Uint32(block), total, Uint32(0), Uint32(0))
        cute.arch.sync_threads()

    @cute.jit
    def _receiver_indices(self, base: Uint64, peer_table: cute.Tensor, rank: Uint32,
                          epoch: Uint32, scratch: cute.Pointer):
        """Own one source at a time. All hosting ranks compact its gate IDs in identical order."""
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane = Uint32(tid % 32)
        ids = cute.recast_ptr(scratch, dtype=Int64)
        slot_of = cute.recast_ptr(scratch + self.sr_table_bytes, dtype=Uint32)
        carry = slot_of + self.eco_logical
        prefix = carry + self.local
        bar = cute.recast_ptr(scratch + self.sr_bar_offset, dtype=Uint64)
        state = cute.recast_ptr(scratch + self.sr_bar_offset + 8, dtype=Uint32)
        if tid == 0:
            state[0] = Uint32(0)
            cute.arch.mbarrier_init(bar, 1)
            cute.arch.mbarrier_init_fence()
        for e in cutlass.range(tid, self.eco_logical, self.threads):
            slot_of[Uint32(e)] = Uint32(0xffffffff)
        cute.arch.sync_threads()
        index = self._dispatch_replica_index(base, epoch)
        for s in cutlass.range(tid, self.local, self.threads):
            packed = Uint32(index[self.replica_shared_words + rank * Uint32(self.local) + Uint32(s)])
            if packed >> Uint32(16) != Uint32(0):
                slot_of[packed & Uint32(0xffff)] = Uint32(s)
        cute.arch.sync_threads()
        for source in cutlass.range(block, self.ranks, self.grid):
            src = Uint32(source)
            remote = Uint64(peer_table[src])
            head = self._field(remote, 'header', Uint32)
            # The producer sets input_tokens before the system release in this epoch.
            if tid == 0:
                wait_epoch(head + 1, epoch, True)
                state[1] = Uint32(ld_acquire_sys_u32(head + 2)) * Uint32(self.topk)
            for s in cutlass.range(tid, self.local, self.threads):
                carry[Uint32(s)] = Uint32(0)
            cute.arch.sync_threads()
            n = Uint32(state[1])
            for first in cutlass.range(Uint32(0), n, 64 * self.topk):
                start = Uint32(first)
                length = min(Uint32(64 * self.topk), n - start)
                if tid == 0:
                    remote_ids = self._field(remote, 'topk_idx', Int64) + Uint64(start)
                    bulk_g2s_1d(scratch, remote_ids, length * Uint32(8), bar)
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, length * Uint32(8))
                for c in cutlass.range(tid, self.sr_chunks * self.local, self.threads):
                    prefix[Uint32(c)] = Uint32(0)
                if tid == 0:
                    phase = Uint32(state[0])
                    cute.arch.mbarrier_wait(bar, phase)
                    state[0] = phase ^ Uint32(1)
                cute.arch.sync_threads()
                waves = (64 * self.topk + self.threads - 1) // self.threads
                slots = cute.make_rmem_tensor((waves,), Uint32)
                priors = cute.make_rmem_tensor((waves,), Uint32)
                for wave in cutlass.range_constexpr(waves):
                    pos = Uint32(wave * self.threads) + Uint32(tid)
                    slot = Uint32(0xffffffff)
                    if pos < length:
                        logical = Uint64(ids[pos])
                        if logical < Uint64(self.eco_logical):
                            slot = Uint32(slot_of[Uint32(logical)])
                    mask = matching_lanes_u32(slot)
                    prior = Uint32(cute.arch.popc(mask & ((Uint32(1) << lane) - Uint32(1))))
                    slots[wave], priors[wave] = slot, prior
                    if slot < Uint32(self.local) and prior == 0:
                        prefix[(pos // Uint32(32)) * Uint32(self.local) + slot] = Uint32(cute.arch.popc(mask))
                cute.arch.sync_threads()
                for s in cutlass.range(tid, self.local, self.threads):
                    slot = Uint32(s)
                    total = Uint32(carry[slot])
                    for chunk in cutlass.range_constexpr(self.sr_chunks):
                        cell_id = Uint32(chunk * self.local) + slot
                        count = Uint32(prefix[cell_id])
                        prefix[cell_id] = total
                        total += count
                    carry[slot] = total
                cute.arch.sync_threads()
                for wave in cutlass.range_constexpr(waves):
                    pos = Uint32(wave * self.threads) + Uint32(tid)
                    slot = Uint32(slots[wave])
                    if slot < Uint32(self.local):
                        ord_ = Uint32(prefix[(pos // Uint32(32)) * Uint32(self.local) + slot]) + priors[wave]
                        row = (Uint64(slot) * self.ranks + Uint64(src)) * self.capacity
                        indices = self._field(base, 'source_index', Uint32)
                        indices[row + Uint64(ord_)] = start + pos
                cute.arch.sync_threads()
            for s in cutlass.range(tid, self.local, self.threads):
                out = self._field(base, 'self_route_counts', Uint32)
                out[Uint32(s) * Uint32(self.ranks) + src] = carry[Uint32(s)]
            cute.arch.sync_threads()

    @cute.jit
    def _dispatch_replica_index(self, base: Uint64, epoch: Uint32):
        index = self._field(base, 'eco_replica_index', Uint32)
        if cutlass.const_expr(self.eco_per_layer):
            layer = (epoch + Uint32(self.n_layers - 1)) % Uint32(self.n_layers)
            index = index + Uint64(layer) * Uint64(self.replica_row_words)
        return index

    @cute.jit
    def _send_indexed_copies(self, index, peer_table, e, rank, slot, route):
        desc = Uint32(index[e])
        start = Uint32(self.eco_logical) + (desc >> Uint32(8))
        for k in cutlass.range(desc & Uint32(255)):
            s = Uint32(index[start + Uint32(k)])
            addr = (Uint64(self.off_source_index) +
                    ((Uint64(s % Uint32(self.local)) * self.ranks + rank)
                     * self.capacity + slot) * 4)
            out = cell(Uint64(peer_table[s // self.local]), addr, Uint32)
            out[0] = Uint32(route)

    @cute.jit
    def _publish_dispatch_counts(self, base, peers, rank, epoch, head, index, scratch):
        # Same final exchange rendezvous as _dispatch_grid(13, 14, True).
        # Its last CTA sees every producer's final ordinal counter. Publish each
        # destination's column, including zero counts, before releasing source_ready.
        tid, _, _ = cute.arch.thread_idx()
        last = cute.recast_ptr(scratch, dtype=Uint32)
        fence_sys()
        cute.arch.sync_threads()
        if tid == 0:
            arrived = atom_acq_rel_add_u32(head + 13, Uint32(1))
            last[0] = Uint32(arrived == self.grid - 1)
        cute.arch.sync_threads()
        if last[0] != Uint32(0):
            counts = self._field(base, 'send_count', Uint32)
            gen = (epoch & Uint32(1)) * Uint32(self.local * self.ranks)
            for s in cutlass.range(tid, self.physical, self.threads):
                logical = index[self.replica_shared_words + Uint32(s)] & Uint32(0xffff)
                at = gen + (Uint32(s) % Uint32(self.local)) * Uint32(self.ranks) + rank
                out = cell(Uint64(peers[Uint32(s) // Uint32(self.local)]),
                           Uint64(self.off_dispatch_counts) + Uint64(at) * 4, Uint32)
                out[0] = counts[logical]
            fence_sys()
            cute.arch.sync_threads()
            if tid == 0:
                st_release_u32(head + 1, epoch, True)
                st_release_u32(head + 14, epoch, False)
        if tid == 0:
            wait_epoch(head + 14, epoch, False)
        cute.arch.sync_threads()

    @cute.jit
    def _dispatch_exchange(self, base: Uint64, peers: cute.Pointer, rank: Uint32,
                   tokens: Uint32, stream: cutlass.Constexpr, scratch=None):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        peer_table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
        head = self._field(base, 'header', Uint32)
        epoch = ld_acquire_gpu_u32(head)
        # [RANK-TS] This rank's MoE cost = (dispatch kernel entry) ..
        # (compute kernel exit). Both are per-rank and NOT synchronised with
        # the peers, unlike the pull/combine barrier points the earlier
        # measurement used (those differ by only 2-3 us across the 8 ranks
        # because everyone waits for everyone).
        #   pull_tl[1] = dispatch entry    pull_tl[2] = compute exit
        #   pull_tl[6] = combine entry     pull_tl[7] = combine exit
        if cutlass.const_expr(self.pull_trace):
            if block == 0 and tid == 0:
                # [PHASES] [10] = CTA0 lands in the dispatch kernel. This is
                # NOT "dispatch started working": the 24 CTAs still have to
                # rendezvous (`_dispatch_grid` below), and the last one in can
                # be up to ~0.4 ms late because the launch itself is staggered.
                self._pull_tl_write(base, epoch, 10, read_globaltimer())
                if cutlass.const_expr(self.step_profile):
                    self._pull_tl_write_raw(base, epoch, Uint32(22), Uint32(self.max_m))
                    self._pull_tl_write_raw(base, epoch, Uint32(23), tokens)
                    self._pull_tl_prime(base, epoch, 4)
                if cutlass.const_expr(self.release_trace):
                    self._pull_tl_prime(base, epoch, 8)
                    self._pull_tl_prime(base, epoch, 9)
                # Prime every min/max-reduced slot used by this call so a
                # stale ring row can never win the reduction.
                self._pull_tl_prime(base, epoch, 15)   # first routed task
                if cutlass.const_expr(not self.shared_first_trace):
                    self._pull_tl_prime(base, epoch, 16)
                self._pull_tl_prime(base, epoch, 19)   # CTA rendezvous (max)
                self._pull_tl_prime(base, epoch, 20)   # push begin (min)
                self._pull_tl_prime(base, epoch, 21)   # push end (max)
        if cutlass.const_expr(self.has_step_clock):
            step_ptr = self._field(base, 'eco_tl_step', Uint32)
            if block == 0 and tid == 0:
                # [PHASES] publish this call's row index before anything else,
                # for the ECO timeline and for the pull-trace phase stamps
                # (the compute role cannot trust its own `epoch`).
                step_ptr[0] = epoch
        if cutlass.const_expr(self.eco_trace and self.eco):
            step_ptr = self._field(base, 'eco_tl_step', Uint32)
            # [ECO-MEAS] block 0 clears the whole trace window for this call.
            # The pre-existing rendezvous #1 right below orders this before any
            # CTA writes a min/max slot, so no stale value can win.
            self._eco_trace_reset(base)
            # NOTE: slot 0 is written AFTER rendezvous #1 below, so it can only
            # observe timestamps taken after the clear.
        if block == 0 and tid == 0:
            token_out = cell(base, Uint64(8), Uint32)
            token_out[0] = tokens
        if cutlass.const_expr(self.single_push and stream):
            if block == 0 and tid == 0:
                ticket_out = self._field(base, 'push_ticket', Uint32)
                ticket_out[0] = Uint32(0)
        if cutlass.const_expr(not self.self_route):
            for e in cutlass.range(block * self.threads + tid, self.ranks * self.local,
                                   self.grid * self.threads):
                out = cell(base, Uint64(self.off_send_count) + Uint64(e) * 4, Uint32)
                out[0] = Uint32(0)
        if cutlass.const_expr(self.block_ready):
            # [ECO-BLKRDY] Reset the per-slot block counters for this call.
            # They are monotonic across calls otherwise, and the producer's
            # first `wait < rows_needed` would pass instantly on stale values.
            for e in cutlass.range(block * self.threads + tid, self.local,
                                   self.grid * self.threads):
                br_out = self._field(base, 'l1_block_ready', Uint32) + Uint32(e)
                br_out[0] = Uint32(0)
        # Four launch-bounded resident CTAs per communication SM make this
        # local grid rendezvous safe even when the compute partition is busy.
        self._dispatch_grid(base, head, epoch, 11, 12, False)
        # [PHASES] [19] = all 24 dispatch CTAs of THIS rank have arrived, i.e.
        # routing/count-exchange may now run. `red.global.max` keeps the LAST
        # arrival, which is what "the rank is ready" means.
        if cutlass.const_expr(self.pull_trace):
            self._pull_tl_max(base, epoch, 19)
        if cutlass.const_expr(self.eco_trace and self.eco):
            self._eco_trace(base, 0, 1)       # slot 0: earliest CTA (after clear)
            if block == 0 and tid == 0:
                self._eco_trace(base, 1, 0)   # slot 1: rendezvous #1 done
        # ══════════════════════════════════════════════════════════════════
        # [ECO-SM90] PHASE A -- the plan's input, fully decoupled from the push.
        # Mirrors SM100 (eco_unit_kernel.cu L128-129 count -> L293 broadcast ->
        # L304-341 local read): the demand comes from the route table, every
        # rank broadcasts its row into every peer, one cross-rank barrier
        # confirms arrival, and the plan then reads LOCAL memory only. The push
        # below therefore runs CONCURRENTLY with the plan instead of in front
        # of it.
        # ══════════════════════════════════════════════════════════════════
        if cutlass.const_expr(self.eco):
            # ══════════════════════════════════════════════════════════════
            # [ECO-MOVE] The counting and broadcasting that used to live here
            # now run inside the PLAN kernel (role 5), because they are
            # ECO-only work and had no business sitting on the critical path
            # of the single-copy slots. What remains here is one release: the
            # plan CTA is resident and only needs to be told "this call's
            # topk_idx is valid".
            #
            # Ordering: `topk_idx` is written by vLLM *before* the kernel
            # launches (host-side copy), and the push loop below only reads
            # it, so waking the plan first is safe. The plan reads the SAME
            # array to build its own histogram, exactly like SM100
            # (eco_unit_kernel.cu L128-129).
            #
            # `eco_ready[0]` keeps its epoch token semantics (`epoch + 1`).
            # ══════════════════════════════════════════════════════════════
            if block == 0 and tid == 0:
                self._eco_tl_write(base, epoch, 1, read_globaltimer())  # plan_wake
                st_release_u32(self._field(base, 'eco_ready', Uint32),
                               epoch + Uint32(1), False)
            cute.arch.sync_threads()
        # [PHASES] [20] = earliest CTA entering the routing/count-exchange
        # push loop. Together with [19] this brackets the exchange itself.
        if cutlass.const_expr(self.pull_trace):
            self._pull_tl_min_first(base, epoch, 20)
        if block == 0 and tid == 0:
            self._eco_tl_write(base, epoch, 8, read_globaltimer())      # push_begin

        if cutlass.const_expr(self.dispatch_tables):
            index = self._dispatch_replica_index(base, epoch)
        if cutlass.const_expr(self.self_route):
            if block == 0 and tid == 0:
                st_release_u32(head + 1, epoch, True)
            self._receiver_indices(base, peer_table, rank, epoch, scratch)
            # Local readers need only this GPU's completed index/count rows.
            # The existing all-rank compute_ready join retires old top-k readers.
            self._dispatch_grid(base, head, epoch, 13, 14, False)
        else:
            for route in cutlass.range(block * self.threads + tid, tokens * self.topk,
                                       self.grid * self.threads):
                expert_id = cell(base, Uint64(self.off_topk_idx) + Uint64(route) * 8, Int64)[0]
                if cutlass.const_expr(self.eco):
                    # [ECO-SM90] `topk_idx` holds a LOGICAL expert id. Every active
                    # copy gets its own copy of the route, so each replica's pull
                    # phase can take its quota slice of the expert's canonical
                    # order (spec §5.6). A single-copy expert has one entry in
                    # `copies`, so it is written exactly once.
                    if expert_id >= 0 and expert_id < Int64(self.eco_logical):
                        e = Uint32(expert_id)
                        # ONE counter per logical expert: every copy of the expert
                        # must see the SAME canonical order, because each copy
                        # pulls the slice [quota_start, quota_start + quota) of it
                        # (spec §5.6). A per-slot counter would give each copy a
                        # different order, and the slices would overlap and lose
                        # tokens.
                        slot = atom_add_u32(
                            self._field(base, 'send_count', Uint32) + e, Uint32(1))
                        if cutlass.const_expr(self.fixed_route_order):
                            # In a controlled replay all source routes have a stable
                            # ordinal within their logical expert. send_count still
                            # counts every row for exchange. Warmup uses the sentinel.
                            order = cell(base, Uint64(self.off_route_ordinal) + Uint64(route) * 4, Int32)[0]
                            if order >= Int32(0):
                                slot = Uint32(order)
                            used = cell(base, Uint64(self.off_used_route_ordinal) + Uint64(route) * 4, Uint32)
                            used[0] = slot
                        # NOTE: `range_constexpr` unrolls in Python, so it cannot
                        # contain `continue`; the two skip conditions are nested.
                        if cutlass.const_expr(self.split_exchange or self.source_index_pull):
                            first = self._eco_slot_of(base, e, 0)
                            # Metadata packs active copies first; the next entry is
                            # either another active slot, passive, or the sentinel.
                            if not self._eco_has_replica(base, e):
                                addr = (Uint64(self.off_source_index)
                                        + ((Uint64(first % Uint32(self.local)) * self.ranks + rank)
                                           * self.capacity + slot) * 4)
                                dst_index = cell(Uint64(peer_table[first // self.local]), addr, Uint32)
                                dst_index[0] = Uint32(route)
                            elif cutlass.const_expr(self.source_index_pull):
                                entry = cell(base, Uint64(self.off_source_routes) +
                                             (Uint64(e) * self.capacity + slot) * 4, Uint32)
                                entry[0] = Uint32(route)
                            elif cutlass.const_expr(not self.fixed_route_order):
                                saved = cell(base, Uint64(self.off_replica_ordinal) + Uint64(route) * 4, Uint32)
                                saved[0] = slot
                        elif cutlass.const_expr(self.dispatch_tables):
                            self._send_indexed_copies(index, peer_table, e, rank, slot, route)
                        else:
                            send_index = Boolean(True)
                            if cutlass.const_expr(self.single_push and stream):
                                send_index = Boolean(False)
                                if self._eco_has_replica(base, e):
                                    local_index = self._field(base, 'source_routes', Uint32)
                                    local_index[e * self.capacity + slot] = Uint32(route)
                                if cutlass.const_expr(not self.fixed_route_order):
                                    if not send_index:
                                        saved = cell(base, Uint64(self.off_push_ordinal) + Uint64(route) * 4, Uint32)
                                        saved[0] = slot
                            if send_index:
                                for k in cutlass.range_constexpr(self.eco_max_copies):
                                    raw = self._eco_copy(base, e, k)
                                    # 0x7FFF: unused entry; bit 15: passive copy
                                    if raw != Uint32(0x7FFF) and (raw & Uint32(0x8000)) == Uint32(0):
                                        s = raw & Uint32(0x7FFF)
                                        dst = Uint64(peer_table[s // self.local])
                                        addr = (Uint64(self.off_source_index)
                                                + ((Uint64(s % Uint32(self.local)) * self.ranks + rank)
                                                   * self.capacity + slot) * 4)
                                        cell(dst, addr, Uint32)[0] = Uint32(route)
                elif expert_id >= 0 and expert_id < self.ranks * self.local:
                    expert_u = Uint32(expert_id)
                    slot = atom_add_u32(self._field(base, 'send_count', Uint32) + expert_u, Uint32(1))
                    if cutlass.const_expr(self.fixed_route_order):
                        ordinal = self._field(base, 'route_ordinal', Int32)[route]
                        if ordinal >= Int32(0):
                            slot = Uint32(ordinal)
                        used = self._field(base, 'used_route_ordinal', Uint32)
                        used[route] = slot
                    destination = Uint64(peer_table[expert_u // self.local])
                    address = Uint64(self.off_source_index) + ((Uint64(expert_u % self.local) * self.ranks + rank) * self.capacity + slot) * 4
                    route_out = cell(destination, address, Uint32)
                    route_out[0] = Uint32(route)
            if cutlass.const_expr(self.dispatch_tables):
                self._publish_dispatch_counts(base, peer_table, rank, epoch, head, index, scratch)
            else:
                self._dispatch_grid(base, head, epoch, 13, 14, True)
        # [PHASES] [21] = routing/count-exchange REALLY finished on this rank:
        # the second `_dispatch_grid` above already waited for all 24 CTAs, so
        # a plain store is exact here (every CTA arrives at the same barrier).
        if cutlass.const_expr(self.pull_trace and not self.single_push):
            if block == 0 and tid == 0:
                self._pull_tl_write(base, epoch, 21, read_globaltimer())
        if block == 0 and tid == 0:
            self._eco_tl_write(base, epoch, 9, read_globaltimer())      # push_end
            # [PULL-TRACE] [3] kept for older analysers: same instant as [21].
            if cutlass.const_expr(not self.single_push):
                self._pull_tl_write(base, epoch, 3, read_globaltimer())
        if cutlass.const_expr(self.role == 9):
            # The other CTAs may exit. A single small CTA can never monopolize
            # the communication partition while waiting for the plan to land.
            if block == 0 and tid == 0:
                wait_epoch(self._field(base, 'eco_ready', Uint32) + 3, epoch + Uint32(1), False)

    @cute.jit
    def _dispatch(self, base: Uint64, peers: cute.Pointer, rank: Uint32,
                   tokens: Uint32, stats: cute.Pointer, win: cute.Pointer, stream: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        peer_table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
        head = self._field(base, 'header', Uint32)
        epoch = ld_acquire_gpu_u32(head)
        sample_pull = Boolean(False)
        if cutlass.const_expr(self.first_pull_sample):
            sample_pull = epoch == self._field(base, 'sample_epoch', Uint32)[0]
        if cutlass.const_expr(not self.exchange_first):
            self._dispatch_exchange(base, peers, rank, tokens, stream, win)
        # [ECO-SM90] The plan was already woken before the push; nothing to do
        # here any more.
        if cutlass.const_expr(not self.self_route and not (self.single_push and stream)):
            if tid < self.ranks:
                wait_epoch(self._field(Uint64(peer_table[tid]), 'header', Uint32) + 1, epoch, True)
            cute.arch.sync_threads()
        # [ECO-SM90] The counts row was broadcast BEFORE the push (phase A), so
        # the plan is already running here; nothing left to do for ECO.
        # [ECO-PULL] TMA staging for the token copy. The old loop moved a token
        # with 320 synchronous `ld.global.v4`/`st.global.v4` pairs of 16 bytes
        # each (one per lane per 5120-byte row), which measured 4.4 GB/s --
        # about 90x below NVLink. SM100 pulls through shared memory with
        # `cp.async.bulk` instead (impls/sm100_fp8_fp4_gc_moe.py L1193-1200),
        # and so do we now: one bulk g2s of the whole row, one bulk s2g out.
        #
        # ONE staging row per warp -- exactly what SM100 reserves
        # (layout/gc_moe.py L76 `dispatch_warps * pull_bytes`; there is no
        # double buffer there). SM100 hides the copy latency by deferring the
        # `mbarrier_wait` of the last chunk to AFTER the weight/scale work
        # (sm100_fp8_fp4_gc_moe.py L1184-1269), not by alternating buffers.
        #
        # The launch heuristic sizes the grid so every dispatch CTA can
        # reside on the partition while waiting at _dispatch_grid.
        warp_row_bytes = ((self.hidden + (self.hidden // 128) * 4 + 15) // 16) * 16
        n_warps = self.threads // 32
        # Slice the same 1024-byte-aligned allocation as the launch heuristic:
        # counts and prefix at the bottom, one row per warp, then the barrier tail.
        pull_stage_bytes = n_warps * warp_row_bytes
        stage = win + Uint32(self.smem) - Uint32(pull_stage_bytes) - Uint32(384)
        pull_bar = cute.recast_ptr(win + Uint32(self.smem) - Uint32(384), dtype=Uint64)
        # the small shared arrays live at the bottom of the same window
        counts = cute.recast_ptr(win, dtype=Uint32)
        prefix = cute.recast_ptr(win + Uint32(4 * self.ranks), dtype=Uint32)
        total_shared = cute.recast_ptr(win + Uint32(4 * (2 * self.ranks + 1)), dtype=Uint32)
        if tid < Uint32(n_warps):
            cute.arch.mbarrier_init(pull_bar + Uint64(tid), 1)
        cute.arch.sync_threads()
        # The barrier was just written; the fence makes the initialisation
        # visible to the arriving TMA engine (same pattern as `_tile_sync`).
        cute.arch.mbarrier_init_fence()
        # [ECO-SM90] A replica slot only knows how many tokens it owns after
        # the plan published their quotas, so its slice is [quota_start,
        # quota_start + quota]. Single-copy slots keep the whole stream and are
        # never blocked on the plan, which is what lets them overlap.
        # [PULL-TRACE] pull start: every CTA has passed the cross-rank wait and
        # is about to touch the first local slot.
        if cutlass.const_expr(self.step_profile):
            # earliest CTA entering the slot loop after the peer-readiness wait
            if tid == 0 and block < self.local:
                self._pull_tl_min(base, epoch, 4)
        if cutlass.const_expr(not self.step_profile):
            if block == 0 and tid == 0:
                self._pull_tl_write(base, epoch, 4, read_globaltimer())
        # [ECO-SM90] Blocks grid-stride over the local slots exactly like the
        # plain path. A replica slot blocks here until the plan has published
        # its quota (the two-phase split of spec §5.3 without growing the grid,
        # which the dispatch role's whole-grid rendezvous forbids), so
        # single-copy slots keep pulling while the plan runs.
        # [ECO-PULL] mbarrier phase, hoisted ABOVE the slot loop. A barrier's
        # phase flips on every arrive/complete and the same warp reuses the
        # same barrier across slots, so resetting it per slot hangs the second
        # slot onward (this was the TMA deadlock).
        #
        # [ECO-PULL] The mbarrier phase lives in SHARED memory, not in a
        # Python-side variable. `for expert in cutlass.range(...)` is a staged
        # (device-side) loop, so a variable assigned inside it is re-initialised
        # on every iteration -- the phase would silently restart at 0 while the
        # hardware barrier had already flipped, and the wait would hang. A
        # shared word survives across iterations because it is real memory.
        # placed just after the staging rows, before the 256 B barrier block,
        # so it cannot collide with counts/prefix/total_shared at the bottom
        pull_phase_smem = cute.recast_ptr(
            win + Uint32(self.smem) - Uint32(128), dtype=Uint32)
        if tid < Uint32(n_warps):
            pull_phase_smem[tid] = Uint32(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.single_push and stream):
            self._push_single_rows(base, peer_table, rank, tokens, epoch, counts, stage, pull_bar,
                                   pull_phase_smem, warp_row_bytes)
            if cutlass.const_expr(self.source_inbox):
                if block >= self.grid // 2:
                    self._inbox_receive(base, rank, epoch, stage, pull_bar, pull_phase_smem, warp_row_bytes)
                else:
                    self._push_replica_work(base, peer_table, rank, epoch, counts, stage, pull_bar,
                                            pull_phase_smem, warp_row_bytes)
            elif block == self.grid - 1:
                self._publish_push_blocks(base, rank, epoch)
            else:
                self._push_replica_work(base, peer_table, rank, epoch, counts, stage, pull_bar,
                                        pull_phase_smem, warp_row_bytes)
        if cutlass.const_expr(self.dispatch_tables):
            index = self._dispatch_replica_index(base, epoch)
        for expert in cutlass.range(block, self.local, self.grid):
            # [ECO-SM90] per logical expert, because the copies of an expert
            # share one canonical order; without ECO the key is the global
            # slot (rank * local + local slot), as before.
            # [ECO-SM90] `expert` is this rank's LOCAL slot index; EcoMeta,
            # eco_quota and eco_quota_start are indexed by GLOBAL slot.
            global_slot = rank * Uint32(self.local) + Uint32(expert)
            slot_expert = global_slot
            key = global_slot
            if cutlass.const_expr(self.eco):
                if cutlass.const_expr(self.dispatch_tables):
                    flags = Uint32(index[self.replica_shared_words + global_slot])
                    slot_expert = flags & Uint32(0xffff)
                else:
                    slot_expert = self._eco_phy(base, global_slot)
                # ECO's send_count is indexed by LOGICAL expert (one canonical
                # stream per expert, shared by all of its copies).
                key = slot_expert
            # [ECO-FINE] type 1 = this slot's CTA enters its pull.
            #   id = global slot, a0 = local slot, a1 = CTA block,
            #   a2 = number of ACTIVE copies of this logical expert
            #   (1 => single-copy slot, >1 => replica slot that waits on plan)
            # [ECO-FIX] `eco_meta` only exists when the buffer was built with
            # `eco=True`, so every `_eco_copy` / `_eco_ncopies` read must be
            # gated on `self.eco` as well as on `fine_trace`. A non-ECO arm
            # (vanilla / random / rr) that enables GC_MOE_FINE_TRACE used to
            # raise "'SM90GCMoERoleKernel' object has no attribute
            # 'off_eco_meta'" before the first engine step.
            if cutlass.const_expr(self.fine_trace):
                if cutlass.const_expr(self.eco):
                    if tid == 0:
                        self._fine(base, epoch, 1, global_slot, Uint32(expert),
                                   block, self._eco_ncopies(base, slot_expert))
                        # [ECO-FINE] type 12 = raw copies[expert][0..5] half-words.
                        # Two records because a record carries only three args:
                        #   12: copies[0..2]   13: copies[3..5]
                        self._fine(base, epoch, 12, global_slot,
                                   self._eco_copy(base, slot_expert, 0),
                                   self._eco_copy(base, slot_expert, 1),
                                   self._eco_copy(base, slot_expert, 2))
                        self._fine(base, epoch, 13, global_slot,
                                   self._eco_copy(base, slot_expert, 3),
                                   self._eco_copy(base, slot_expert, 4),
                                   self._eco_copy(base, slot_expert, 5))
                else:
                    # Non-ECO: still emit slot_begin (type 1) so the pull table
                    # exists for every arm; a slot is its own expert and has
                    # exactly one "copy" by construction.
                    if tid == 0:
                        self._fine(base, epoch, 1, global_slot, Uint32(expert),
                                   block, Uint32(1))
            # [ECO-PULL] SM100 style (impls/sm100_fp8_fp4_gc_moe.py L1030-1060):
            # warp 0 builds the per-source counts from its LANE registers, so
            # there is no serial shared-memory walk and only ONE CTA barrier.
            # The old version stored the counts in shared memory and had
            # thread 0 walk them serially inside TWO CTA-wide `sync_threads()`;
            # that pair of 256-thread barriers plus the 8-step serial loop was
            # the fixed per-slot cost (~0.8 us/slot, 45 us over 56 slots).
            needs_prefix = Boolean(True)
            if cutlass.const_expr(self.single_push and stream):
                needs_prefix = Boolean(False)
                if tid == 0:
                    total_shared[0] = Uint32(0)
                    if self._eco_is_active(base, key, global_slot):
                        state = self._push_state(base, epoch, Uint32(expert))
                        count = ld_acquire_gpu_u32(state + self.ranks + 1)
                        while count == Uint32(0):
                            count = ld_acquire_gpu_u32(state + self.ranks + 1)
                        total_shared[0] = count - Uint32(1)
            if needs_prefix:
                if warp == Uint32(0):
                    my_count = Uint32(0)
                    if lane < Uint32(self.ranks):
                        if cutlass.const_expr(self.dispatch_tables):
                            local_counts = self._field(base, 'dispatch_counts', Uint32)
                            row = (epoch & Uint32(1)) * Uint32(self.local) + Uint32(expert)
                            my_count = Uint32(local_counts[row * Uint32(self.ranks) + Uint32(lane)])
                        elif cutlass.const_expr(self.self_route):
                            local_counts = self._field(base, 'self_route_counts', Uint32)
                            my_count = Uint32(local_counts[Uint32(expert) * Uint32(self.ranks) + Uint32(lane)])
                        else:
                            source_base = Uint64(peer_table[lane])
                            source_count = self._field(source_base, 'send_count', Uint32)
                            my_count = ld_acquire_sys_u32(source_count + key)
                    if lane < Uint32(self.ranks):
                        counts[lane] = my_count
                    cute.arch.sync_warp()
                    if lane == Uint32(0):
                        running_count = Uint32(0)
                        prefix[0] = Uint32(0)
                        for source in cutlass.range_constexpr(self.ranks):
                            running_count += counts[source]
                            prefix[source + 1] = running_count
                        total_shared[0] = running_count
            cute.arch.sync_threads()
            total = Uint32(total_shared[0])
            # [ECO-SM90] replica slots: wait for the plan, then take our slice
            # [ECO-SM90] `replicated` is decided from EcoMeta (does this
            # slot's logical expert have more than one active copy?), not from
            # a num_fixed prefix: the EPLB packer does not guarantee that the
            # single-copy slots come first on a rank.
            replica = Uint32(0)
            lo = Uint32(0)
            hi = total
            if cutlass.const_expr(self.eco):
                # [ECO-SM90] PASSIVE copies pull nothing. A passive copy is a
                # duplicate an expert holds on a rank that already serves it
                # (unit_ref.py L36): the plan never gives it a quota, and every
                # copy receives the FULL canonical stream, so letting it pull
                # would duplicate that expert's tokens (measured: exactly the
                # 2 passive experts' demand came out twice).
                if cutlass.const_expr(self.dispatch_tables):
                    if (flags >> Uint32(16)) == Uint32(0):
                        hi = Uint32(0)
                    n_copies_here = Uint32(index[slot_expert]) & Uint32(255)
                else:
                    if not self._eco_is_active(base, slot_expert, global_slot):
                        hi = Uint32(0)
                    n_copies_here = self._eco_ncopies(base, slot_expert)
                if n_copies_here <= Uint32(1):
                    # [ECO-TRACE] slot 10 = first single-copy slot to start
                    # pulling (it never waits for the plan)
                    self._eco_tl_mark(base, epoch, 1, Uint32(0), 10, True)
                if n_copies_here > Uint32(1) and not cutlass.const_expr(self.single_push and stream):
                    replica = Uint32(1)
                    # [ECO-TRACE] slot 12 = first replica slot to obtain the
                    # plan (i.e. the replica phase really starting)
                    self._eco_tl_mark(base, epoch, 0, Uint32(0), 12, True)
                    if cutlass.const_expr(not self.eco_nosplit):
                        # [ECO-MEAS] slot 27: how long a REPLICA slot waits for
                        # the plan. This is the direct measurement of the
                        # suspected "24 replica slots serialised behind the
                        # plan" cost; accumulated, so divide by the call count.
                        # slot 6 (min) = first replica CTA to start waiting,
                        # slot 7 (max) = last one to obtain the plan.
                        # 7-6 is the TAIL: from "somebody waits" to "everybody
                        # has the quotas".
                        if cutlass.const_expr(self.eco_trace and self.eco):
                            if tid == 0:
                                self._eco_trace(base, 6, 1)
                        wait_begin = read_globaltimer()
                        # [ECO-TRACE] slot 14: if the single-copy phase is
                        # already finished by the time this replica slot needs
                        # the plan, record how long the plan then still took.
                        # 0 means "no starvation": the plan was ready first.
                        norep_done = Uint32(0)
                        if cutlass.const_expr(self.eco_trace and self.eco):
                            if tid == 0:
                                ctr = self._field(base, 'eco_tl_ctr', Uint32)
                                n_fixed14 = self._eco_num_fixed(base, rank)
                                if (n_fixed14 == Uint32(0) or
                                        ld_acquire_gpu_u32(ctr + Uint32(3))
                                        >= n_fixed14):
                                    norep_done = Uint32(1)
                        # [ECO-FINE] type 3 = replica slot blocks on the plan.
                        # Recorded twice (a1=0 begin / a1=1 released) so the
                        # analyser can pair them; id = global slot.
                        if cutlass.const_expr(self.fine_trace):
                            if tid == 0:
                                self._fine(base, epoch, 3, global_slot,
                                           Uint32(0), Uint32(0), Uint32(0))
                        if tid == 0:
                            wait_epoch(self._field(base, 'eco_ready', Uint32) + 1,
                                       epoch + Uint32(1), False)
                        cute.arch.sync_threads()
                        if cutlass.const_expr(self.fine_trace):
                            if tid == 0:
                                self._fine(base, epoch, 3, global_slot,
                                           Uint32(1), Uint32(0), Uint32(0))
                        if cutlass.const_expr(self.eco_trace and self.eco):
                            if tid == 0:
                                if norep_done != Uint32(0):
                                    self._eco_tl_mark(base, epoch, 4, Uint32(0),
                                                      14, True)
                        if cutlass.const_expr(self.eco_trace and self.eco):
                            if tid == 0:
                                self._eco_trace(base, 7, 2)
                        if cutlass.const_expr(self.eco_trace and self.eco):
                            if tid == 0:
                                tr = self._field(base, 'eco_trace', Uint64)
                                atom_add_u64(tr + Uint64(27),
                                             read_globaltimer() - wait_begin)
                    lo = Uint32(self._field(base, 'eco_quota_start', Uint32)[global_slot])
                    hi = lo + Uint32(self._field(base, 'eco_quota', Uint32)[global_slot])
                    # [ECO-SM90] A COPY'S SLICE MAY BE SHORTER THAN ITS QUOTA.
                    # The plan splits an expert's demand into whole units
                    # (multiples of block M), but the canonical stream is a
                    # per-source concatenation the copies slice in order: the
                    # first copy can be handed a quota that runs past the end
                    # of its own share of the stream while the next copy then
                    # starts beyond it. Each copy therefore pulls
                    # [quota_start, min(quota_start + quota, D_e)) -- a contiguous
                    # range of the SAME canonical order, so the union over the
                    # copies is still exactly [0, D_e) and no token is lost or
                    # duplicated.
                    # The plan sizes a copy's slice in UNITS (multiples of
                    # block M), so a slice can extend past the expert's real
                    # stream -- in particular a quiet expert's second copy gets
                    # a start beyond the end. Clamp to the canonical order's
                    # length: the union of the clamped slices is still exactly
                    # [0, D_e) because the quotas sum to D_e and the starts are
                    # their prefix sums.
                    if lo > total:
                        lo = total
                    if hi > total:
                        hi = total
            meta_base = Uint64(self.off_route_meta) + Uint64(expert) * self.rows * 12
            weight_base = Uint64(self.off_route_weight) + Uint64(expert) * self.rows * 4
            if cutlass.const_expr(stream):
                if tid == 0:
                    # Name the cells before storing. CuTe's loop analysis can
                    # treat self in a subscript store target as a loop-carried
                    # value, even when this constexpr branch is disabled.
                    stream_count_out = cell(
                        base, Uint64(self.off_expert_count) + Uint64(expert) * 4, Uint32)
                    stream_count_out[0] = hi - lo
                    if cutlass.const_expr(self.fine_trace):
                        if needs_prefix:
                            stream_epoch_out = cell(
                                base, Uint64(self.off_fine_epx) + Uint64(expert) * 4, Uint32)
                            stream_epoch_out[0] = epoch
                use_pull = Boolean(True)
                if cutlass.const_expr(self.single_push):
                    use_pull = replica != Uint32(0)
                if use_pull:
                    for row_lo in cutlass.range(lo, hi, self.max_m):
                        row_hi = cute.math.min(Uint32(row_lo) + Uint32(self.max_m), hi)
                        if cutlass.const_expr(self.source_index_pull):
                            if replica:
                                self._pull_replica_rows(base, peer_table, prefix, stage, pull_bar,
                                                        pull_phase_smem, warp_row_bytes, meta_base, weight_base,
                                                        Uint32(expert), slot_expert, lo, Uint32(row_lo), row_hi, epoch)
                            else:
                                self._pull_slot_rows(base, peer_table, prefix, stage, pull_bar,
                                                     pull_phase_smem, warp_row_bytes, meta_base,
                                                     weight_base, Uint32(expert), lo, Uint32(row_lo), row_hi, replica, epoch, sample_pull)
                        else:
                            self._pull_slot_rows(base, peer_table, prefix, stage, pull_bar,
                                                 pull_phase_smem, warp_row_bytes, meta_base,
                                                 weight_base, Uint32(expert), lo, Uint32(row_lo), row_hi, replica, epoch, sample_pull)
                        if tid == 0:
                            mblk = (Uint32(row_lo) - lo) // Uint32(self.max_m)
                            self._publish_l1_batch(base, head, epoch, Uint32(expert),
                                                   mblk, row_hi - Uint32(row_lo), rank)
            else:
                # The legacy path pulls the entire slot before publishing work.
                for row in cutlass.range(lo + tid, hi, self.threads):
                    source = Uint32(0)
                    for candidate in cutlass.range_constexpr(1, self.ranks):
                        if row >= prefix[candidate]:
                            source = Uint32(candidate)
                    source_slot = Uint32(row) - prefix[source]
                    index_base = base
                    index_offset = (Uint64(self.off_source_index) +
                                    ((Uint64(expert) * self.ranks + source) * self.capacity + source_slot) * 4)
                    if cutlass.const_expr(self.source_index_pull):
                        if replica != Uint32(0):
                            index_base = Uint64(peer_table[source])
                            index_offset = (Uint64(self.off_source_routes) +
                                            (Uint64(slot_expert) * self.capacity + source_slot) * 4)
                    route = cell(index_base, index_offset, Uint32)[0]
                    source_token, route_slot = route // self.topk, route % self.topk
                    local_row = Uint32(row) - lo
                    rank_out = cell(base, meta_base + Uint64(local_row * 3) * 4, Uint32)
                    rank_out[0] = source
                    token_out = cell(base, meta_base + Uint64(local_row * 3 + 1) * 4, Uint32)
                    token_out[0] = source_token
                    slot_out = cell(base, meta_base + Uint64(local_row * 3 + 2) * 4, Uint32)
                    slot_out[0] = route_slot
                    weight_out = cell(base, weight_base + Uint64(local_row) * 4, Float32)
                    weight_out[0] = cell(Uint64(peer_table[source]), Uint64(self.off_topk_weights) + Uint64(route) * 4, Float32)[0]
                cute.arch.sync_threads()
                # A warp retains one source/token pair while copying an entire
                # route, avoiding metadata reloads for every sixteen data bytes.
                # [ECO-PULL] TMA copy, structurally identical to SM100
                # (impls/sm100_fp8_fp4_gc_moe.py L1184-1200):
                #
                #     if (elect_one_sync()) {
                #         bulk_g2s_1d(smem, src, N, bar);        // issue the TMA
                #         mbarrier_arrive_and_expect_tx(bar, N); // THEN expect
                #         mbarrier_wait(bar, phase);             // drain
                #         phase ^= 1;
                #         bulk_s2g_1d(dst, smem, N);             // write back
                #         cp_async_bulk_commit_group();
                #         cp_async_bulk_wait_group(0);
                #     }
                #
                # The old loop moved a token with 320 synchronous
                # `ld.global.v4`/`st.global.v4` pairs of 16 bytes (one per lane per
                # row) and measured 4.4 GB/s -- about 90x below NVLink.
                #
                # Order matters: the arrive/expect goes AFTER the bulk issue, and
                # `elect_one_sync()` pins the work to one lane so `pull_phase`
                # (hoisted above the slot loop, as in SM100 L1072) advances once
                # per row.
                warp_row = Uint32(warp) * Uint32(warp_row_bytes)
                for pull_row in cutlass.range(lo + warp, hi, self.threads // 32):
                    local_row = Uint32(pull_row) - lo
                    source_rank = cell(base, meta_base + Uint64(local_row * 3) * 4, Uint32)[0]
                    token = cell(base, meta_base + Uint64(local_row * 3 + 1) * 4, Uint32)[0]
                    remote = Uint64(peer_table[source_rank])
                    src = remote + Uint64(self.off_x) + Uint64(token) * self.hidden
                    dst = base + Uint64(self.off_l1_acts) + \
                        (Uint64(expert) * self.rows + Uint64(local_row)) * self.hidden
                    smem_row = stage + warp_row
                    my_bar = pull_bar + Uint64(warp)
                    if cutlass.const_expr(self.pull_tma):
                      if elect_one_sync():
                        bulk_g2s_1d(smem_row,
                                    cute.make_ptr(Uint8, src, cute.AddressSpace.gmem,
                                                  assumed_align=16),
                                    Uint32(self.hidden), my_bar)
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            my_bar, Uint32(self.hidden))
                        ph = pull_phase_smem[warp]
                        cute.arch.mbarrier_wait(my_bar, ph)
                        pull_phase_smem[warp] = ph ^ Uint32(1)
                        bulk_s2g_1d(cute.make_ptr(Uint8, dst, cute.AddressSpace.gmem,
                                                  assumed_align=16),
                                    smem_row, Uint32(self.hidden))
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0)
                    else:
                        # upstream path: 320 synchronous 16-byte ld/st per row
                        for k in cutlass.range(lane, self.hidden // 16, 32):
                            copy_global_16(dst + Uint64(k) * 16, src + Uint64(k) * 16)
                    cute.arch.sync_warp()
                    # [ECO-BLKRDY] Publish this M block as soon as its last row has
                    # landed. SM100 does exactly this with
                    # `l1_full_count[ring_block]` (sm100_fp8_fp4_gc_moe.py L1330):
                    #   full_increment = block_m - (pull_token % block_m)
                    #                                   if is_last_token else 1
                    # Here the rows of one slot arrive one warp-row at a time, so
                    # the increment is 1 per row and the producer compares the
                    # running total against `block_m * (blocks_done + 1)`.
                    if cutlass.const_expr(self.block_ready):
                        if lane == Uint32(0):
                            atom_release_gpu_add_u32(
                                self._field(base, 'l1_block_ready', Uint32) + expert,
                                Uint32(1))
                    # scales: 160 B per token, small enough to keep the direct path
                    remote_sf = remote + Uint64(self.off_x_sf) + \
                        Uint64(token) * Uint64(self.hidden // 128 * 4)
                    for sf_k in cutlass.range(lane, self.hidden // 128, 32):
                        sf_value = cell(Uint64(remote_sf), Uint64(sf_k) * 4, Float32)[0]
                        sf_out = cell(base, Uint64(self.off_l1_acts_sf) +
                                      ((Uint64(expert) * (self.hidden // 128) + Uint32(sf_k))
                                       * self.rows + Uint64(local_row)) * 4, Float32)
                        sf_out[0] = sf_value * Float32(64)
                fence_gpu()
                cute.arch.sync_threads()
            owned = hi - lo
            # [ECO-FINE] type 2 = this slot finished pulling (all its tokens
            # are in l1_acts). id = global slot, a0 = local slot,
            # a1 = owned tokens, a2 = first canonical row (lo)
            if cutlass.const_expr(self.fine_trace):
                if tid == 0:
                    self._fine(base, epoch, 2, global_slot, Uint32(expert),
                               owned, lo)
            if cutlass.const_expr(self.eco_trace and self.eco):
                # [ECO-TRACE] completion marks, per class. Counting to the
                # rank's own slot total is what makes "all single-copy slots
                # done" exact without a barrier.
                # Targets are this rank's own slot counts: `num_fixed`
                # single-copy slots, then the remaining replica slots.
                n_fixed = self._eco_num_fixed(base, rank)
                n_rep = Uint32(self.local) - n_fixed
                if cutlass.const_expr(self.dispatch_tables):
                    trace_copies = n_copies_here
                else:
                    trace_copies = self._eco_ncopies(base, slot_expert)
                if trace_copies > Uint32(1):
                    # [ECO-TRACE] slot 17 = FIRST replica expert finished
                    # pulling: the moment the first replica's expert_ready is
                    # published. starvation = slot17 - slot16.
                    self._eco_tl_mark(base, epoch, 7, Uint32(0), 17, True)
                    if n_rep > Uint32(0):
                        self._eco_tl_mark(base, epoch, 2, n_rep, 13, False)
                else:
                    # [ECO-TRACE] slot 18 = FIRST single-copy slot finished
                    # pulling. The counterpart of slot 17 (first replica). The
                    # difference 18-10 is how long the fastest single-copy slot
                    # took, and 11-18 is the spread across the single-copy set.
                    self._eco_tl_mark(base, epoch, 9, Uint32(0), 18, True)
                    if n_fixed > Uint32(0):
                        self._eco_tl_mark(base, epoch, 3, n_fixed, 11, False)
            if tid == 0:
                if cutlass.const_expr(not stream):
                    count_out = cell(base, Uint64(self.off_expert_count) + Uint64(expert) * 4, Uint32)
                    count_out[0] = owned
                self._remember_placement_load(base, epoch, Uint32(expert), owned)
                if cutlass.const_expr(self.step_profile):
                    # [STEP-PROFILE] per-slot owned rows for this call.
                    sc = cell(base, Uint64(self.off_profile_slot_counts)
                              + ((epoch % Uint32(256)) * Uint32(self.local)
                                 + Uint32(expert)) * 4, Uint32)
                    sc[0] = owned
                if cutlass.const_expr(self.has_stats):
                    recv_stats = cute.make_tensor(stats, cute.make_layout((self.local,)))
                    recv_stats[expert] += owned
                    # [IR-STEP] same number, tagged by this call's (layer, step)
                    self._ir_step_write(base, epoch, Uint32(expert), owned)
                st_release_u32(self._field(base, 'expert_ready', Uint32) + Uint32(expert), epoch, False)
                if cutlass.const_expr(not stream):
                    if owned > 0:
                        # [MB-CLAIM] Publish ONE TICKET PER M BLOCK.
                        #
                        # Tickets come from the monotonic `head+7` counter, so each
                        # ticket is consumed by exactly one producer CTA and can
                        # never be revisited. Publishing per tile therefore forced a
                        # tile's extra blocks to be loaded by whichever CTA held its
                        # single ticket -- the tail collapse in the trace (one CTA
                        # busy 655->729 us on expert 46's 3 blocks while 51 idled).
                        # Per block, any free CTA can take the 2nd/3rd block.
                        if cutlass.const_expr(self.mb_claim):
                            _nmb = (owned + Uint32(self.max_m - 1)) // Uint32(self.max_m)
                            for _mb in cutlass.range(Uint32(0), _nmb):
                                active_slot = atom_add_u32(head + 7, Uint32(1))
                                active_out = cell(base, Uint64(self.off_active_expert) + Uint64(active_slot) * 4, Uint32)
                                active_out[0] = Uint32(expert)
                                mb_out = cell(base, Uint64(self.off_active_mb) + Uint64(active_slot) * 4, Uint32)
                                mb_out[0] = Uint32(_mb)
                                st_release_u32(self._field(base, 'active_ready', Uint32) + active_slot, epoch, False)
                        else:
                            # historical: one ticket for the whole (expert, ntile) tile
                            active_slot = atom_add_u32(head + 7, Uint32(1))
                            active_out = cell(base, Uint64(self.off_active_expert) + Uint64(active_slot) * 4, Uint32)
                            active_out[0] = Uint32(expert)
                            mb_out = cell(base, Uint64(self.off_active_mb) + Uint64(active_slot) * 4, Uint32)
                            mb_out[0] = Uint32(0)
                            st_release_u32(self._field(base, 'active_ready', Uint32) + active_slot, epoch, False)
                finished = Uint32(0)
                if cutlass.const_expr(stream):
                    # The last CTA must acquire all other slots' publications.
                    finished = atom_acq_rel_add_u32(head + 8, Uint32(1))
                else:
                    finished = atom_release_gpu_add_u32(head + 8, Uint32(1))
                if finished == self.local - 1:
                    st_release_u32(head + 9, epoch, False)
                    if cutlass.const_expr(self.sample_tiles):
                        if epoch == self._field(base, 'sample_epoch', Uint32)[0]:
                            pull_stamp = self._field(base, 'sample_pull_end', Uint64)
                            pull_stamp[0] = read_globaltimer()
                    # [PULL-TRACE] pull end: the LAST local slot finished.
                    self._pull_tl_write(base, epoch, 5, read_globaltimer())
            if cutlass.const_expr(self.eco_trace and self.eco):
                if tid == 0:
                    self._eco_trace(base, 8, 2)   # slot 8: role-1 CTA exits
            cute.arch.sync_threads()

    @cute.jit
    def _dispatch_direct(self, base: Uint64, peers: cute.Pointer, rank: Uint32,
                          tokens: Uint32, stats: cute.Pointer):
        tid, _, _ = cute.arch.thread_idx()
        expert, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        peer_table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
        head = self._field(base, 'header', Uint32)
        epoch = ld_acquire_gpu_u32(head)
        if expert == 0 and tid == 0:
            scan_out1 = cell(base, Uint64(8), Uint32)
            scan_out1[0] = tokens
            st_release_u32(head + 1, epoch, True)
        alloc = cutlass.utils.SmemAllocator()
        counts = alloc.allocate_tensor(Uint32, cute.make_layout((self.ranks,)), 4)
        prefix = alloc.allocate_tensor(Uint32, cute.make_layout((self.ranks + 1,)), 4)
        route_count = alloc.allocate_tensor(Uint32, cute.make_layout((1,)), 4)
        if tid < self.ranks:
            remote = Uint64(peer_table[tid])
            wait_epoch(self._field(remote, 'header', Uint32) + 1, epoch, True)
            counts[tid] = cell(remote, Uint64(8), Uint32)[0] * self.topk
        cute.arch.sync_threads()
        if tid == 0:
            running_count = Uint32(0)
            prefix[0] = Uint32(0)
            for prefix_source in cutlass.range_constexpr(self.ranks):
                running_count += counts[prefix_source]
                prefix[prefix_source + 1] = running_count
            route_count[0] = Uint32(0)
        cute.arch.sync_threads()
        meta_base = Uint64(self.off_route_meta) + Uint64(expert) * self.rows * 12
        weight_base = Uint64(self.off_route_weight) + Uint64(expert) * self.rows * 4
        for candidate_route in cutlass.range(tid, prefix[self.ranks], self.threads):
            source = Uint32(0)
            for candidate in cutlass.range_constexpr(1, self.ranks):
                if candidate_route >= prefix[candidate]:
                    source = Uint32(candidate)
            source_route = Uint32(candidate_route) - prefix[source]
            remote = Uint64(peer_table[source])
            expert_id = cell(remote, Uint64(self.off_topk_idx) + Uint64(source_route) * 8, Int64)[0]
            if expert_id == Int64(rank * self.local + Uint32(expert)):
                row = atom_shared_add_u32(route_count.iterator, Uint32(1))
                scan_out3 = cell(base, meta_base + Uint64(row * 3) * 4, Uint32)
                scan_out3[0] = source
                scan_out4 = cell(base, meta_base + Uint64(row * 3 + 1) * 4, Uint32)
                scan_out4[0] = source_route // self.topk
                scan_out5 = cell(base, meta_base + Uint64(row * 3 + 2) * 4, Uint32)
                scan_out5[0] = source_route % self.topk
                scan_out6 = cell(base, weight_base + Uint64(row) * 4, Float32)
                scan_out6[0] = cell(remote, Uint64(self.off_topk_weights) + Uint64(source_route) * 4, Float32)[0]
        cute.arch.sync_threads()
        total = route_count[0]
        # A warp retains one source/token pair while copying an entire
        # route, avoiding metadata reloads for every sixteen data bytes.
        for pull_row in cutlass.range(warp, total, self.threads // 32):
            source_rank = cell(base, meta_base + Uint64(pull_row * 3) * 4, Uint32)[0]
            token = cell(base, meta_base + Uint64(pull_row * 3 + 1) * 4, Uint32)[0]
            remote = Uint64(peer_table[source_rank])
            src = remote + Uint64(self.off_x) + Uint64(token) * self.hidden
            dst = base + Uint64(self.off_l1_acts) + (Uint64(expert) * self.rows + Uint32(pull_row)) * self.hidden
            for k in cutlass.range(lane, self.hidden // 16, 32):
                copy_global_16(dst + Uint64(k) * 16, src + Uint64(k) * 16)
            for sf_k in cutlass.range(lane, self.hidden // 128, 32):
                sf_value = cell(remote, Uint64(self.off_x_sf) + (Uint64(token) * (self.hidden // 128) + Uint32(sf_k)) * 4, Float32)[0]
                sf_out = cell(base, Uint64(self.off_l1_acts_sf) + ((Uint64(expert) * (self.hidden // 128) + Uint32(sf_k)) * self.rows + Uint32(pull_row)) * 4, Float32)
                sf_out[0] = sf_value * Float32(64)
        fence_gpu()
        cute.arch.sync_threads()
        if tid == 0:
            count_out = cell(base, Uint64(self.off_expert_count) + Uint64(expert) * 4, Uint32)
            count_out[0] = total
            self._remember_placement_load(base, epoch, Uint32(expert), total)
            if cutlass.const_expr(self.has_stats):
                recv_stats = cute.make_tensor(stats, cute.make_layout((self.local,)))
                recv_stats[expert] += total
                # [IR-STEP] same number, tagged by this call's (layer, step)
                self._ir_step_write(base, epoch, Uint32(expert), total)
            st_release_u32(self._field(base, 'expert_ready', Uint32) + Uint32(expert), epoch, False)
            if total > 0:
                # [MB-CLAIM] one ticket per M block (see the other publish site)
                if cutlass.const_expr(self.mb_claim):
                    _nmb = (total + Uint32(self.max_m - 1)) // Uint32(self.max_m)
                    for _mb in cutlass.range(Uint32(0), _nmb):
                        active_slot = atom_add_u32(head + 7, Uint32(1))
                        active_out = cell(base, Uint64(self.off_active_expert) + Uint64(active_slot) * 4, Uint32)
                        active_out[0] = Uint32(expert)
                        mb_out = cell(base, Uint64(self.off_active_mb) + Uint64(active_slot) * 4, Uint32)
                        mb_out[0] = Uint32(_mb)
                        st_release_u32(self._field(base, 'active_ready', Uint32) + active_slot, epoch, False)
                else:
                    active_slot = atom_add_u32(head + 7, Uint32(1))
                    active_out = cell(base, Uint64(self.off_active_expert) + Uint64(active_slot) * 4, Uint32)
                    active_out[0] = Uint32(expert)
                    mb_out = cell(base, Uint64(self.off_active_mb) + Uint64(active_slot) * 4, Uint32)
                    mb_out[0] = Uint32(0)
                    st_release_u32(self._field(base, 'active_ready', Uint32) + active_slot, epoch, False)
            finished = atom_release_gpu_add_u32(head + 8, Uint32(1))
            if finished == self.local - 1:
                st_release_u32(head + 9, epoch, False)
        cute.arch.sync_threads()



    @cute.jit
    def _stage(self, base: Uint64, slab: cute.Pointer, expert: Uint32,
               ntile: Uint32, start: Uint32, valid: Uint32, kb: Uint32,
               stage: Uint32, weights: cute.Pointer, offsets: cute.Pointer,
               n: cutlass.Constexpr, l1: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        k_size = self.hidden if l1 else self.intermediate
        n_size = 2 * self.intermediate if l1 else self.hidden
        input_offset = self.off_l1_acts if l1 else self.off_l2_acts
        stage_base = stage * self.stage_bytes
        if tid == 0:
            bar = cute.recast_ptr(slab + self.smem - 128 + stage * 8, dtype=Uint64)
            cute.arch.mbarrier_arrive_and_expect_tx(bar, 17408 * self.routed_n_factor)
            for sub in cutlass.range_constexpr(self.routed_n_factor):
                index = (Uint64(expert) * (n_size // 256) + ntile * self.routed_n_factor + sub) * (k_size // 128) + kb
                bulk_g2s_1d(slab + stage_base + sub * 16384, weights + index * 16384, Uint32(16384), bar)
                bulk_g2s_1d(slab + stage_base + 16384 * self.routed_n_factor + sub * 1024, offsets + index * 1024, Uint32(1024), bar)
        for j in cutlass.range(tid, n * 8, 256):
            row, k = Uint32(j // 8), Uint32((j % 8) * 16)
            size = Uint32(0)
            if row < valid:
                size = Uint32(16)
            address = base + Uint64(input_offset) + ((Uint64(expert) * self.rows + start + row) * k_size + kb * 128 + k)
            src = cute.make_ptr(Uint8, address, cute.AddressSpace.gmem, assumed_align=16)
            copy_async_16(slab + stage_base + self.routed_x_offset + canonical_offset(row, k), src, size)
        if tid < n:
            sf_size = Uint32(0)
            if tid < valid:
                sf_size = Uint32(4)
            sf_offset = self.off_l1_acts_sf if l1 else self.off_l2_acts_sf
            sf_address = base + Uint64(sf_offset) + ((Uint64(expert) * (k_size // 128) + kb) * self.rows + start + tid) * 4
            sf_src = cute.make_ptr(Uint8, sf_address, cute.AddressSpace.gmem, assumed_align=4)
            copy_async_4(slab + stage_base + self.sf_stage_offset + tid * 4, sf_src, sf_size)
        copy_commit()

    @cute.jit
    def _tile_sync(self, base: Uint64, peers: cute.Pointer, slab: cute.Pointer,
               expert: Uint32, ntile: Uint32, start: Uint32, valid: Uint32,
               weights: cute.Pointer, offsets: cute.Pointer, secondary: cute.Pointer,
               clamp: Float32, n: cutlass.Constexpr, l1: cutlass.Constexpr):
        k_size = self.hidden if l1 else self.intermediate
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, (tid // 32) % 4
        wg = tid // 128
        if tid == 0:
            cute.arch.mbarrier_init(cute.recast_ptr(slab + self.smem - 128, dtype=Uint64), 1)
            cute.arch.mbarrier_init(cute.recast_ptr(slab + self.smem - 120, dtype=Uint64), 1)
        cute.arch.sync_threads()
        cute.arch.mbarrier_init_fence()
        final = cute.make_rmem_tensor((2 * self.routed_n_factor, n // 2), Float32)
        final.fill(Float32(0))
        secondary_value = cute.make_tensor(secondary, cute.make_layout((self.local,)))[expert]
        self._stage(base, slab, expert, ntile, start, valid, Uint32(0), Uint32(0), weights, offsets, n, l1)
        for kb in cutlass.range(k_size // 128):
            stage = Uint32(kb % 2)
            if tid == 0:
                cute.arch.mbarrier_wait(cute.recast_ptr(slab + self.smem - 128 + stage * 8, dtype=Uint64), Uint32((kb // 2) % 2))
            copy_wait()
            cute.arch.sync_threads()
            tma_store_fence()
            if kb + 1 < k_size // 128:
                self._stage(base, slab, expert, ntile, start, valid, Uint32(kb + 1), stage ^ Uint32(1), weights, offsets, n, l1)
            scales = cute.make_rmem_tensor((n // 4,), Float32)
            for group in cutlass.range_constexpr(n // 8):
                token = Uint32(group * 8 + 2 * (lane % 4))
                raw_sf = load_scale_pair(slab + stage * self.stage_bytes + Uint32(self.sf_stage_offset) + token * 4)
                scale0 = raw_sf[0] * secondary_value
                scale1 = raw_sf[1] * secondary_value
                scales[group * 2], scales[group * 2 + 1] = scale0, scale1
            for h in cutlass.range_constexpr(2 * self.routed_n_factor):
                weight_half = Uint32(wg * 2 * self.routed_n_factor + h)
                row = Uint32(warp * 16 + lane // 4)
                word_ptr = slab + stage * self.stage_bytes + weight_half * 4096 + Uint32(warp * 1024 + lane * 16)
                scale_ptr = slab + stage * self.stage_bytes + Uint32(16384 * self.routed_n_factor) + weight_half * 256 + Uint32(warp * 64 + (lane // 4) * 8)
                frag = decode_fragment(word_ptr, scale_ptr)
                part = wgmma_rs_k128(frag, smem_descriptor(slab + stage * self.stage_bytes + self.routed_x_offset), n)
                for group in cutlass.range_constexpr(n // 8):
                    final[h, group * 4] = cute.math.fma(part[group * 4], scales[group * 2], final[h, group * 4])
                    final[h, group * 4 + 1] = cute.math.fma(part[group * 4 + 1], scales[group * 2 + 1], final[h, group * 4 + 1])
                    final[h, group * 4 + 2] = cute.math.fma(part[group * 4 + 2], scales[group * 2], final[h, group * 4 + 2])
                    final[h, group * 4 + 3] = cute.math.fma(part[group * 4 + 3], scales[group * 2 + 1], final[h, group * 4 + 3])
        cute.arch.sync_threads()
        for h in cutlass.range_constexpr(2 * self.routed_n_factor):
            output_half = Uint32(wg * 2 * self.routed_n_factor + h)
            for group in cutlass.range_constexpr(n // 8):
                token = Uint32(group * 8 + 2 * (lane % 4))
                row = Uint32(warp * 16 + lane // 4)
                skew = Uint32((token % 8) // 2 * 8)
                # L1 needs row XOR only; L2 also permutes vector chunks.
                if cutlass.const_expr(l1):
                    shared_cell(slab, (token * (256 * self.routed_n_factor) + ((output_half * 64 + row) ^ skew)) * 4, Float32)[0] = final[h, group * 4]
                    shared_cell(slab, ((token + 1) * (256 * self.routed_n_factor) + ((output_half * 64 + row) ^ skew)) * 4, Float32)[0] = final[h, group * 4 + 1]
                    shared_cell(slab, (token * (256 * self.routed_n_factor) + ((output_half * 64 + row + 8) ^ skew)) * 4, Float32)[0] = final[h, group * 4 + 2]
                    shared_cell(slab, ((token + 1) * (256 * self.routed_n_factor) + ((output_half * 64 + row + 8) ^ skew)) * 4, Float32)[0] = final[h, group * 4 + 3]
                else:
                    shared_cell(slab, (token * (256 * self.routed_n_factor) + ((output_half * 64 + row) ^ skew ^ (((output_half * 64 + row) & 32) >> 3))) * 4, Float32)[0] = final[h, group * 4]
                    shared_cell(slab, ((token + 1) * (256 * self.routed_n_factor) + ((output_half * 64 + row) ^ skew ^ (((output_half * 64 + row) & 32) >> 3))) * 4, Float32)[0] = final[h, group * 4 + 1]
                    shared_cell(slab, (token * (256 * self.routed_n_factor) + ((output_half * 64 + row + 8) ^ skew ^ (((output_half * 64 + row + 8) & 32) >> 3))) * 4, Float32)[0] = final[h, group * 4 + 2]
                    shared_cell(slab, ((token + 1) * (256 * self.routed_n_factor) + ((output_half * 64 + row + 8) ^ skew ^ (((output_half * 64 + row + 8) & 32) >> 3))) * 4, Float32)[0] = final[h, group * 4 + 3]
        cute.arch.sync_threads()
        if cutlass.const_expr(l1):
            for ep_token in cutlass.range(tid // 32, valid, 8):
                for sub in cutlass.range_constexpr(self.routed_n_factor):
                    values = cute.make_rmem_tensor((4,), Float32)
                    amax = Float32(0)
                    weight = cell(base, Uint64(self.off_route_weight) + (Uint64(expert) * self.rows + start + ep_token) * 4, Float32)[0]
                    skew = Uint32((ep_token % 8) // 2 * 8)
                    raw = load_shared_8(slab + ep_token * (1024 * self.routed_n_factor) + sub * 1024 + ((lane * 4) ^ skew) * 4, True)
                    for ep_j in cutlass.range_constexpr(4):
                        gate = cute.math.min(raw[ep_j], clamp)
                        up = cute.math.min(cute.math.max(raw[ep_j + 4], -clamp), clamp)
                        sigmoid = cute.math.rcp(Float32(1) + cute.math.exp(-gate, fastmath=self.fast_math))
                        values[ep_j] = gate * sigmoid * up * weight
                        amax = cute.math.max(amax, abs_f32(values[ep_j]))
                    for shift in cutlass.range_constexpr(5):
                        amax = cute.math.max(amax, cute.arch.shuffle_sync_bfly(amax, 16 >> shift))
                    scale = cute.math.max(amax, Float32(1e-10)) * Float32(1.0 / 448.0)
                    inverse = cute.math.rcp(scale)
                    if lane == 0:
                        activation_scale_out = cell(base, Uint64(self.off_l2_acts_sf) + ((Uint64(expert) * (self.intermediate // 128) + ntile * self.routed_n_factor + sub) * self.rows + start + ep_token) * 4, Float32)
                        activation_scale_out[0] = scale * Float32(64)
                    low = f32x2_to_e4m3x2_bits(values[0] * inverse, values[1] * inverse)
                    high = f32x2_to_e4m3x2_bits(values[2] * inverse, values[3] * inverse)
                    activation_out = cell(base, Uint64(self.off_l2_acts) + (Uint64(expert) * self.rows + start + ep_token) * self.intermediate + ntile * (128 * self.routed_n_factor) + sub * 128 + lane * 4, Uint32)
                    activation_out[0] = Uint32(low) | (Uint32(high) << 16)
        else:
            peer_table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
            for ep_j in cutlass.range(tid, valid * (32 * self.routed_n_factor), 256):
                ep_token, ep_col = ep_j // (32 * self.routed_n_factor), (ep_j % (32 * self.routed_n_factor)) * 8
                meta = Uint64(self.off_route_meta) + (Uint64(expert) * self.rows + start + ep_token) * 12
                source = cell(base, meta, Uint32)[0]
                source_token = cell(base, meta + 4, Uint32)[0]
                slot = cell(base, meta + 8, Uint32)[0]
                remote = Uint64(peer_table[source])
                skew = Uint32((ep_token % 8) // 2 * 8)
                # DeepGEMM-style column-bit swizzle: address each LDS128
                # independently; the logical eight values and STG128 stay intact.
                values_lo = load_shared_4(slab + ep_token * (1024 * self.routed_n_factor) + (ep_col ^ skew ^ ((ep_col & 32) >> 3)) * 4)
                values_hi = load_shared_4(slab + ep_token * (1024 * self.routed_n_factor) + ((ep_col + 4) ^ skew ^ (((ep_col + 4) & 32) >> 3)) * 4)
                values8 = (*values_lo, *values_hi)
                destination = remote + Uint64(self.off_combine) + ((Uint64(source_token) * self.topk + slot) * self.hidden + ntile * (256 * self.routed_n_factor) + ep_col) * 2
                store_bf16_8(destination, values8)
        cute.arch.sync_threads()

    @cute.jit
    def _stage_weights(self, slab: cute.Pointer, expert: Uint32, ntile: Uint32,
                        kb: Uint32, stage: Uint32, weights: cute.Pointer,
                        offsets: cute.Pointer, l1: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        if tid == (0 if self.max_m == 64 else 64):
            k_size = self.hidden if l1 else self.intermediate
            n_size = 2 * self.intermediate if l1 else self.hidden
            stage_base = stage * self.stage_bytes
            full = cute.recast_ptr(slab + self.full_offset + stage * 8, dtype=Uint64)
            cute.arch.mbarrier_arrive_and_expect_tx(full, 17408)
            index = (Uint64(expert) * (n_size // 256) + ntile) * (k_size // 128) + kb
            bulk_g2s_1d(slab + stage_base, weights + index * 16384, Uint32(16384), full)
            bulk_g2s_1d(slab + stage_base + 16384, offsets + index * 1024, Uint32(1024), full)

    @cute.jit
    def _stage_activation(self, base: Uint64, slab: cute.Pointer, expert: Uint32,
                           start: Uint32, valid: Uint32, kb: Uint32,
                           stage: Uint32, n: Uint32, l1: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        k_size = self.hidden if l1 else self.intermediate
        input_offset = self.off_l1_acts if l1 else self.off_l2_acts
        stage_base = stage * self.stage_bytes
        full = cute.recast_ptr(slab + self.full_offset + stage * 8, dtype=Uint64)
        for j in cutlass.range(tid, n * 8, 128 if self.max_m == 64 else 64):
            row, k = Uint32(j // 8), Uint32((j % 8) * 16)
            size = Uint32(0)
            if row < valid:
                size = Uint32(16)
            address = base + Uint64(input_offset) + ((Uint64(expert) * self.rows + start + row) * k_size + kb * 128 + k)
            src = cute.make_ptr(Uint8, address, cute.AddressSpace.gmem, assumed_align=16)
            copy_async_16(slab + stage_base + 17408 + canonical_offset(row, k), src, size)
        if tid < n:
            sf_size = Uint32(0)
            if tid < valid:
                sf_size = Uint32(4)
            sf_offset = self.off_l1_acts_sf if l1 else self.off_l2_acts_sf
            sf_address = base + Uint64(sf_offset) + ((Uint64(expert) * (k_size // 128) + kb) * self.rows + start + tid) * 4
            sf_src = cute.make_ptr(Uint8, sf_address, cute.AddressSpace.gmem, assumed_align=4)
            copy_async_4(slab + stage_base + self.sf_stage_offset + tid * 4, sf_src, sf_size)
        copy_commit()
        copy_arrive(full)

    @cute.jit
    def _bucket_tile(self, base: Uint64, peers: cute.Pointer, slab: cute.Pointer,
                      expert: Uint32, ntile: Uint32, start: Uint32, valid: Uint32,
                      weights: cute.Pointer, offsets: cute.Pointer, secondary: cute.Pointer,
                      clamp: Float32, l1: cutlass.Constexpr):
        if cutlass.const_expr(self.max_m == 8):
            self._tile_sync(base, peers, slab, expert, ntile, start, valid,
                       weights, offsets, secondary, clamp, 8, l1)
        else:
            if valid <= 8:
                self._tile_sync(base, peers, slab, expert, ntile, start, valid,
                           weights, offsets, secondary, clamp, 8, l1)
            else:
                if cutlass.const_expr(self.max_m == 16):
                    self._tile_sync(base, peers, slab, expert, ntile, start, valid,
                               weights, offsets, secondary, clamp, 16, l1)
                else:
                    if valid <= 16:
                        self._tile_sync(base, peers, slab, expert, ntile, start, valid,
                                   weights, offsets, secondary, clamp, 16, l1)
                    elif valid <= 32:
                        self._tile_sync(base, peers, slab, expert, ntile, start, valid,
                                   weights, offsets, secondary, clamp, 32, l1)
                    else:
                        self._tile_sync(base, peers, slab, expert, ntile, start, valid,
                                   weights, offsets, secondary, clamp, 64, l1)

    @cute.jit
    def _claim_stream_command(self, base: Uint64, command: cute.Tensor,
                               epoch: Uint32, task_iter: Uint32, l1_exhausted: Boolean):
        tid, _, _ = cute.arch.thread_idx()
        if tid < 32:
            lane = Uint32(tid)
            cta = Uint32(cute.arch.block_idx()[0])
            head = self._field(base, 'header', Uint32)
            l1_ready = self._field(base, 'active_ready', Uint32)
            l2_ready = self._field(base, 'stream_l2_ready', Uint32)
            l1_next = self._field(base, 'stream_l1_next', Uint32)
            l2_next = self._field(base, 'stream_l2_next', Uint32)
            n1, n2 = Uint32(self.l1_tiles), Uint32(self.l2_tiles)
            phase, batch, ntile = Uint32(0), Uint32(0), Uint32(0)
            drained = Uint32(0)
            logged_empty = False
            while phase == Uint32(0) and drained == Uint32(0):
                count = Uint32(0)
                closed_epoch = Uint32(0)
                if lane == 0:
                    # Acquire closure before taking the final batch count.
                    closed_epoch = ld_acquire_gpu_u32(head + 9)
                    closed = closed_epoch == epoch
                    count = ld_acquire_gpu_u32(head + 7)
                    if closed and ld_acquire_gpu_u32(head + 10) == count:
                        drained = Uint32(1)
                count = cute.arch.shuffle_sync(count, 0)
                drained = cute.arch.shuffle_sync(drained, 0)
                # Once dispatch closes, all batches are published. Claim their
                # outstanding L1 tiles before spending another wave on ready L2.
                # This changes ticket priority only: L2 still runs as soon as
                # the L1 tickets have owners, while their MMAs are in flight.
                l1_only = False
                if cutlass.const_expr(self.tail_l1_priority):
                    l1_only = cute.arch.shuffle_sync(closed_epoch, 0) == epoch and not l1_exhausted
                first = (cta + task_iter) % cute.math.max(count, Uint32(1))
                scanned = Uint32(0)
                saw_work = False
                while scanned < count and phase == Uint32(0) and drained == Uint32(0):
                    offset = scanned + lane
                    candidate = first + offset
                    if candidate >= count:
                        candidate -= count
                    kind = Uint32(0)
                    if offset < count:
                        if ld_acquire_gpu_u32(l1_ready + candidate) == epoch:
                            if ld_acquire_gpu_u32(l1_next + candidate) < n1:
                                kind = Uint32(1)
                            elif not l1_only:
                                if ld_acquire_gpu_u32(l2_ready + candidate) == epoch:
                                    if ld_acquire_gpu_u32(l2_next + candidate) < n2:
                                        kind = Uint32(2)
                    mask = Uint32(cute.arch.vote_ballot_sync(kind != Uint32(0)))
                    if mask != Uint32(0):
                        saw_work = True
                    while mask != Uint32(0) and phase == Uint32(0):
                        owner = warp_first_set_bit(mask)
                        selected = cute.arch.shuffle_sync(kind, owner)
                        slot = cute.arch.shuffle_sync(candidate, owner)
                        ticket = Uint32(0)
                        if lane == owner:
                            if kind == Uint32(1):
                                ticket = atom_add_u32(l1_next + candidate, Uint32(1))
                            else:
                                ticket = atom_add_u32(l2_next + candidate, Uint32(1))
                        ticket = cute.arch.shuffle_sync(ticket, owner)
                        limit = n1 if selected == Uint32(1) else n2
                        if ticket < limit:
                            phase, batch, ntile = selected, slot, ticket
                        # A racing CTA can exhaust this batch. Try the other
                        # candidates from this ballot before scanning again.
                        mask = mask & (mask - Uint32(1))
                    scanned += Uint32(32)
                    if cutlass.const_expr(self.tail_l1_priority):
                        if l1_only and scanned >= count and phase == Uint32(0):
                            # No new L1 batch can appear after closure. Each
                            # producer pays for this final empty pass only once.
                            l1_exhausted = True
                            l1_only = False
                            scanned = Uint32(0)
                if cutlass.const_expr(self.fine_trace):
                    if lane == 0 and not logged_empty and not saw_work and drained == Uint32(0):
                        self._fine_emit(base, epoch, 16, cta, count, Uint32(0), Uint32(0))
                        logged_empty = True
            # Transfer the scanning lanes' readiness acquires to the command
            # writer. The loader group synchronizes again before using it.
            cute.arch.sync_warp()
            if lane == 0:
                command[0] = phase
                if phase != Uint32(0):
                    if cutlass.const_expr(self.step_profile):
                        if phase == Uint32(1) and task_iter == Uint32(0):
                            self._pull_tl_min(base, epoch, 15)
                    command[1] = self._field(base, 'active_expert', Uint32)[batch]
                    command[2] = ntile
                    command[3] = self._field(base, 'active_mb', Uint32)[batch]
                    command[4] = batch
                    if phase == Uint32(2) and ntile == n2 - Uint32(1):
                        # Each batch reaches its last valid L2 ticket once.
                        atom_acq_rel_add_u32(head + 10, Uint32(1))
                    if cutlass.const_expr(self.fine_trace):
                        self._fine_emit(base, epoch, 17, cta, phase, batch, ntile)

        return l1_exhausted

    @cute.jit
    def _release_stream_l2(self, base: Uint64, epoch: Uint32, batch: Uint32,
                            expert: Uint32, start: Uint32, valid: Uint32):
        # Acquire/release RMWs collect the stores of every L1 N tile of this
        # M block. The final tile publishes the entire batch of L2 N tiles.
        done = self._field(base, 'stream_l1_done', Uint32)
        arrived = atom_acq_rel_add_u32(done + batch, Uint32(1))
        if arrived == Uint32(self.l1_tiles - 1):
            if cutlass.const_expr(self.fine_trace):
                self._fine(base, epoch, 15, expert, expert,
                           start // Uint32(self.max_m), valid, batch)
            st_release_u32(self._field(base, 'stream_l2_ready', Uint32) + batch, epoch, False)

    @cute.jit
    def _claim_command(self, base: Uint64, command: cute.Tensor,
                         epoch: Uint32, is_l1: Boolean, first_claim: Boolean,
                         late: cutlass.Constexpr = False):
        tid, _, _ = cute.arch.thread_idx()
        _blk, _, _ = cute.arch.block_idx()
        head = self._field(base, 'header', Uint32)
        # [ECO-FINE] Layer id for this poll. `header[0]` is NOT updated by a
        # resident consumer CTA (it read it once at kernel entry), which is
        # exactly why the first attempt mixed 8+ layers into one "epoch".
        # `eco_tl_step` is published by dispatch at the start of every call,
        # so it always names the layer whose work is being published now.
        active_ptr = self._field(base, 'active_ready', Uint32)
        expert_ptr = self._field(base, 'expert_ready', Uint32)
        l1_ptr = self._field(base, 'l1_done', Uint32)
        # [ECO-FINE] `fine_lay` / `fine_epx` only exist when the layout was
        # built with `GC_MOE_FINE_TRACE=1`, so the pointers must be taken under
        # the same compile-time guard as their uses. Taking them
        # unconditionally raised `no attribute 'off_fine_lay'` on every run
        # that did not enable the fine trace.
        if cutlass.const_expr(self.fine_trace):
            lay_ptr = self._field(base, 'fine_lay', Uint32)
            epx_ptr = self._field(base, 'fine_epx', Uint32)
        if tid == 0:
            task, active_slot, ntile = Uint32(0), Uint32(0), Uint32(0)
            if is_l1:
                task = claim_sm90_task(head + 3)
                active_slot, ntile = task // Uint32(self.intermediate // (128 * self.routed_n_factor)), task % Uint32(self.intermediate // (128 * self.routed_n_factor))
            else:
                task = claim_sm90_task(head + 10)
                active_slot, ntile = task // Uint32(self.hidden // (256 * self.routed_n_factor)), task % Uint32(self.hidden // (256 * self.routed_n_factor))
            # [MB-CLAIM] Which M block of this tile THIS CTA owns. The producer
            # loads exactly that one block and then claims again. 0xFFFFFFFF
            # means "this tile is fully claimed, go get another tile".
            mblk = Uint32(0xFFFFFFFF)
            if cutlass.const_expr(self.eco_trace and self.eco):
                # slot 10 (min) = role-2 first polls for work
                # (SM100 calls this "counts seen"; here the equivalent is the
                #  first look at the dispatch's publication counters)
                self._eco_trace(base, 10, 1)
            active_count = ld_acquire_gpu_u32(head + 7)
            if is_l1:
                dispatch_done = ld_acquire_gpu_u32(head + 9)
                if cutlass.const_expr(self.eco_trace and self.eco):
                    # slot 11 (min) = first time a role-2 CTA blocks on a
                    # producer counter (the SM90 analogue of "wait for plan")
                    self._eco_trace(base, 11, 1)
                if active_slot >= active_count:
                    # [ECO-TRACE] slot 16 = FIRST consumer spin of THIS call:
                    # the earliest moment a role-2 CTA finds no published work.
                    # A resident role-2 CTA starts spinning for the NEXT call
                    # while the previous one is still finishing, so the mark
                    # must be gated on this call's epoch -- otherwise the row
                    # records a timestamp from the previous call (measured:
                    # 31 ms "starvation" on ranks 1-7).
                    self._eco_tl_mark_epoch(base, epoch, 6, 16)
                # [ECO-FINE] type 4 = this consumer CTA is about to spin
                # because nothing is published yet. a0 = is_l1,
                # a1 = active_slot it asked for, a2 = active_count seen.
                # type 5 (below) is the moment it actually got work, so
                # 5 - 4 is the starvation of this CTA for this round.
                if cutlass.const_expr(self.fine_trace):
                    if tid == 0:
                        if active_slot >= active_count:
                            self._fine_spin(base, epoch, Uint32(_blk), Uint32(1),
                                            active_slot, active_count)
                if cutlass.const_expr(late):
                    # [SM-REUSE] Role 6 starts AFTER dispatch published
                    # `header[9]`, so the normal exit condition
                    # (`dispatch_done != epoch`) is already false: role 6 used
                    # to quit at the first out-of-range task and stopped at
                    # ~850 us while role 2 kept claiming until ~1100 us
                    # (measured at BS=256: 72 of 1748 blocks).
                    #
                    # Instead spin on the CALL's lifetime: `header[0] == epoch`
                    # stays true until combine bumps it, so role 6 keeps trying
                    # to claim for as long as the layer is running.  Repeated
                    # claims that find nothing are cheap (one atomic + one
                    # acquire load) and the loop exits the moment the call
                    # closes.
                    while active_slot >= active_count and \
                            ld_acquire_gpu_u32(head) == epoch:
                        active_count = ld_acquire_gpu_u32(head + 7)
                else:
                    while active_slot >= active_count and dispatch_done != epoch:
                        active_count = ld_acquire_gpu_u32(head + 7)
                        dispatch_done = ld_acquire_gpu_u32(head + 9)
                if cutlass.const_expr(self.eco_trace and self.eco):
                    # slot 12 (max) = last CTA that got work
                    self._eco_trace(base, 12, 2)
                active_count = ld_acquire_gpu_u32(head + 7)
            command[0] = Uint32(0)
            if active_slot < active_count:
                if cutlass.const_expr(self.fine_trace):
                    if tid == 0:
                        _exp5 = cell(base, Uint64(self.off_active_expert) + Uint64(active_slot) * 4, Uint32)[0]
                        self._fine_spin(base, epoch, Uint32(_blk), Uint32(0),
                                        active_slot, _exp5)
                wait_epoch(active_ptr + active_slot, epoch, False)
                # [ECO-TRACE] slot 19 = a role-2 CTA got its first SLOT
                # (active_ready seen). Compare with 15: 19-15 is how long the
                # consumer actually blocked before it could start.
                self._eco_tl_mark_epoch(base, epoch, 10, 19)
                expert = cell(base, Uint64(self.off_active_expert) + Uint64(active_slot) * 4, Uint32)[0]
                wait_epoch(expert_ptr + expert, epoch, False)
                # [MB-CLAIM] With the switch ON the ticket already names ONE
                # M block (dispatch publishes one active entry per
                # (expert, ntile, mblock)); with it OFF the ticket covers the
                # whole tile and the producer walks every block, exactly as
                # before the change.
                if cutlass.const_expr(self.mb_claim):
                    mblk = Uint32(cell(base, Uint64(self.off_active_mb) + Uint64(active_slot) * 4, Uint32)[0])
                else:
                    mblk = Uint32(0xFFFFFFFF)
                # [ECO-TRACE] slot 20 = data for that expert is readable, i.e.
                # the first GEMM can start.
                self._eco_tl_mark_epoch(base, epoch, 11, 20)
                if not is_l1:
                    required = Uint32(self.intermediate // 128)
                    if cutlass.const_expr(self.mb_claim):
                        owned = self._field(base, 'expert_count', Uint32)[expert]
                        required *= (owned + Uint32(self.max_m - 1)) // Uint32(self.max_m)
                    wait_count(l1_ptr + expert, required)
                # [ECO-FINE] The layer that OWNS this task: read the epoch
                # that dispatch actually published for this expert, not the
                # stale entry-time `header[0]` a resident CTA holds. Stored per
                # active_slot so `_consume_tasks` can tag its M-block records.
                if cutlass.const_expr(self.fine_trace):
                    if tid == 0:
                        lay_ptr[active_slot] = Uint32(ld_acquire_gpu_u32(expert_ptr + expert))
                        # also publish per-expert: `_consume_tasks` only sees
                        # the expert id from the task record.
                        epx_ptr[expert] = Uint32(ld_acquire_gpu_u32(expert_ptr + expert))
                # [MB-CLAIM] The sentinel only means "no work" when the
                # per-block switch is ON. With it OFF, `mblk` is ALWAYS the
                # sentinel (dispatch publishes one ticket per tile), and
                # clearing command[0] here would make the producer skip its
                # whole L1 pass -> the consumer spins forever in
                # `wait_count(l1_done)` (observed: 8 ranks pinned at 39.9/52.5 GB,
                # 0% GPU, 5+ min).
                if cutlass.const_expr(self.mb_claim):
                    if mblk == Uint32(0xFFFFFFFF):
                        command[0] = Uint32(0)
                    else:
                        command[0] = Uint32(1)
                        command[1] = Uint32(expert)
                        command[2] = Uint32(ntile)
                        command[3] = Uint32(mblk)
                else:
                    command[0] = Uint32(1)
                    command[1] = Uint32(expert)
                    command[2] = Uint32(ntile)
                    command[3] = Uint32(0)

                if cutlass.const_expr(self.step_profile and self.role == 2):
                    if is_l1 and first_claim and command[0] != Uint32(0):
                        # The CTA owns a valid ticket and the expert's input is
                        # published. This precedes task handoff and tile math.
                        self._pull_tl_min(base, epoch, 15)

    @cute.jit
    def _publish_task(self, slab: cute.Pointer, task_iter: Uint32,
                       phase: Uint32, expert: Uint32, ntile: Uint32,
                       start: Uint32, valid: Uint32, last: Uint32):
        tid, _, _ = cute.arch.thread_idx()
        slot = task_iter % 2
        if tid == 0 and task_iter >= 2:
            cute.arch.mbarrier_wait(cute.recast_ptr(slab + self.task_empty_offset + slot * 8, dtype=Uint64), Uint32((task_iter // 2 - 1) % 2))
        sync_loader()
        if tid == 0:
            record = slab + self.task_record_offset + slot * 32
            shared_cell(record, Uint32(0), Uint32)[0] = phase
            shared_cell(record, Uint32(4), Uint32)[0] = expert
            shared_cell(record, Uint32(8), Uint32)[0] = ntile
            shared_cell(record, Uint32(12), Uint32)[0] = start
            shared_cell(record, Uint32(16), Uint32)[0] = valid
            shared_cell(record, Uint32(20), Uint32)[0] = last
            cute.arch.mbarrier_arrive(cute.recast_ptr(slab + self.task_full_offset + slot * 8, dtype=Uint64))
        sync_loader()

    @cute.jit
    def _load_persistent_tile(self, base: Uint64, slab: cute.Pointer,
                               data_iter: Uint32, expert: Uint32, ntile: Uint32,
                               start: Uint32, valid: Uint32, weights: cute.Pointer,
                               offsets: cute.Pointer, l1: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        k_size = self.hidden if l1 else self.intermediate
        load_m = Uint32(64)
        if valid <= 8:
            load_m = Uint32(8)
        elif valid <= 16:
            load_m = Uint32(16)
        elif valid <= 32:
            load_m = Uint32(32)
        elif valid <= 40:
            load_m = Uint32(40)
        elif valid <= 48:
            load_m = Uint32(48)
        if cutlass.const_expr(self.max_m == 64):
            for kb in cutlass.range(k_size // 128):
                iteration = data_iter + Uint32(kb)
                stage = iteration % self.stages
                if tid == 0 and iteration >= self.stages:
                    cute.arch.mbarrier_wait(cute.recast_ptr(slab + self.empty_offset + stage * 8, dtype=Uint64), Uint32((iteration // self.stages - 1) % 2))
                sync_loader()
                self._stage_weights(slab, expert, ntile, Uint32(kb), stage, weights, offsets, l1)
                self._stage_activation(base, slab, expert, start, valid, Uint32(kb), stage, load_m, l1)
        else:
            if tid < 64:
                for kb in cutlass.range(k_size // 128):
                    iteration = data_iter + Uint32(kb)
                    stage = iteration % self.stages
                    if tid == 0 and iteration >= self.stages:
                        cute.arch.mbarrier_wait(cute.recast_ptr(slab + self.empty_offset + stage * 8, dtype=Uint64), Uint32((iteration // self.stages - 1) % 2))
                    sync_activation()
                    self._stage_activation(base, slab, expert, start, valid, Uint32(kb), stage, load_m, l1)
            else:
                for weight_kb in cutlass.range(k_size // 128):
                    weight_iter = data_iter + Uint32(weight_kb)
                    weight_stage = weight_iter % self.stages
                    if tid == 64 and weight_iter >= self.stages:
                        cute.arch.mbarrier_wait(cute.recast_ptr(slab + self.empty_offset + weight_stage * 8, dtype=Uint64), Uint32((weight_iter // self.stages - 1) % 2))
                    sync_weight()
                    self._stage_weights(slab, expert, ntile, Uint32(weight_kb), weight_stage, weights, offsets, l1)
        sync_loader()
        return data_iter + Uint32(k_size // 128)

    @cute.jit
    def _produce_tasks(self, base: Uint64, slab: cute.Pointer, epoch: Uint32,
                        w1: cute.Pointer, s1: cute.Pointer,
                        w2: cute.Pointer, s2: cute.Pointer,
                        late: cutlass.Constexpr, stream: cutlass.Constexpr):
        # Streaming adds the batch index used to release the corresponding L2.
        # [DSL-LAYOUT] Always 5 words. The streaming branch indexes command[4];
        # a 4-word layout built under GC_MOE_SM90_STREAM_M_BLOCKS=0 makes the
        # DSL fail to fold that index and it surfaces as
        # TYPE_DYNAMIC_EXPR_UNSUPPORTED much later in the kernel. The extra word
        # is unused by the baseline path.
        command_words = 5
        command = cute.make_tensor(
            cute.recast_ptr(slab + self.command_offset, dtype=Uint32),
            cute.make_layout((command_words,)))
        is_l1, running = True, True
        l1_exhausted = Boolean(False)
        task_iter, data_iter = Uint32(0), Uint32(0)
        while running:
            if cutlass.const_expr(stream):
                l1_exhausted = self._claim_stream_command(base, command, epoch, task_iter, l1_exhausted)
            else:
                self._claim_command(base, command, epoch, is_l1, task_iter == Uint32(0), late)
            sync_loader()
            if command[0] == 0:
                if cutlass.const_expr(stream):
                    running = False
                else:
                    if is_l1:
                        is_l1 = False
                    else:
                        running = False
                if not running:
                    # [ECO-MEAS] slot 13 (max) = role-2 leaves its loop.
                    if cutlass.const_expr(self.eco_trace and self.eco):
                        if cute.arch.thread_idx()[0] == 0:
                            self._eco_trace(base, 13, 2)
            else:
                if cutlass.const_expr(stream):
                    is_l1 = command[0] == Uint32(1)
                expert = Uint32(command[1])
                ntile = Uint32(command[2])
                if cutlass.const_expr(stream and self.single_push):
                    count = Uint32(command[3]) * self.max_m + self._field(base, 'batch_valid', Uint32)[command[4]]
                else:
                    count = cell(base, Uint64(self.off_expert_count) + Uint64(expert) * 4, Uint32)[0]
                if cutlass.const_expr(self.mb_claim):
                    # [MB-CLAIM] This CTA owns exactly ONE M block: load it and
                    # claim again, so a tile's extra blocks go to other CTAs.
                    start = Uint32(command[3]) * Uint32(self.max_m)
                    valid = cute.math.min(Uint32(self.max_m), count - start)
                    last = Uint32(0)
                    if cutlass.const_expr(stream):
                        last = Uint32(command[4])
                    else:
                        # Each (M, N) ticket can finish independently.
                        last = Uint32(1)
                    if cutlass.const_expr(self.block_ready):
                        rows_needed = start + valid
                        br = self._field(base, 'l1_block_ready', Uint32) + expert
                        while ld_acquire_gpu_u32(br) < rows_needed:
                            pass
                    phase = Uint32(1 if is_l1 else 2)
                    self._publish_task(slab, task_iter, phase, expert, ntile,
                                       start, valid, last)
                    task_iter += Uint32(1)
                    if is_l1:
                        data_iter = self._load_persistent_tile(base, slab, data_iter,
                                      expert, ntile, start, valid, w1, s1, True)
                    else:
                        data_iter = self._load_persistent_tile(base, slab, data_iter,
                                      expert, ntile, start, valid, w2, s2, False)
                else:
                    # historical: walk every M block of this tile in one claim
                    for start in cutlass.range(0, count, self.max_m):
                        valid = cute.math.min(Uint32(self.max_m), count - Uint32(start))
                        last = Uint32(0)
                        if Uint32(start) + valid == count:
                            last = Uint32(1)
                        if cutlass.const_expr(self.block_ready):
                            rows_needed = Uint32(start) + valid
                            br = self._field(base, 'l1_block_ready', Uint32) + expert
                            while ld_acquire_gpu_u32(br) < rows_needed:
                                pass
                        phase = Uint32(1 if is_l1 else 2)
                        self._publish_task(slab, task_iter, phase, expert, ntile,
                                           Uint32(start), valid, last)
                        task_iter += Uint32(1)
                        if is_l1:
                            data_iter = self._load_persistent_tile(base, slab, data_iter,
                                          expert, ntile, Uint32(start), valid, w1, s1, True)
                        else:
                            data_iter = self._load_persistent_tile(base, slab, data_iter,
                                          expert, ntile, Uint32(start), valid, w2, s2, False)
        self._publish_task(slab, task_iter, Uint32(0), Uint32(0), Uint32(0),
                           Uint32(0), Uint32(0), Uint32(0))

    @cute.jit
    def _math_persistent_tile(self, base: Uint64, peers: cute.Pointer, slab: cute.Pointer,
                               data_iter: Uint32, expert: Uint32, ntile: Uint32,
                               start: Uint32, valid: Uint32, secondary: cute.Pointer,
                               clamp: Float32, n: cutlass.Constexpr, l1: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        k_size = self.hidden if l1 else self.intermediate
        epi_slab = slab + (self.full_offset + 1024)
        math_tid = tid - 128
        # [ABSTRACE] this CTA's id, used by the combine-push records (type 8/9)
        _blk_id = Uint32(cute.arch.block_idx()[0])
        lane, warp = math_tid % 32, (math_tid // 32) % 4
        wg = math_tid // 128
        final = cute.make_rmem_tensor((2, n // 2), Float32)
        final.fill(Float32(0))
        secondary_value = cute.make_tensor(secondary, cute.make_layout((self.local,)))[expert]
        row = Uint32(warp * 16 + lane // 4)
        first_stage = Uint32(data_iter % self.stages)
        if lane == 0:
            cute.arch.mbarrier_wait(cute.recast_ptr(slab + self.full_offset + first_stage * 8, dtype=Uint64), Uint32((data_iter // self.stages) % 2))
        cute.arch.sync_warp()
        tma_store_fence()
        initial_word = slab + first_stage * self.stage_bytes + Uint32(wg * 8192 + warp * 1024 + lane * 16)
        initial_scale = slab + first_stage * self.stage_bytes + Uint32(16384 + wg * 512 + warp * 64 + (lane // 4) * 8)
        frag0 = decode_fragment(initial_word, initial_scale)
        for kb in cutlass.range(k_size // 128):
            iteration = data_iter + Uint32(kb)
            stage = Uint32(iteration % self.stages)
            descriptor = smem_descriptor(slab + stage * self.stage_bytes + 17408)
            raw0 = wgmma_rs_issue(frag0, descriptor, n)
            word_ptr = slab + stage * self.stage_bytes + Uint32(wg * 8192 + warp * 1024 + lane * 16)
            scale_ptr = slab + stage * self.stage_bytes + Uint32(16384 + wg * 512 + warp * 64 + (lane // 4) * 8)
            frag1 = decode_fragment(word_ptr + 4096, scale_ptr + 256)
            scales = cute.make_rmem_tensor((n // 4,), Float32)
            for group in cutlass.range_constexpr(n // 8):
                token = Uint32(group * 8 + 2 * (lane % 4))
                raw_sf = load_scale_pair(slab + stage * self.stage_bytes + Uint32(self.sf_stage_offset) + token * 4)
                scale0 = raw_sf[0] * secondary_value
                scale1 = raw_sf[1] * secondary_value
                scales[group * 2], scales[group * 2 + 1] = scale0, scale1
            part0 = wgmma_rs_wait(raw0)
            for group in cutlass.range_constexpr(n // 8):
                final[0, group * 4] = cute.math.fma(part0[group * 4], scales[group * 2], final[0, group * 4])
                final[0, group * 4 + 1] = cute.math.fma(part0[group * 4 + 1], scales[group * 2 + 1], final[0, group * 4 + 1])
                final[0, group * 4 + 2] = cute.math.fma(part0[group * 4 + 2], scales[group * 2], final[0, group * 4 + 2])
                final[0, group * 4 + 3] = cute.math.fma(part0[group * 4 + 3], scales[group * 2 + 1], final[0, group * 4 + 3])
            raw1 = wgmma_rs_issue(frag1, descriptor, n)
            if kb + 1 < k_size // 128:
                next_stage = Uint32((iteration + 1) % self.stages)
                if lane == 0:
                    cute.arch.mbarrier_wait(cute.recast_ptr(slab + self.full_offset + next_stage * 8, dtype=Uint64), Uint32(((iteration + 1) // self.stages) % 2))
                cute.arch.sync_warp()
                tma_store_fence()
                next_word = slab + next_stage * self.stage_bytes + Uint32(wg * 8192 + warp * 1024 + lane * 16)
                next_scale = slab + next_stage * self.stage_bytes + Uint32(16384 + wg * 512 + warp * 64 + (lane // 4) * 8)
                frag0 = decode_fragment(next_word, next_scale)
            part1 = wgmma_rs_wait(raw1)
            for group in cutlass.range_constexpr(n // 8):
                final[1, group * 4] = cute.math.fma(part1[group * 4], scales[group * 2], final[1, group * 4])
                final[1, group * 4 + 1] = cute.math.fma(part1[group * 4 + 1], scales[group * 2 + 1], final[1, group * 4 + 1])
                final[1, group * 4 + 2] = cute.math.fma(part1[group * 4 + 2], scales[group * 2], final[1, group * 4 + 2])
                final[1, group * 4 + 3] = cute.math.fma(part1[group * 4 + 3], scales[group * 2 + 1], final[1, group * 4 + 3])
            tma_store_fence()
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(cute.recast_ptr(slab + self.empty_offset + stage * 8, dtype=Uint64))
        sync_math()
        for h in cutlass.range_constexpr(2):
            output_half = Uint32(wg * 2 + h)
            for group in cutlass.range_constexpr(n // 8):
                token = Uint32(group * 8 + 2 * (lane % 4))
                row = Uint32(warp * 16 + lane // 4)
                # XOR token-pair bits into columns, as in swizzled staging.
                skew = Uint32((token % 8) // 2 * 8)
                # L1 needs row XOR only; L2 also permutes vector chunks.
                if cutlass.const_expr(l1):
                    shared_cell(epi_slab, (token * 256 + ((output_half * 64 + row) ^ skew)) * 4, Float32)[0] = final[h, group * 4]
                    shared_cell(epi_slab, ((token + 1) * 256 + ((output_half * 64 + row) ^ skew)) * 4, Float32)[0] = final[h, group * 4 + 1]
                    shared_cell(epi_slab, (token * 256 + ((output_half * 64 + row + 8) ^ skew)) * 4, Float32)[0] = final[h, group * 4 + 2]
                    shared_cell(epi_slab, ((token + 1) * 256 + ((output_half * 64 + row + 8) ^ skew)) * 4, Float32)[0] = final[h, group * 4 + 3]
                else:
                    shared_cell(epi_slab, (token * 256 + ((output_half * 64 + row) ^ skew ^ (((output_half * 64 + row) & 32) >> 3))) * 4, Float32)[0] = final[h, group * 4]
                    shared_cell(epi_slab, ((token + 1) * 256 + ((output_half * 64 + row) ^ skew ^ (((output_half * 64 + row) & 32) >> 3))) * 4, Float32)[0] = final[h, group * 4 + 1]
                    shared_cell(epi_slab, (token * 256 + ((output_half * 64 + row + 8) ^ skew ^ (((output_half * 64 + row + 8) & 32) >> 3))) * 4, Float32)[0] = final[h, group * 4 + 2]
                    shared_cell(epi_slab, ((token + 1) * 256 + ((output_half * 64 + row + 8) ^ skew ^ (((output_half * 64 + row + 8) & 32) >> 3))) * 4, Float32)[0] = final[h, group * 4 + 3]
        sync_math()
        if cutlass.const_expr(l1):
            for ep_token in cutlass.range(math_tid // 32, valid, 8):
                values = cute.make_rmem_tensor((4,), Float32)
                amax = Float32(0)
                weight = cell(base, Uint64(self.off_route_weight) + (Uint64(expert) * self.rows + start + ep_token) * 4, Float32)[0]
                skew = Uint32((ep_token % 8) // 2 * 8)
                raw = load_shared_8(epi_slab + ep_token * 1024 + ((lane * 4) ^ skew) * 4, True)
                for ep_j in cutlass.range_constexpr(4):
                    gate = cute.math.min(raw[ep_j], clamp)
                    up = cute.math.min(cute.math.max(raw[ep_j + 4], -clamp), clamp)
                    sigmoid = cute.math.rcp(Float32(1) + cute.math.exp(-gate, fastmath=self.fast_math))
                    values[ep_j] = gate * sigmoid * up * weight
                    amax = cute.math.max(amax, abs_f32(values[ep_j]))
                for shift in cutlass.range_constexpr(5):
                    amax = cute.math.max(amax, cute.arch.shuffle_sync_bfly(amax, 16 >> shift))
                scale = cute.math.max(amax, Float32(1e-10)) * Float32(1.0 / 448.0)
                inverse = cute.math.rcp(scale)
                if lane == 0:
                    activation_scale_out = cell(base, Uint64(self.off_l2_acts_sf) + ((Uint64(expert) * (self.intermediate // 128) + ntile) * self.rows + start + ep_token) * 4, Float32)
                    activation_scale_out[0] = scale * Float32(64)
                low = f32x2_to_e4m3x2_bits(values[0] * inverse, values[1] * inverse)
                high = f32x2_to_e4m3x2_bits(values[2] * inverse, values[3] * inverse)
                activation_out = cell(base, Uint64(self.off_l2_acts) + (Uint64(expert) * self.rows + start + ep_token) * self.intermediate + ntile * 128 + lane * 4, Uint32)
                activation_out[0] = Uint32(low) | (Uint32(high) << 16)
        else:
            # [ABSTRACE] type 8/9 = this CTA begins / ends pushing one M block's
            # combine output to the owning ranks (the green bars). One writer
            # (math_tid == 0, i.e. tid 128) brackets the whole push loop, so
            # the pair measures the push itself, not the GEMM before it.
            if cutlass.const_expr(self.fine_trace):
                if math_tid == Uint32(0):
                    self._fine(base, Uint32(self._field(base, 'fine_epx', Uint32)[expert]),
                               8, _blk_id, expert, start, valid, ntile,
                               Uint32(2), use_step=True)
            peer_table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
            for ep_j in cutlass.range(math_tid, valid * 32, 256):
                ep_token, ep_col = ep_j // 32, (ep_j % 32) * 8
                meta = Uint64(self.off_route_meta) + (Uint64(expert) * self.rows + start + ep_token) * 12
                source = cell(base, meta, Uint32)[0]
                source_token = cell(base, meta + 4, Uint32)[0]
                slot = cell(base, meta + 8, Uint32)[0]
                remote = Uint64(peer_table[source])
                skew = Uint32((ep_token % 8) // 2 * 8)
                # DeepGEMM-style column-bit swizzle: address each LDS128
                # independently; the logical eight values and STG128 stay intact.
                values_lo = load_shared_4(epi_slab + ep_token * 1024 + (ep_col ^ skew ^ ((ep_col & 32) >> 3)) * 4)
                values_hi = load_shared_4(epi_slab + ep_token * 1024 + ((ep_col + 4) ^ skew ^ (((ep_col + 4) & 32) >> 3)) * 4)
                values8 = (*values_lo, *values_hi)
                destination = remote + Uint64(self.off_combine) + ((Uint64(source_token) * self.topk + slot) * self.hidden + ntile * 256 + ep_col) * 2
                store_bf16_8(destination, values8)
            if cutlass.const_expr(self.fine_trace):
                if math_tid == Uint32(0):
                    self._fine(base, Uint32(self._field(base, 'fine_epx', Uint32)[expert]),
                               9, _blk_id, expert, start, valid, ntile,
                               Uint32(2), use_step=True)
        sync_math()
        return data_iter + Uint32(k_size // 128)

    @cute.jit
    def _remember_placement_load(self, base: Uint64, epoch: Uint32, expert: Uint32, count: Uint32):
        if cutlass.const_expr(self.eplb_window > 0):
            offset = (epoch % Uint32(self.eplb_window * self.n_layers)) * Uint32(self.local + 1)
            p = self._field(base, 'placement_history', Uint32) + offset
            p[expert] = count
            if expert == Uint32(0):
                p[self.local] = epoch

    @cute.jit
    def _long_row(self, base: Uint64, epoch: Uint32):
        return self._field(base, 'long_clocks', Uint64) + (epoch % Uint32(1000 * self.n_layers)) * Uint32(6)

    @cute.jit
    def _consume_tasks(self, base: Uint64, peers: cute.Pointer, slab: cute.Pointer,
                        sec1: cute.Pointer, sec2: cute.Pointer, clamp: Float32, stream: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        _blk, _, _ = cute.arch.block_idx()
        # [ECO-FINE] this CTA's own epoch, needed to tag the fine records.
        epoch = ld_acquire_gpu_u32(self._field(base, 'header', Uint32))
        math_tid, lane = tid - 128, tid % 32
        # [SM-REUSE] Role 6 shares its block ids (0..5) with role 2, so the
        # fine trace cannot tell the two apart.  Offset its record id past the
        # compute grid so the analyser can attribute blocks correctly.
        if cutlass.const_expr(self.fine_trace):
            if cutlass.const_expr(self.role == 6):
                _blk = Uint32(_blk) + Uint32(1000)
        sample = Boolean(False)
        if cutlass.const_expr(self.sample_tiles):
            sample = epoch == self._field(base, 'sample_epoch', Uint32)[0]
        task_iter, data_iter = Uint32(0), Uint32(0)
        # [ECO-FINE] `epoch` above is stale for a resident CTA, so every
        # record below re-reads `eco_tl_step` instead.
        first_tile_ns, last_tile_ns = Uint64(0), Uint64(0)
        running = True
        while running:
            slot = task_iter % 2
            if lane == 0:
                cute.arch.mbarrier_wait(cute.recast_ptr(slab + self.task_full_offset + slot * 8, dtype=Uint64), Uint32((task_iter // 2) % 2))
            cute.arch.sync_warp()
            record = slab + self.task_record_offset + slot * 32
            phase = Uint32(shared_cell(record, Uint32(0), Uint32)[0])
            expert = Uint32(shared_cell(record, Uint32(4), Uint32)[0])
            ntile = Uint32(shared_cell(record, Uint32(8), Uint32)[0])
            start = Uint32(shared_cell(record, Uint32(12), Uint32)[0])
            valid = Uint32(shared_cell(record, Uint32(16), Uint32)[0])
            last = Uint32(shared_cell(record, Uint32(20), Uint32)[0])
            sync_math()
            if math_tid == 0:
                cute.arch.mbarrier_arrive(cute.recast_ptr(slab + self.task_empty_offset + slot * 8, dtype=Uint64))
            task_iter += Uint32(1)
            if phase == 0:
                running = False
            else:
                # [ABSTRACE] type 6 = this CTA starts GEMM for one M block.
                #   id = CTA block, a0 = expert, a1 = start row, a2 = valid,
                #   a3 = ntile, a4 = phase (1 = L1, 2 = L2).
                # `mblk = start / block_m` is the M-block index inside the slot.
                if cutlass.const_expr(self.fine_trace):
                    if tid == Uint32(128):
                        self._fine(base, Uint32(self._field(base, 'fine_epx', Uint32)[expert]),
                                   6, Uint32(_blk), expert, start, valid,
                                   ntile, phase)
                # [PHASES] TRUE start of the routed GEMM: the first time ANY
                # compute CTA has a task in its hands. This is strictly later
                # than the pull start, because a task can only exist after its
                # rows have landed. Record the MINIMUM over CTAs.
                # [PHASES] first-task stamp. `red.global.min` against a
                # leftover 0 always wins (0 < any timestamp), which is what
                # produced the bogus ~57k us reading; _pull_tl_min_first
                # treats 0 / 0xFFFFFFFF as "unset" and stores directly.
                if cutlass.const_expr(self.pull_trace and self.has_step_clock
                                      and not (self.step_profile and self.role == 2)):
                    if tid == Uint32(128):
                        # [PHASES] The epoch must come from `eco_tl_step`, not
                        # from `header[0]`: a resident consumer CTA read the
                        # header ONCE at kernel entry, so on every later call
                        # it is stale and the stamp landed in a row belonging
                        # to some previous call (measured: 18 of 256 rows held
                        # a timestamp ~2^31 us away from their own call).
                        # Dispatch republishes `eco_tl_step` at the top of
                        # every call, so it always names the work being
                        # published right now.
                        self._pull_tl_min_first(
                            base, Uint32(self._field(base, 'eco_tl_step', Uint32)[0]), 15)
                if cutlass.const_expr(self.long_cost):
                    if tid == 128 and first_tile_ns == Uint64(0):
                        first_tile_ns = read_globaltimer()
                sample_start = Uint64(0)
                if cutlass.const_expr(self.sample_tiles):
                    if sample and tid == 128:
                        sample_start = read_globaltimer()
                if phase == 1:
                    data_iter = self._select_persistent_tile(base, peers, slab, data_iter,
                                     expert, ntile, start, valid, sec1, clamp, True)
                else:
                    data_iter = self._select_persistent_tile(base, peers, slab, data_iter,
                                     expert, ntile, start, valid, sec2, clamp, False)
                if cutlass.const_expr(self.long_cost):
                    if tid == 128:
                        last_tile_ns = read_globaltimer()
                if cutlass.const_expr(self.sample_tiles):
                    if sample and tid == 128:
                        index = atom_add_u32(self._field(base, 'sample_count', Uint32), Uint32(1))
                        if index < Uint32(self.sample_tiles):
                            dest = self._field(base, 'sample_tiles', Uint64) + index * Uint32(3)
                            dest[0] = Uint64(_blk)
                            dest[1] = sample_start
                            dest[2] = last_tile_ns
                # [ABSTRACE] type 7 = that M block finished (same fields as 6).
                if cutlass.const_expr(self.fine_trace):
                    if tid == Uint32(128):
                        self._fine(base, Uint32(self._field(base, 'fine_epx', Uint32)[expert]),
                                   7, Uint32(_blk), expert, start, valid,
                                   ntile, phase)
                fence_gpu()
                sync_math()
                if math_tid == 0 and phase == 1:
                    if cutlass.const_expr(stream):
                        self._release_stream_l2(base, epoch, last, expert, start, valid)
                    else:
                        if last != 0:
                            atom_acq_rel_add_u32(self._field(base, 'l1_done', Uint32) + expert, Uint32(1))

        if cutlass.const_expr(self.long_cost):
            if tid == 128 and first_tile_ns != Uint64(0):
                published_epoch = ld_acquire_gpu_u32(self._field(base, 'eco_tl_step', Uint32))
                clocks = self._long_row(base, published_epoch)
                red_global_min_u64(clocks + 1, first_tile_ns)
                red_global_max_u64(clocks + 2, last_tile_ns)

    @cute.jit
    def _select_persistent_tile(self, base: Uint64, peers: cute.Pointer, slab: cute.Pointer,
                                 data_iter: Uint32, expert: Uint32, ntile: Uint32,
                                 start: Uint32, valid: Uint32, secondary: cute.Pointer,
                                 clamp: Float32, l1: cutlass.Constexpr):
        result = Uint32(data_iter)
        if cutlass.const_expr(self.max_m == 8):
            result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 8, l1)
        elif cutlass.const_expr(self.max_m == 16):
            if valid <= 8:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 8, l1)
            else:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 16, l1)
        elif cutlass.const_expr(self.max_m == 32):
            if valid <= 8:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 8, l1)
            elif valid <= 16:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 16, l1)
            else:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 32, l1)
        else:
            if valid <= 8:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 8, l1)
            elif valid <= 16:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 16, l1)
            elif valid <= 32:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 32, l1)
            elif valid <= 40:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 40, l1)
            elif valid <= 48:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 48, l1)
            else:
                result = self._math_persistent_tile(base, peers, slab, data_iter, expert, ntile, start, valid, secondary, clamp, 64, l1)
        return result

    @cute.jit
    def _compute_persistent(self, base: Uint64, peers: cute.Pointer, w1: cute.Pointer,
                             s1: cute.Pointer, sec1: cute.Pointer, w2: cute.Pointer,
                             s2: cute.Pointer, sec2: cute.Pointer, clamp: Float32,
                             late: cutlass.Constexpr = False):
        tid, _, _ = cute.arch.thread_idx()
        alloc = cutlass.utils.SmemAllocator()
        slab = cute.recast_ptr(alloc.allocate(self.smem, 1024), dtype=Uint8)
        if tid < self.stages:
            cute.arch.mbarrier_init(cute.recast_ptr(slab + self.full_offset + tid * 8, dtype=Uint64), 129 if self.max_m == 64 else 65)
            cute.arch.mbarrier_init(cute.recast_ptr(slab + self.empty_offset + tid * 8, dtype=Uint64), 8)
        if tid < 2:
            cute.arch.mbarrier_init(cute.recast_ptr(slab + self.task_full_offset + tid * 8, dtype=Uint64), 1)
            cute.arch.mbarrier_init(cute.recast_ptr(slab + self.task_empty_offset + tid * 8, dtype=Uint64), 1)
        cute.arch.sync_threads()
        cute.arch.mbarrier_init_fence()
        epoch = ld_acquire_gpu_u32(self._field(base, 'header', Uint32))
        # [ECO-MEAS] slot 9 (min) = earliest role-2 CTA in its scheduling loop
        if cutlass.const_expr(self.eco_trace and self.eco):
            if tid == 0:
                self._eco_trace(base, 9, 1)
        if tid < 128:
            cute.arch.setmaxregister_decrease(32 if self.max_m <= 32 else 64)
            if cutlass.const_expr(self.fixed_route_order):
                if self._field(base, 'replay_stream_mode', Uint32)[0] != Uint32(0):
                    self._produce_tasks(base, slab, epoch, w1, s1, w2, s2, late, True)
                else:
                    self._produce_tasks(base, slab, epoch, w1, s1, w2, s2, late, False)
            else:
                self._produce_tasks(base, slab, epoch, w1, s1, w2, s2, late, self.stream_blocks)
            fence_sys()
            sync_tile()
        else:
            cute.arch.setmaxregister_increase(104 if self.max_m <= 32 else 216)
            if cutlass.const_expr(self.fixed_route_order):
                if self._field(base, 'replay_stream_mode', Uint32)[0] != Uint32(0):
                    self._consume_tasks(base, peers, slab, sec1, sec2, clamp, True)
                else:
                    self._consume_tasks(base, peers, slab, sec1, sec2, clamp, False)
            else:
                self._consume_tasks(base, peers, slab, sec1, sec2, clamp, self.stream_blocks)
            fence_sys()
            sync_tile()
        # [ECO-MEAS] slot 16 (max) = last role-2 CTA to leave
        if cutlass.const_expr(self.eco_trace and self.eco):
            if tid == 0:
                self._eco_trace(base, 16, 2)
        # [RANK-TS] compute-kernel exit for THIS rank (see the entry stamp).
        # The max reduction records the last CTA to leave.
        if cutlass.const_expr(self.pull_trace):
            if tid == 0:
                # [RANK-TS] `head` is not in scope in this function; read the
                # epoch straight from the header pointer.
                self._pull_tl_max(base,
                                  ld_acquire_gpu_u32(self._field(base, 'header', Uint32)),
                                  11)

    @cute.jit
    def _reuse_helper(self, base: Uint64, peers: cute.Pointer, w1: cute.Pointer,
                      s1: cute.Pointer, sec1: cute.Pointer, w2: cute.Pointer,
                      s2: cute.Pointer, sec2: cute.Pointer, clamp: Float32):
        """[SM-REUSE] Compute helper that lives in the DISPATCH green context.

        The dispatch role only needs its 24 CTAs / 6 SMs during push+pull, and
        pull is 12-33% of the call; after `header[9] == epoch` (pull finished)
        those SMs idle until the next call.  This kernel parks on that token
        and then joins the SAME global L1/L2 task queue as role 2, so the GEMM
        phase gets 6 extra SMs.

        Why `_compute_sync` and not `_consume_tasks`: the latter waits on the
        per-CTA `task_full` mbarrier that only that CTA's own producer half
        fills, which an independent CTA never sees (it would hang). The
        `_claim_command` path only touches `header[3]`/`header[10]` and the
        publish/release counters, i.e. pure device memory, so any CTA can use
        it.

        `math_tid` layout: `_compute_sync` assumes tid>=128 is the math half of
        a 384-thread CTA.  Here the whole CTA is math, so the thread index is
        shifted by 128 at entry (see `_reuse_helper_entry`).
        """
        # [SM-REUSE] This kernel runs ONCE per call, launched by the graph
        # edge from role 1: `_dispatch` returns when the last local slot has
        # been pulled, so by the time we start the 6 dispatch SMs are free and
        # the GEMM phase is still running on role 2.  No parking loop is
        # needed -- the graph dependency is the synchronisation.
        #
        # The epoch is whatever dispatch published for this call, so the
        # `_claim_command` wait on `active_ready`/`expert_ready` sees this
        # call's tokens.
        head = self._field(base, 'header', Uint32)
        # [SM-REUSE-DIAG] GC_MOE_SM90_SM_REUSE=2 -> role 6 exists in the graph
        # (so the launch/dependency structure is identical) but returns at
        # once.  That isolates "the extra node costs performance" from "the
        # extra consumer actually helps".
        if cutlass.const_expr(self.sm_reuse == 3):
            if cute.arch.thread_idx()[0] == 0:
                atom_add_u32(head + Uint32(33), ld_acquire_gpu_u32(head + Uint32(3)))
                atom_add_u32(head + Uint32(34), ld_acquire_gpu_u32(head + Uint32(7)))
                atom_add_u32(head + Uint32(32), Uint32(1))
        if cutlass.const_expr(self.sm_reuse < 2):
            # [SM-REUSE] Run the FULL routed-compute path, not a hand-rolled
            # consumer: role 2 splits its CTA into a producer half (tid<128,
            # claims the command and TMA-loads the tile) and a math half
            # (tid>=128, waits on the per-CTA mbarrier and computes).  An
            # independent CTA cannot use that mbarrier, so role 6 must own both
            # halves itself -- which is exactly `_compute_persistent`.
            #
            # NO `late`: role 6 is a graph ROOT that becomes resident at the
            # same moment as role 2, so its claim loop spins on the normal
            # condition (`dispatch_done != epoch`) and interleaves with role 2
            # while dispatch is still publishing slots.  Starting late (after
            # header[9]) was measured to claim 0 of the M blocks: by then the
            # task counters had been consumed past the published range.
            self._compute_persistent(base, peers, w1, s1, sec1, w2, s2, sec2,
                                     clamp, False)

    @cute.jit
    def _reuse_consume(self, base: Uint64, peers: cute.Pointer, w1: cute.Pointer,
                       s1: cute.Pointer, sec1: cute.Pointer, w2: cute.Pointer,
                       s2: cute.Pointer, sec2: cute.Pointer, clamp: Float32):
        """[SM-REUSE] Persistent consumer on the SMs dispatch released.

        `_compute_sync` is the one-shot variant: it reads the epoch once and
        gives up as soon as `header[9] == epoch` and no task is queued, which
        is ALWAYS true when we start (dispatch publishes `header[9]` and exits,
        and that is our graph trigger).  Measured with the one-shot version:
        role 6 claimed 0 of 1330 M blocks and ms/step went 66 -> 98.

        This is the persistent variant: it behaves exactly like role 2's
        consumer loop, but its start is delayed by the role-1 dependency.  It
        keeps claiming until the call closes (`header[0]` moves past the epoch
        it was serving), then starts over on the next call.
        """
        head = self._field(base, 'header', Uint32)
        last = Uint32(0)
        while True:
            epoch = ld_acquire_gpu_u32(head)
            if epoch != last:
                # One shot through the L1/L2 queues for THIS call.  The queues
                # are drained by the time `_compute_sync` returns, and it only
                # returns early when nothing is left -- which is exactly the
                # "no work for me this round" case; we then wait for the next
                # call instead of exiting the kernel.
                self._compute_sync(base, peers, w1, s1, sec1, w2, s2, sec2, clamp)
                cute.arch.sync_threads()
                last = epoch
                # Do not spin on the same epoch: wait until dispatch advances
                # `header[0]`, i.e. the next call has begun.
                wait_epoch(head, epoch + Uint32(1), False)
                cute.arch.sync_threads()

    @cute.jit
    def _reuse_claim_loop(self, base: Uint64, peers: cute.Pointer, slab: cute.Pointer,
                          w1: cute.Pointer, s1: cute.Pointer, sec1: cute.Pointer,
                          w2: cute.Pointer, s2: cute.Pointer, sec2: cute.Pointer,
                          clamp: Float32, epoch: Uint32, is_l1: Boolean):
        """[SM-REUSE] One pass over the L1 or L2 queue with `late=True`."""
        tid, _, _ = cute.arch.thread_idx()
        command = cute.make_tensor(
            cute.recast_ptr(slab + self.smem - 96, dtype=Uint32),
            cute.make_layout((4,)))
        running = True
        while running:
            self._claim_command(base, command, epoch, is_l1, Boolean(False), True)
            cute.arch.sync_threads()
            if command[0] == 0:
                running = False
            else:
                expert = Uint32(command[1])
                ntile = Uint32(command[2])
                count = cell(base, Uint64(self.off_expert_count) + Uint64(expert) * 4, Uint32)[0]
                begin, end = Uint32(0), count
                if cutlass.const_expr(self.mb_claim):
                    begin = Uint32(command[3]) * Uint32(self.max_m)
                    end = begin + Uint32(1)
                for start in cutlass.range(begin, end, self.max_m):
                    valid = cute.math.min(Uint32(self.max_m), count - Uint32(start))
                    if is_l1:
                        self._bucket_tile(base, peers, slab, expert, ntile,
                                          Uint32(start), valid, w1, s1, sec1,
                                          clamp, True)
                    else:
                        self._bucket_tile(base, peers, slab, expert, ntile,
                                          Uint32(start), valid, w2, s2, sec2,
                                          clamp, False)
                fence_gpu()
                cute.arch.sync_threads()
                if is_l1 and tid == 0:
                    atom_acq_rel_add_u32(
                        self._field(base, 'l1_done', Uint32) + expert,
                        Uint32(self.routed_n_factor))
                cute.arch.sync_threads()
        fence_sys()

    @cute.jit
    def _reuse_persistent(self, base: Uint64, peers: cute.Pointer, slab: cute.Pointer,
                          w1: cute.Pointer, s1: cute.Pointer, sec1: cute.Pointer,
                          w2: cute.Pointer, s2: cute.Pointer, sec2: cute.Pointer,
                          clamp: Float32):
        """[SM-REUSE] Persistent helper on the SMs dispatch released.

        Role 6 is launched by the graph edge from role 1: `_dispatch` returns
        once the last local slot is pulled, so by then those 6 SMs are free and
        the GEMM phase is still running on role 2.  It then behaves like role
        2's consumer -- drain whatever is still queued, wait for the next call,
        repeat -- except it must not spin inside a call for new publications
        (dispatch is gone), hence `late=True`.
        """
        head = self._field(base, 'header', Uint32)
        epoch = ld_acquire_gpu_u32(head)
        cute.arch.sync_threads()
        self._reuse_claim_loop(base, peers, slab, w1, s1, sec1,
                               w2, s2, sec2, clamp, epoch, True)
        self._reuse_claim_loop(base, peers, slab, w1, s1, sec1,
                               w2, s2, sec2, clamp, epoch, False)
        # [SM-REUSE] EXIT as soon as this call's queue is drained.  An earlier
        # version looped here and ended each round with
        # `wait_epoch(header, epoch + 1)`, which only fires at the END of the
        # call (combine).  Role 6 shares the DISPATCH green context, so holding
        # it blocked the NEXT call's dispatch from starting on those 6 SMs --
        # it serialised the pipeline and stretched prefill from 76 s to 146 s
        # and ms/step from 66 to 98.  The graph edge from role 1 relaunches us
        # every call, so returning here is correct.

    @cute.jit
    def _compute_sync(self, base: Uint64, peers: cute.Pointer, w1: cute.Pointer,
                  s1: cute.Pointer, sec1: cute.Pointer, w2: cute.Pointer,
                  s2: cute.Pointer, sec2: cute.Pointer, clamp: Float32):
        tid, _, _ = cute.arch.thread_idx()
        alloc = cutlass.utils.SmemAllocator()
        slab = cute.recast_ptr(alloc.allocate(self.smem, 1024), dtype=Uint8)
        command = cute.make_tensor(cute.recast_ptr(slab + self.smem - 96, dtype=Uint32), cute.make_layout((4,)))
        head = self._field(base, 'header', Uint32)
        epoch = ld_acquire_gpu_u32(head)
        # Dispatch publishes only nonempty experts. Reserved queue entries
        # have an epoch flag so a consumer never reads an unpublished expert.
        # Exhaust L1 claims before any L2 wait: every dependency is in flight.
        is_l1 = True
        running = True
        first_claim = Boolean(True)
        while running:
            self._claim_command(base, command, epoch, is_l1, first_claim)
            cute.arch.sync_threads()
            if command[0] == 0:
                if is_l1:
                    is_l1 = False
                else:
                    running = False
            else:
                first_claim = Boolean(False)
                expert = Uint32(command[1])
                ntile = Uint32(command[2])
                count = cell(base, Uint64(self.off_expert_count) + Uint64(expert) * 4, Uint32)[0]
                begin, end = Uint32(0), count
                if cutlass.const_expr(self.mb_claim):
                    begin = Uint32(command[3]) * Uint32(self.max_m)
                    end = begin + Uint32(1)
                for start in cutlass.range(begin, end, self.max_m):
                    valid = cute.math.min(Uint32(self.max_m), count - Uint32(start))
                    if is_l1:
                        self._bucket_tile(base, peers, slab, expert, ntile, Uint32(start), valid,
                                          w1, s1, sec1, clamp, True)
                    else:
                        self._bucket_tile(base, peers, slab, expert, ntile, Uint32(start), valid,
                                          w2, s2, sec2, clamp, False)
                fence_gpu()
                cute.arch.sync_threads()
                if is_l1 and tid == 0:
                    atom_acq_rel_add_u32(self._field(base, 'l1_done', Uint32) + expert, Uint32(self.routed_n_factor))
                cute.arch.sync_threads()
        fence_sys()

    @cute.jit
    def _compute(self, base: Uint64, peers: cute.Pointer, w1: cute.Pointer,
                  s1: cute.Pointer, sec1: cute.Pointer, w2: cute.Pointer,
                  s2: cute.Pointer, sec2: cute.Pointer, clamp: Float32):
        if cutlass.const_expr(self.warp_specialized):
            self._compute_persistent(base, peers, w1, s1, sec1, w2, s2, sec2, clamp)
        else:
            self._compute_sync(base, peers, w1, s1, sec1, w2, s2, sec2, clamp)

    @cute.jit
    def _shared_stage(self, base: Uint64, slab: cute.Pointer, weights: cute.Pointer,
                      scales: cute.Pointer, ntile: Uint32, start: Uint32,
                      valid: Uint32, kb: Uint32, bar: cute.Pointer,
                      n: cutlass.Constexpr, l1: cutlass.Constexpr):
        """Issue exact W/SF TMA and X/SF cp.async copies, without waiting."""
        tid, _, _ = cute.arch.thread_idx()
        k_size = self.hidden if l1 else self.shared_i
        input_offset = self.off_shared_l1_acts if l1 else self.off_shared_l2_acts
        sf_offset = self.off_shared_l1_acts_sf if l1 else self.off_shared_l2_acts_sf
        activation_offset = 36864
        sf_stage = activation_offset + n * 128
        if tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(bar, 36864)
            tile = Uint64(ntile) * (k_size // 128) + kb
            bulk_g2s_1d(slab, weights + tile * 32768, Uint32(32768), bar)
            bulk_g2s_1d(slab + 32768, cute.recast_ptr(scales, dtype=Uint8) + tile * 4096, Uint32(4096), bar)
        for j in cutlass.range(tid, n * 8, self.threads):
            row, col = Uint32(j // 8), Uint32(j % 8) * 16
            size = Uint32(16) if row < valid else Uint32(0)
            address = base + Uint64(input_offset) + Uint64(start + row) * k_size + kb * 128 + col
            copy_async_16(slab + activation_offset + canonical_offset(row, col),
                          cute.make_ptr(Uint8, address, cute.AddressSpace.gmem, assumed_align=16), size)
        for j in cutlass.range(tid, n * 4, self.threads):
            row, kg = Uint32(j % n), Uint32(j // n)
            size = Uint32(4) if row < valid else Uint32(0)
            address = base + Uint64(sf_offset) + (Uint64(start + row) * (k_size // 32) + kb * 4 + kg) * 4
            copy_async_4(slab + sf_stage + Uint32(j) * 4,
                         cute.make_ptr(Uint8, address, cute.AddressSpace.gmem, assumed_align=4), size)
        copy_commit()

    @cute.jit
    def _shared_tile(self, base: Uint64, slab: cute.Pointer, weights: cute.Pointer,
                     scales: cute.Pointer, ntile: Uint32, start: Uint32,
                     valid: Uint32, clamp: Float32, n: cutlass.Constexpr,
                     l1: cutlass.Constexpr):
        """Native dense FP8 SE tile in the shared compute role, with separate row/K32 scales.

        A K128 stage has 32768B FP8 W, 4096B FP32 W SF, n*128B X,
        and n*16B X SF. Persistent CTAs prefetch the next of two stages
        during current-stage math in the independent shared role.
        The end-of-stage CTA barrier retires all readers before slot reuse;
        each slot has its own mbarrier, with parity advancing on every reuse.
        """
        tid, _, _ = cute.arch.thread_idx()
        math_tid = tid
        lane, warp = math_tid % 32, (math_tid // 32) % 4
        wg = math_tid // 128
        k_size = self.hidden if l1 else self.shared_i
        activation_offset = 36864
        sf_stage = activation_offset + n * 128
        bar = cute.recast_ptr(slab + self.smem - 128, dtype=Uint64)
        # The effective Role4 launch reserves both dense stages independently
        # of the routed geometry and its shared-memory budget.
        stage_stride = (36864 + n * 144 + 1023) // 1024 * 1024
        if tid < 2:
            cute.arch.mbarrier_init(bar + tid, 1)
        cute.arch.sync_threads()
        cute.arch.mbarrier_init_fence()
        final = cute.make_rmem_tensor((2, n // 2), Float32)
        final.fill(Float32(0))
        self._shared_stage(base, slab, weights, scales, ntile, start, valid,
                           Uint32(0), bar, n, l1)
        for kb in cutlass.range(k_size // 128):
            tile_slab = slab + Uint32(kb % 2) * stage_stride
            copy_wait()
            if tid == 0:
                cute.arch.mbarrier_wait(bar + Uint32(kb % 2), Uint32((kb // 2) % 2))
            cute.arch.sync_threads()
            tma_store_fence()
            if kb + 1 < k_size // 128:
                next_slot = Uint32((kb + 1) % 2)
                self._shared_stage(base, slab + next_slot * stage_stride,
                                   weights, scales, ntile, start, valid,
                                   Uint32(kb + 1), bar + next_slot, n, l1)
            for h in cutlass.range_constexpr(2):
                half = Uint32(wg * 2 + h)
                row = Uint32(warp * 16 + lane // 4)
                for pair in cutlass.range_constexpr(2):
                    fragment0 = load_shared_u32x4(tile_slab + ((half * 4 + pair * 2) * 128 + Uint32(math_tid % 128)) * 16)
                    fragment1 = load_shared_u32x4(tile_slab + ((half * 4 + pair * 2 + 1) * 128 + Uint32(math_tid % 128)) * 16)
                    descriptor = smem_descriptor(tile_slab + activation_offset) + Uint64(pair * 4)
                    parts = wgmma_rs_k32_pair(
                        fragment0, fragment1, descriptor, n)
                    for bank in cutlass.range_constexpr(2):
                        kg = pair * 2 + bank
                        part = tuple(parts[bank * (n // 2) + i] for i in range(n // 2))
                        sw0 = shared_cell(tile_slab, Uint32(32768) + (half * 256 + row * 4 + kg) * 4, Float32)[0]
                        sw1 = shared_cell(tile_slab, Uint32(32768) + (half * 256 + (row + 8) * 4 + kg) * 4, Float32)[0]
                        for group in cutlass.range_constexpr(n // 8):
                            token = Uint32(group * 8 + 2 * (lane % 4))
                            sa = load_scale_pair(tile_slab + sf_stage + Uint32(kg * n) * 4 + token * 4)
                            final[h, group * 4] = cute.math.fma(part[group * 4], sw0 * sa[0], final[h, group * 4])
                            final[h, group * 4 + 1] = cute.math.fma(part[group * 4 + 1], sw0 * sa[1], final[h, group * 4 + 1])
                            final[h, group * 4 + 2] = cute.math.fma(part[group * 4 + 2], sw1 * sa[0], final[h, group * 4 + 2])
                            final[h, group * 4 + 3] = cute.math.fma(part[group * 4 + 3], sw1 * sa[1], final[h, group * 4 + 3])
            cute.arch.sync_threads()
        for h in cutlass.range_constexpr(2):
            half = Uint32(wg * 2 + h)
            row = Uint32(warp * 16 + lane // 4)
            for group in cutlass.range_constexpr(n // 8):
                token = Uint32(group * 8 + 2 * (lane % 4))
                skew = Uint32((token % 8) // 2 * 8)
                for r in cutlass.range_constexpr(2):
                    for t in cutlass.range_constexpr(2):
                        col = half * 64 + row + r * 8
                        if cutlass.const_expr(l1):
                            ep_smem_offset = (token + t) * 1024 + (col ^ skew) * 4
                        else:
                            ep_smem_offset = (token + t) * 1024 + (col ^ skew ^ ((col & 32) >> 3)) * 4
                        shared_cell(slab, ep_smem_offset, Float32)[0] = final[h, group * 4 + r * 2 + t]
        cute.arch.sync_threads()
        if cutlass.const_expr(l1):
            for ep_token in cutlass.range(math_tid // 32, valid, 8):
                skew = Uint32((ep_token % 8) // 2 * 8)
                raw = load_shared_8(slab + ep_token * 1024 + ((lane * 4) ^ skew) * 4, True)
                values = cute.make_rmem_tensor((4,), Float32)
                amax = Float32(0)
                for j in cutlass.range_constexpr(4):
                    # Match standalone DeepGEMM BF16 GEMM1 output rounding.
                    gate = cute.math.min(round_bf16_f32(raw[j]), clamp)
                    up = cute.math.min(cute.math.max(round_bf16_f32(raw[j + 4]), -clamp), clamp)
                    values[j] = gate * cute.math.rcp(Float32(1) + cute.math.exp(-gate, fastmath=self.fast_math)) * up
                    amax = cute.math.max(amax, abs_f32(values[j]))
                for shift in cutlass.range_constexpr(3):
                    amax = cute.math.max(amax, cute.arch.shuffle_sync_bfly(amax, 4 >> shift))
                exponent = ue8m0_fp8_scale_exp(amax)
                inverse = ue8m0_fp8_inv(exponent)
                if lane % 8 == 0:
                    sf = cell(base, Uint64(self.off_shared_l2_acts_sf) + (Uint64(start + ep_token) * (self.shared_i // 32) + ntile * 4 + lane // 8) * 4, Float32)
                    sf[0] = bits_float(exponent << 23)
                lo = f32x2_to_e4m3x2_bits(values[0] * inverse, values[1] * inverse)
                hi = f32x2_to_e4m3x2_bits(values[2] * inverse, values[3] * inverse)
                out = cell(base, Uint64(self.off_shared_l2_acts) + Uint64(start + ep_token) * self.shared_i + ntile * 128 + lane * 4, Uint32)
                out[0] = Uint32(lo) | (Uint32(hi) << 16)
        else:
            for j in cutlass.range(math_tid, valid * 32, 256):
                token, col = Uint32(j // 32), Uint32(j % 32) * 8
                skew = Uint32((token % 8) // 2 * 8)
                lo = load_shared_4(slab + token * 1024 + (col ^ skew ^ ((col & 32) >> 3)) * 4)
                hi = load_shared_4(slab + token * 1024 + ((col + 4) ^ skew ^ (((col + 4) & 32) >> 3)) * 4)
                ep_global_address = base + Uint64(self.off_shared_y) + (Uint64(start + token) * self.hidden + ntile * 256 + col) * 2
                store_bf16_8(ep_global_address, (*lo, *hi))
        cute.arch.sync_threads()

    @cute.jit
    def _shared_select(self, base: Uint64, slab: cute.Pointer, weights: cute.Pointer,
                       scales: cute.Pointer, ntile: Uint32, start: Uint32,
                       valid: Uint32, clamp: Float32, l1: cutlass.Constexpr):
        if cutlass.const_expr(self.max_m == 8):
            self._shared_tile(base, slab, weights, scales, ntile, start, valid, clamp, 8, l1)
        elif cutlass.const_expr(self.max_m == 16):
            self._shared_tile(base, slab, weights, scales, ntile, start, valid, clamp, 16, l1)
        elif cutlass.const_expr(self.max_m == 32):
            self._shared_tile(base, slab, weights, scales, ntile, start, valid, clamp, 32, l1)
        else:
            self._shared_tile(base, slab, weights, scales, ntile, start, valid, clamp, 64, l1)

    @cute.jit
    def _compute_shared(self, base: Uint64, slab: cute.Pointer, tokens: Uint32, w1: cute.Pointer,
                        s1: cute.Pointer, w2: cute.Pointer, s2: cute.Pointer,
                        clamp: Float32):
        # Replicated local-token branch, independently queued from routed experts.
        # L2 consumes a block only after all of its L1 N-tiles publish.
        tid, _, _ = cute.arch.thread_idx()
        command = cute.make_tensor(cute.recast_ptr(slab + self.smem - 96, dtype=Uint32), cute.make_layout((1,)))
        head = self._field(base, 'header', Uint32)
        blocks = (tokens + self.max_m - 1) // self.max_m
        # [PHASES] shared expert kernel span for THIS rank. It runs in its own
        # CTA of the compute kernel, so its start is independent of when the
        # routed CTAs get their first task.
        if cutlass.const_expr(self.pull_trace and self.shared_phase_start == 0):
            if cute.arch.thread_idx()[0] == 0:
                if cutlass.const_expr(self.shared_first_trace):
                    self._pull_tl_min(base, ld_acquire_gpu_u32(head), 16)
                else:
                    self._pull_tl_min_first(base, ld_acquire_gpu_u32(head), 16)
        for phase in cutlass.range_constexpr(self.shared_phase_start, self.shared_phase_end):
            tiles = self.shared_i // 128 if phase == 0 else self.hidden // 256
            running = True
            while running:
                if tid == 0:
                    command[0] = claim_sm90_task(head + 20 + phase)
                cute.arch.sync_threads()
                task = Uint32(command[0])
                if task >= blocks * tiles:
                    running = False
                else:
                    block, ntile = task // tiles, task % tiles
                    start = block * self.max_m
                    valid = cute.math.min(Uint32(self.max_m), tokens - start)
                    if cutlass.const_expr(phase == 0):
                        self._shared_select(base, slab, w1, s1, ntile, start, valid, clamp, True)
                        fence_gpu()
                        cute.arch.sync_threads()
                        if tid == 0:
                            atom_release_gpu_add_u32(self._field(base, 'shared_l1_done', Uint32) + block, Uint32(1))
                    else:
                        if tid == 0:
                            wait_count(self._field(base, 'shared_l1_done', Uint32) + block, Uint32(self.shared_i // 128))
                        cute.arch.sync_threads()
                        self._shared_select(base, slab, w2, s2, ntile, start, valid, clamp, False)
                cute.arch.sync_threads()
        # [PHASES] shared expert finished (max over its CTAs)
        if cutlass.const_expr(self.pull_trace and self.shared_phase_end == 2):
            if cute.arch.thread_idx()[0] == 0:
                self._pull_tl_write(base, ld_acquire_gpu_u32(head), 17, read_globaltimer())
        fence_sys()

    @cute.jit
    def _combine_direct(self, base, token, col):
        index = token * Uint32(self.hidden // 8) + col // Uint32(8)
        total = cute.make_rmem_tensor((8,), Float32)
        total.fill(Float32(0))
        for slot in cutlass.range_constexpr(self.topk):
            expert = cell(base, Uint64(self.off_topk_idx) + Uint64(token * self.topk + slot) * 8, Int64)[0]
            if expert >= 0:
                address = base + Uint64(self.off_combine) + (Uint64(token * self.topk + slot) * self.hidden + col) * 2
                values8 = load_bf16_8(address)
                for i in cutlass.range_constexpr(8):
                    total[i] += values8[i]
        if cutlass.const_expr(self.shared_experts > 0):
            shared = load_bf16_8(base + Uint64(self.off_shared_y) + Uint64(index) * 16)
            for i in cutlass.range_constexpr(8):
                total[i] = round_bf16_f32(total[i]) + shared[i]
        return tuple(total[i] for i in range(8))

    @cute.jit
    def _combine_eager(self, base, y, tokens, epoch, block, math_tid, slab):
        lane, warp = Uint32(math_tid % 32), Uint32(math_tid // 32)
        planes = slab + warp * Uint32((self.topk + 1) * 512)
        bar = cute.recast_ptr(slab + Uint32(8 * (self.topk + 1) * 512), dtype=Uint64) + warp
        if lane == 0:
            cute.arch.mbarrier_init(bar, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        phase, ready = Uint32(0), Uint32(0)
        layer = Uint32(0)
        if cutlass.const_expr(self.eco_per_layer):
            layer = (epoch + Uint32(self.n_layers - 1)) % Uint32(self.n_layers)
        writers = self._field(base, 'combine_writer_mask', Uint32) + layer * Uint32(self.eco_logical)
        flags = self._field(base, 'compute_ready', Uint32)
        exercise_split = Boolean(False)
        if cutlass.const_expr(self.audit_combine):
            sampled = self._field(base, 'sample_epoch', Uint32)[0]
            exercise_split = sampled != Uint32(0) and epoch == sampled + Uint32(self.n_layers - 1 - 8)
        for group in cutlass.range(Uint32(block) * Uint32(8) + warp,
                                   tokens * Uint32(self.hidden // 256), self.grid * 8):
            token = Uint32(group) // Uint32(self.hidden // 256)
            col = Uint32(group) % Uint32(self.hidden // 256) * Uint32(256)
            # In the untimed audit, issue shared first on the first group
            # even if every peer happens to be ready. The second batch must
            # still acquire every possible writer before reading routed data.
            if ready != Uint32(255) and not exercise_split:
                observed = False
                if lane < Uint32(8):
                    observed = ld_acquire_sys_u32(flags + lane) == epoch
                ready |= Uint32(cute.arch.vote_ballot_sync(observed))
                cute.arch.sync_warp()
            exercise_split = Boolean(False)
            dest = Uint64(y.toint()) + (Uint64(token) * self.hidden + col + lane * 8) * 2
            if ready == Uint32(255):
                store_bf16_8(dest, self._combine_direct(base, token, col + lane * Uint32(8)))
            else:
                mask, valid = Uint32(0), lane == Uint32(self.topk)
                if lane < Uint32(self.topk):
                    expert = cell(base, Uint64(self.off_topk_idx) + Uint64(token * self.topk + lane) * 8, Int64)[0]
                    valid = expert >= Int64(0)
                    if valid:
                        mask = Uint32(255)
                        if expert < Int64(self.eco_logical):
                            mask = Uint32(writers[Uint32(expert)])
                            # A zero-initialized mask is conservative before metadata installation.
                            if mask == Uint32(0):
                                mask = Uint32(255)
                need = Uint32(cute.arch.warp_redux_sync(mask, 'or'))
                slots = Uint32(cute.arch.vote_ballot_sync(valid))
                first = Uint32(cute.arch.vote_ballot_sync(valid and (mask & ~ready) == Uint32(0)))
                if lane == Uint32(0):
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, Uint32(cute.arch.popc(slots)) * Uint32(512))
                for batch in cutlass.range_constexpr(2):
                    issue = first
                    if cutlass.const_expr(batch == 1):
                        while (need & ~ready) != Uint32(0):
                            observed = False
                            if lane < Uint32(8):
                                observed = ld_acquire_sys_u32(flags + lane) == epoch
                            ready |= Uint32(cute.arch.vote_ballot_sync(observed))
                        issue = slots & ~first
                    cute.arch.sync_warp()
                    if lane == Uint32(0) and issue != Uint32(0):
                        tma_global_read_fence()
                        for slot in cutlass.range_constexpr(self.topk + 1):
                            if (issue & Uint32(1 << slot)) != Uint32(0):
                                if cutlass.const_expr(slot == self.topk):
                                    address = base + Uint64(self.off_shared_y) + (Uint64(token) * self.hidden + col) * 2
                                else:
                                    address = base + Uint64(self.off_combine) + ((Uint64(token) * self.topk + slot) * self.hidden + col) * 2
                                bulk_g2s_1d(planes + slot * 512, cute.make_ptr(Uint8, address, cute.AddressSpace.gmem, assumed_align=16), Uint32(512), bar)
                cute.arch.sync_warp()
                cute.arch.mbarrier_wait(bar, phase)
                phase ^= Uint32(1)
                total = cute.make_rmem_tensor((8,), Float32)
                total.fill(Float32(0))
                for slot in cutlass.range_constexpr(self.topk + 1):
                    if (slots & Uint32(1 << slot)) != Uint32(0):
                        words = load_shared_u32x4(cute.recast_ptr(planes + slot * 512 + lane * 16, dtype=Uint32))
                        for j in cutlass.range_constexpr(8):
                            word = Uint32(words[j // 2])
                            val = bits_float(word & Uint32(0xffff0000) if j % 2 else word << Uint32(16))
                            if cutlass.const_expr(slot == self.topk):
                                total[j] = round_bf16_f32(total[j]) + val
                            else:
                                total[j] += val
                store_bf16_8(dest, tuple(total[j] for j in range(8)))
                cute.arch.sync_warp()

    @cute.jit
    def _combine_check(self, base, y, tokens, epoch, block, math_tid):
        if math_tid < self.ranks:
            wait_epoch(self._field(base, 'compute_ready', Uint32) + math_tid, epoch, True)
        fence_gpu()
        sync_math()
        checked, different, nonfinite = Uint32(0), Uint32(0), Uint32(0)
        for index in cutlass.range(block * 256 + math_tid, tokens * (self.hidden // 8), self.grid * 256):
            token, col = index // (self.hidden // 8), (index % (self.hidden // 8)) * 8
            ref = self._combine_direct(base, token, col)
            for j in cutlass.range_constexpr(8):
                actual = cute.recast_ptr(y, dtype=Uint16)[index * 8 + j]
                different += Uint32(actual != f32_to_bf16_bits(ref[j]))
                nonfinite += Uint32((Uint32(actual) & Uint32(0x7f80)) == Uint32(0x7f80))
            checked += Uint32(8)
        audit = self._field(base, 'combine_audit', Uint32)
        for j, value in ((0, checked), (1, different), (2, nonfinite)):
            count = cute.arch.warp_redux_sync(value, 'add')
            if math_tid % 32 == 0:
                atom_add_u32(audit + j, count)

    @cute.jit
    def _combine(self, base: Uint64, peers: cute.Pointer, y: cute.Pointer, rank: Uint32, tokens: Uint32, slab=None):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        head = self._field(base, 'header', Uint32)
        epoch = ld_acquire_gpu_u32(head)
        # [ECO-MEAS] slot 14 (min) = earliest role-3 CTA in combine.
        # NOT gated on `self.eco`: the vanilla arm needs this too, otherwise
        # there is no way to compare the combine phase across arms.
        if cutlass.const_expr(self.eco_trace):
            if tid == 0:
                self._eco_trace(base, 14, 1)
        # [RANK-TS] combine kernel entry for THIS rank.
        if cutlass.const_expr(self.pull_trace):
            if block == 0 and tid == 0:
                self._pull_tl_write(base, epoch, 12, read_globaltimer())
        # [PHASES] [8] dropped: it duplicated [12] exactly and had no reader.
        table = cute.make_tensor(peers, cute.make_layout((self.ranks,)))
        cute.arch.sync_threads()
        if tid < 128:
            # Local Role1/2 graph predecessors have retired. These fields
            # have ONLY local readers; cleanup may overlap peer scatter wait
            # and complete FP32 slot combine in the other 256 threads.
            if cutlass.const_expr(self.single_push):
                # Dispatch has retired all writers of this generation. Clear it
                # during combine; early next-epoch peers use the opposite bank.
                words = self.local * self.push_words
                for i in cutlass.range(block * 128 + tid, words, self.grid * 128):
                    out = self._push_state(base, epoch, Uint32(0)) + Uint32(i)
                    out[0] = Uint32(0)
                fence_sys()
            if block == 0 and tid < self.ranks:
                # Push completion to each peer; consumers acquire local flags.
                st_release_u32(self._field(Uint64(table[tid]), 'compute_ready', Uint32) + rank, epoch, True)
                if cutlass.const_expr(self.ready_timing):
                    if tid == 0:
                        ready_record = self._ready_row(base, epoch)
                        ready_record[0] = read_globaltimer()
            for expert in cutlass.range(block * 128 + tid, self.local, self.grid * 128):
                flag_out = cell(base, Uint64(self.off_active_ready) + Uint64(expert) * 4, Uint32)
                flag_out[0] = epoch
                done_out = cell(base, Uint64(self.off_l1_done) + Uint64(expert) * 4, Uint32)
                done_out[0] = Uint32(0)
            if block == 0 and tid == 0:
                for c in cutlass.range_constexpr(8 if self.shared_experts > 0 else 6):
                    counter_out = cell(base, Uint64((3, 7, 8, 10, 11, 13, 20, 21)[c] * 4), Uint32)
                    counter_out[0] = Uint32(0)
                if cutlass.const_expr(self.eco):
                    # [ECO-SM90] Clear both plan handshake words for the next
                    # call. The plan waits on eco_ready[0] == epoch + 1 and the
                    # replica pull on eco_ready[1] == epoch + 1, so a stale
                    # value from the previous call would let a rank skip its
                    # wait (and read last call's quotas).
                    eco_rd = self._field(base, 'eco_ready', Uint32)
                    eco_rd[0] = Uint32(0)
                    eco_rd[1] = Uint32(0)
                    if cutlass.const_expr(self.plan_dispatch):
                        eco_rd[3] = Uint32(0)
                    # NOTE: eco_rd[2] ("counts consumed") must NOT be cleared
                    # here -- the next dispatch compares it against epoch-1 and
                    # relies on it surviving the combine stage.
                    
                    # [ECO-SM90] `header[25]/[26]` are phase A's whole-grid
                    # histogram rendezvous (counter + signal). They must be
                    # zeroed per call or the next rendezvous returns against a
                    # half-built histogram. NOTE: 20/21 are the shared-expert
                    # task queue and 18/19 the cleanup counters -- using 21 here
                    # collided and deadlocked.
                    for c in cutlass.range_constexpr(2):
                        a_out = cell(base, Uint64((25, 26)[c] * 4), Uint32)
                        a_out[0] = Uint32(0)
                    # [ECO-SM90] `header[29]/[30]` order the broadcast's grid
                    # rendezvous; `header[31]/[23]` order clear-before-count on
                    # the per-expert histogram.
                    for c in cutlass.range_constexpr(4):
                        b_out = cell(base, Uint64((29, 30, 31, 23)[c] * 4), Uint32)
                        b_out[0] = Uint32(0)
                if cutlass.const_expr(self.eco_trace):
                    # [ECO-TRACE] clear the timeline's first/last-writer
                    # counters for the next call. GUARDED: `eco_trace` follows
                    # the LAYOUT (buffer built with trace=True), not the env,
                    # so a run with `GC_MOE_ECO_TRACE=0` has no `eco_tl_ctr`
                    # view at all and taking its offset raised
                    # "'SM90GCMoERoleKernel' object has no attribute
                    # 'off_eco_tl_ctr'" at engine start-up.
                    for c in cutlass.range_constexpr(8):
                        tl_out = cell(base, Uint64(self.off_eco_tl_ctr) + Uint64(c) * 4,
                                      Uint32)
                        tl_out[0] = Uint32(0)
            if cutlass.const_expr(self.shared_experts > 0):
                for block_m in cutlass.range(block * 128 + tid, (self.capacity + 7) // 8, self.grid * 128):
                    out = cell(base, Uint64(self.off_shared_l1_done) + Uint64(block_m) * 4, Uint32)
                    out[0] = Uint32(0)
            if cutlass.const_expr(self.eager_combine):
                if block == 0:
                    if cutlass.const_expr(self.ready_timing):
                        if tid == 0:
                            retirement = self._ready_row(base, epoch)
                            retirement[1] = read_globaltimer()
                    if tid < self.ranks:
                        wait_epoch(self._field(base, 'compute_ready', Uint32) + tid, epoch, True)
                    sync_loader()
                    if cutlass.const_expr(self.ready_timing):
                        if tid == 0:
                            retirement = self._ready_row(base, epoch)
                            retirement[2] = read_globaltimer()
            # Retain peer-readable send_count/source_index through this call.
            # The all-peer compute_ready rendezvous below retires their old readers
            # before any rank may begin its next dispatch initialization.
            fence_gpu()
            sync_loader()
            if tid == 0:
                if cutlass.const_expr(self.cleanup_grids == 1):
                    if block == 0:
                        st_release_u32(head + 19, epoch, False)
                else:
                    if block < self.cleanup_grids:
                        arrived = atom_acq_rel_add_u32(head + 18, Uint32(1))
                        if arrived == self.cleanup_grids - 1:
                            st_release_u32(head + 19, epoch, False)
                    if block == 0:
                        wait_epoch(head + 19, epoch, False)
            sync_loader()
        else:
            math_tid = tid - 128
            if cutlass.const_expr(self.eager_combine):
                self._combine_eager(base, y, tokens, epoch, block, math_tid, slab)
                if cutlass.const_expr(self.audit_combine):
                    sampled = self._field(base, 'sample_epoch', Uint32)[0]
                    # The post-window replay profiles layer 8. Verify the final
                    # layer separately, while its exact routed/shared inputs live.
                    if sampled != Uint32(0) and epoch == sampled + Uint32(self.n_layers - 1 - 8):
                        self._combine_check(base, y, tokens, epoch, block, math_tid)
            else:
                if cutlass.const_expr(self.ready_timing):
                    if block == 0 and math_tid == 0:
                        ready_record = self._ready_row(base, epoch)
                        ready_record[1] = read_globaltimer()
                if math_tid < self.ranks:
                    wait_epoch(self._field(base, 'compute_ready', Uint32) + math_tid, epoch, True)
                sync_math()
                if cutlass.const_expr(self.ready_timing):
                    if block == 0 and math_tid == 0:
                        ready_record = self._ready_row(base, epoch)
                        ready_record[2] = read_globaltimer()
                for index in cutlass.range(block * 256 + math_tid, tokens * (self.hidden // 8), self.grid * 256):
                    token, col = index // (self.hidden // 8), (index % (self.hidden // 8)) * 8
                    values = self._combine_direct(base, token, col)
                    store_bf16_8(Uint64(y.toint()) + Uint64(index) * 16, values)
            fence_sys()
            sync_math()
            if math_tid == 0:
                st_release_u32(self._field(base, 'combine_block_done', Uint32) + block, epoch, False)
            if block == 0:
                for other_block in cutlass.range(math_tid, self.grid, 256):
                    wait_epoch(self._field(base, 'combine_block_done', Uint32) + other_block, epoch, False)
                sync_math()
                # Refresh EVERY unused flag after all old readers retire.
                # This prevents stale zero from aliasing epoch FFFFFFFF->0,
                # including when successive calls use different grid sizes.
                for flag in cutlass.range(math_tid, self.finalize_flags, 256):
                    flag_out = cell(base, Uint64(self.off_combine_block_done) + Uint64(flag) * 4, Uint32)
                    flag_out[0] = epoch
                fence_gpu()
                sync_math()
        # Retire every LOCAL combine/cleanup group before the successor.
        # A next-call scatter cannot overwrite a peer's old combine slots:
        # Pull waits for peer input readiness. On the asynchronous push path,
        # each consumed row came from a source already executing the next
        # dispatch, so that specific scatter destination has retired combine.
        # The earlier all-peer compute_ready wait also retires all old source readers.
        # This removes a redundant all-rank exit wait, including for T0.
        sync_tile()
        if block == 0 and tid == 0:
            final_out = cell(base, Uint64(16), Uint32)
            final_out[0] = Uint32(0)
            cleanup_out = cell(base, Uint64(18 * 4), Uint32)
            cleanup_out[0] = Uint32(0)
            # [ECO-MEAS] slot 15 (max) = last role-3 CTA done (epoch bump).
            # Ungated for the same reason as slot 14.
            if cutlass.const_expr(self.eco_trace):
                self._eco_trace(base, 15, 2)
            # [RANK-TS] combine exit for THIS rank (pull_tl[6] is its entry).
            # The combine kernel starts concurrently with compute, so its cost
            # is measured separately and must not be folded into the
            # dispatch->compute span.
            if cutlass.const_expr(self.pull_trace):
                self._pull_tl_max(base, epoch, 13)
            # [PHASES] [9] dropped: it duplicated [13] but as a plain store,
            # so a later CTA could overwrite the true exit.
            if cutlass.const_expr(self.pull_trace and self.shared_first_trace):
                self._pull_tl_prime(base, epoch + Uint32(1), 16)
            st_release_u32(head, epoch + Uint32(1), False)

    @cute.kernel
    def kernel(self, workspace: cute.Pointer, peers: cute.Pointer, y: cute.Pointer,
                w1: cute.Pointer, s1: cute.Pointer, sec1: cute.Pointer,
                w2: cute.Pointer, s2: cute.Pointer, sec2: cute.Pointer,
                stats: cute.Pointer, sw1: cute.Pointer, ss1: cute.Pointer,
                sw2: cute.Pointer, ss2: cute.Pointer, rank: Uint32, tokens: Uint32, clamp: Float32):
        base = Uint64(workspace.toint())
        call_epoch = Uint32(0)
        if cutlass.const_expr(self.long_cost):
            # Read this invocation's tag before combine can advance the header.
            if cutlass.const_expr(self.role in (1, 4, 8, 5, 3, 7, 9)):
                call_epoch = ld_acquire_gpu_u32(self._field(base, 'header', Uint32))
                if cutlass.const_expr(self.role != 3):
                    if cute.arch.thread_idx()[0] == 0:
                        red_global_min_u64(self._long_row(base, call_epoch), read_globaltimer())
                if cutlass.const_expr(self.matrix and self.role == 1 and not self.eco):
                    if cute.arch.thread_idx()[0] == 0 and cute.arch.block_idx()[0] == 0:
                        row = self._long_row(base, call_epoch)
                        row[4] = Uint64(call_epoch)
        sample_role = Boolean(False)
        if cutlass.const_expr(self.sample_tiles and self.role != 2):
            sample_role = call_epoch == self._field(base, 'sample_epoch', Uint32)[0]
            if sample_role and cute.arch.thread_idx()[0] == 0:
                red_global_min_u64(self._field(base, 'sample_roles', Uint64) + self.role * 2, read_globaltimer())
        if cutlass.const_expr(self.plan_dispatch and self.eco and self.fine_trace and self.role in (1, 5)):
            if cute.arch.thread_idx()[0] == 0:
                epoch = ld_acquire_gpu_u32(self._field(base, 'header', Uint32))
                self._fine(base, epoch, 27, Uint32(self.role), Uint32(cute.arch.block_idx()[0]),
                           read_smid(), Uint32(0))
        if cutlass.const_expr(self.role == 1):
            if cutlass.const_expr(self.direct_route_scan):
                self._dispatch_direct(base, peers, rank, tokens, stats)
            else:
                allocator = cutlass.utils.SmemAllocator()
                window = cute.recast_ptr(allocator.allocate(self.smem, 1024), dtype=Uint8)
                if cutlass.const_expr(self.fixed_route_order):
                    if self._field(base, 'replay_stream_mode', Uint32)[0] != Uint32(0):
                        self._dispatch(base, peers, rank, tokens, stats, window, True)
                    else:
                        self._dispatch(base, peers, rank, tokens, stats, window, False)
                else:
                    self._dispatch(base, peers, rank, tokens, stats, window, self.stream_blocks)
        elif cutlass.const_expr(self.role == 2):
            if cutlass.const_expr(self.step_profile):
                _b, _, _ = cute.arch.block_idx()
                _t, _, _ = cute.arch.thread_idx()
                if _b == 0 and _t == 0:
                    self._pull_tl_write(
                        base, ld_acquire_gpu_u32(self._field(base, 'header', Uint32)),
                        14, read_globaltimer())
            self._compute(base, peers, w1, s1, sec1, w2, s2, sec2, clamp)
        elif cutlass.const_expr(self.role in (4, 8)):
            alloc = cutlass.utils.SmemAllocator()
            slab = cute.recast_ptr(alloc.allocate(self.smem, 1024), dtype=Uint8)
            self._compute_shared(base, slab, tokens, sw1, ss1, sw2, ss2, clamp)
        elif cutlass.const_expr(self.role == 9):
            scratch = None
            if cutlass.const_expr(self.self_route or self.dispatch_tables):
                alloc = cutlass.utils.SmemAllocator()
                alignment = 128 if cutlass.const_expr(self.self_route) else 4
                scratch = cute.recast_ptr(alloc.allocate(self.smem, alignment), dtype=Uint8)
            if cutlass.const_expr(self.fixed_route_order):
                if self._field(base, 'replay_stream_mode', Uint32)[0] != Uint32(0):
                    self._dispatch_exchange(base, peers, rank, tokens, True, scratch)
                else:
                    self._dispatch_exchange(base, peers, rank, tokens, False, scratch)
            else:
                self._dispatch_exchange(base, peers, rank, tokens, self.stream_blocks, scratch)
        elif cutlass.const_expr(self.role == 7):
            if cute.arch.thread_idx()[0] == 0:
                epoch = ld_acquire_gpu_u32(self._field(base, 'header', Uint32))
                wait_epoch(self._field(base, 'eco_ready', Uint32) + 3, epoch + Uint32(1), False)
        elif cutlass.const_expr(self.role == 6):
            # [SM-REUSE] helper consumer that parks on "pull finished" and then
            # joins the global task queue.
            self._reuse_helper(base, peers, w1, s1, sec1, w2, s2, sec2, clamp)
        elif cutlass.const_expr(self.role == 5):
            # [ECO-SM90] one CTA per rank computes the identical plan
            alloc = cutlass.utils.SmemAllocator()
            slab = cute.recast_ptr(alloc.allocate(self.eco_smem, 1024), dtype=Uint8)
            self._eco_plan(base, peers, rank, tokens, slab)
        else:
            if cutlass.const_expr(self.eager_combine):
                alloc = cutlass.utils.SmemAllocator()
                slab = cute.recast_ptr(alloc.allocate(self.smem, 128), dtype=Uint8)
                self._combine(base, peers, y, rank, tokens, slab)
            else:
                self._combine(base, peers, y, rank, tokens)
            if cutlass.const_expr(self.long_cost):
                if cute.arch.thread_idx()[0] == 0:
                    red_global_max_u64(self._long_row(base, call_epoch) + 3, read_globaltimer())

        if cutlass.const_expr(self.sample_tiles and self.role != 2):
            if sample_role and cute.arch.thread_idx()[0] == 0:
                red_global_max_u64(self._field(base, 'sample_roles', Uint64) + self.role * 2 + 1, read_globaltimer())

    @cute.jit
    def __call__(self, workspace: cute.Pointer, peers: cute.Pointer, y: cute.Pointer,
                  w1: cute.Pointer, s1: cute.Pointer, sec1: cute.Pointer,
                  w2: cute.Pointer, s2: cute.Pointer, sec2: cute.Pointer,
                  stats: cute.Pointer, sw1: cute.Pointer, ss1: cute.Pointer,
                  sw2: cute.Pointer, ss2: cute.Pointer, rank: Uint32, tokens: Uint32, clamp: Float32):
        self.kernel(workspace, peers, y, w1, s1, sec1, w2, s2, sec2,
                    stats, sw1, ss1, sw2, ss2, rank, tokens, clamp).launch(
            # [ECO-SM90] role 5 is a single CTA with its own smem budget.
            grid=((1 if self.role == 5 else self.grid), 1, 1),
            block=(self.threads, 1, 1),
            max_number_threads=(self.threads, 1, 1),
            min_blocks_per_mp=(4 if self.role == 3 else ((8 if self.threads == 128 else 4) if self.role in (1, 9) else ((3 if self.max_m == 8 else 2) if self.role in (2, 4, 8) and not self.warp_specialized else (2 if self.role in (2, 4, 8) and self.max_m <= 32 else 1)))))
