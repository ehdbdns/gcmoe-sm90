"""SM90 role preparation and pointer ABI; compiler utilities are shared with GC MoE."""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, replace
from pathlib import Path
import re

import torch
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Uint8, Uint32, Uint64
from cutlass.cute.runtime import make_ptr

from ...impls.sm90_fp8_fp4_gc_moe import SM90GCMoERoleKernel
from ...runtime.sm90_gc_moe import RoleBinary, get_context
from ...runtime.jit import (
    COMPILE_LOCK, CompilerIdentity, assemble_ptx, compile_kernel, compiler_identity,
)
from ..heuristics.sm90_gc_moe import (
    get_sm90_role_config, get_routed_role_config, get_shared_role_config,
)


@dataclass(frozen=True)
class _Prepared:
    binaries: tuple[RoleBinary, ...]
    plan_slack: int | None = None
    routed_m: int = 0
    tail_l1_priority: bool = False
    peak_move: bool = False
    second_min_gain: int = 0


_CACHE: dict[tuple, _Prepared] = {}
_BINARY_CACHE: dict[tuple, tuple[RoleBinary, ...]] = {}


def _compiler_identity(target: str) -> CompilerIdentity:
    return compiler_identity(target, SM90GCMoERoleKernel.__call__,
                             Path(__file__).resolve().parents[2], 'gc_moe_sm90_role')


def _assemble_role_ptx(ptx, role, dump_dir, identity):
    ptx = _clean_cute_ptx(ptx)
    formals = _entry_formals(ptx)
    if len(formals) != 17:
        raise RuntimeError('SM90 CuTe launch ABI must have fourteen pointers and three scalars')
    for ordinal, formal in enumerate(formals):
        kind = (r'\.u64\s+\.ptr\s+\.global\s+\.align\s+16' if ordinal < 14
                else r'\.u32' if ordinal < 16 else r'\.f32')
        if re.search(kind + r'\s+\S+_param_' + str(ordinal) + r',?\s*$', formal) is None:
            raise RuntimeError(f'SM90 CuTe launch formal {ordinal} changed type or order')
    if role in (2, 4, 8) and ('wgmma.mma_async' not in ptx or 'cp.async.bulk' not in ptx):
        raise RuntimeError('SM90 CuTe compute lost its Hopper WGMMA/TMA operations')
    return assemble_ptx(ptx, dump_dir, f'sm90_role{role}', target='sm_90a',
                        ptxas_options=identity.ptxas_options)


def _clean_cute_ptx(ptx: str) -> str:
    if ptx.endswith("\x00"):
        ptx = ptx[:-1]
    if "\x00" in ptx:
        raise RuntimeError('unexpected NUL inside CuTe PTX')
    return ptx

def _entry_formals(ptx: str) -> list[str]:
    """Read only the launch ABI, excluding function and call-local params."""
    entries = list(re.finditer(
        r"(?m)^[ \t]*\.visible[ \t]+\.entry[ \t]+[A-Za-z0-9_.$]+\([ \t]*$",
        ptx))
    if len(entries) != 1:
        raise RuntimeError('CuTe kernel entry count changed')
    start = entries[0].end()
    closing = re.search(r"(?m)^\)[ \t]*$", ptx[start:])
    if closing is None:
        raise RuntimeError('CuTe kernel entry signature is unterminated')
    lines = [line for line in ptx[start:start + closing.start()].splitlines()
             if line.strip()]
    if not lines or any(re.fullmatch(r"[ \t]*\.param\b[^\n]*", line) is None
                        for line in lines):
        raise RuntimeError('CuTe kernel entry formals changed')
    return lines

# [SM-REUSE] Per-SM shared-memory budget on this H20.  Used to derive the
# role-6 CTA count (one CTA per dispatch SM at 199 KB).  A wrong value can only
# make the estimate conservative.
_SMEM_BUDGET = 233472

_POINTER_TYPES = (Uint8, Uint64, BFloat16, Uint8, Uint8, Float32,
                  Uint8, Uint8, Float32, Uint32, Uint8, Float32, Uint8, Float32)


def _role_specs(config, layout, schedule, has_stats):
    stream_m8 = bool(os.getenv("GC_MOE_SOURCE_BATCH")) and config.bound in (8, 16) and schedule.tile_m == 8
    if layout.stream_blocks and (
            os.environ.get('GC_MOE_MB_CLAIM') != '1' or (0 < config.bound < 32 and not stream_m8)
            or schedule.threads[1] != 384 or (schedule.tile_m < 16 and not stream_m8)
            or (config.sm_reuse and (config.sm_reuse != 1 or schedule.tile_m != 64
                                     or not config.eco_logical_experts))):
        raise ValueError('SM90 M-block streaming requires MB-CLAIM, the 384-thread '
                         'routed schedule with M >= 16 (SM-reuse requires ECO, M64 and mode 1)')
    routed = get_routed_role_config(config, schedule)
    # [SM-REUSE] Size of the DISPATCH green partition, which role 6 inherits.
    schedule_sms = int(getattr(config, 'dispatch_partition_sms', 0) or 0)
    shared = get_shared_role_config(schedule) if config.shared_experts else None
    # [ECO-SM90] role 5 = the ECO plan CTA, only when the buffer reserved it.
    eco = bool(getattr(config, 'eco_logical_experts', 0))
    base_roles = (1, 4, 2, 3) if config.shared_experts else (1, 2, 3)
    if schedule.split_shared:
        base_roles = (1, 4, 8, 2, 3)
    roles = (base_roles[:-1] + (5,) + base_roles[-1:]) if eco else base_roles
    # [SM-REUSE] Role 6 = compute helper that shares the DISPATCH green context
    # and parks until pull is done. Must be compiled/launched BEFORE role 3
    # (combine depends on every producer finishing).
    if getattr(config, 'sm_reuse', False):
        roles = roles[:-1] + (6,) + roles[-1:]
    if eco and config.plan_dispatch:
        roles = (5, 7) + tuple(role for role in roles if role != 5)
    if config.shared_dispatch_plan and schedule.split_shared:
        # Independent roots. Role 9 sends the normal source indices; role 1
        # consumes them after exchange and plan residency. No edge from shared.
        if eco and config.plan_dispatch:
            roles = (4, 9, 5, 1) + tuple(r for r in roles if r not in (4, 5, 7, 1))
        else:
            roles = (4, 1) + tuple(r for r in roles if r not in (4, 1))
    if os.getenv("GC_MOE_EP8_LINEAR") == "1" and config.tokens == int(os.getenv("GC_MOE_SOURCE_BATCH") or os.environ["GC_MOE_MATRIX_BS"]):
        print(f"[ep8] M={schedule.tile_m} roles={roles}", flush=True)
    if os.getenv("SM90_SIX_ARM") == "1":
        print(f"[six] GC M={schedule.tile_m} roles={roles}", flush=True)
        if config.tokens == 256 and (config.split_shared or not shared):
            print(f"[shared-decode] tokens={config.tokens} routed_m={schedule.tile_m} "
                  f"shared_m={shared.tile_m if shared else 0} l1_grid={schedule.shared_grid} "
                  f"l2_grid={schedule.shared_l2_grid} roles={roles}", flush=True)
    specs = []
    for role in roles:
        if role == 6:
            # Same geometry as role 2 (384 threads) so `_tile_sync`'s
            # tid%32 / (tid//32)%4 / tid//128 decomposition is unchanged; the
            # CTA count is the dispatch grid (24), i.e. what those 6 SMs hold.
            # [SM-REUSE] Role 6 uses the SAME geometry as role 2 (tile_m and
            # therefore 199680 B at BS=256).  A smaller tile_m would let two
            # CTAs share an SM, but filling all 6 dispatch SMs was measured to
            # deadlock ("No available shared memory broadcast block found in
            # 60 seconds"): the context has no room left for the next call's
            # dispatch.  One CTA per SM is the hard ceiling here.
            _sched6 = routed.schedule
            k = SM90GCMoERoleKernel(replace(config, shared_experts=0),
                                    layout, 6, _sched6, has_stats,
                                    routed_n_factor=routed.n_factor)
            # Role 6 inherits the 6 SMs of the DISPATCH green context, and its
            # shared memory is the routed role's (199 KB at tile_m=64), so only
            # ONE CTA fits per SM: the grid must be 6, not dispatch's 24.
            # Using 24 would leave 18 CTAs unschedulable forever and the call
            # would hang.  `workers` is 1 at this geometry; at tile_m<=32
            # (99 KB) two fit, so scale by occupancy.
            # The dispatch context holds `dispatch_sms` SMs and its 24 CTAs
            # need ceil(24 / occ_dispatch) of them; whatever is left is free
            # once pull is done.  Role 6 then takes those SMs at ITS occupancy
            # (1 CTA/SM at 199 KB).  At this geometry: 6 - 5 = 1 SM -> 1 CTA.
            # [SM-REUSE] dispatch RETURNS after the last slot is pulled, so
            # its whole partition is free for role 6.  Fill every one of those
            # SMs at role 6's own occupancy (1 CTA/SM at 199 KB, 2 at 99 KB).
            # [SM-REUSE] One CTA per dispatch SM, NOT occupancy-many.
            # `_part * occ` (12 CTAs at tile_m=32) fills all 6 SMs completely,
            # and then the graph can no longer schedule the OTHER roles that
            # share this context -- observed as "No available shared memory
            # broadcast block found in 60 seconds", the same deadlock the
            # SM-SHARE experiment hit.  Keep a CTA per SM so each SM retains
            # room to host the next call's dispatch.
            _part = schedule_sms if schedule_sms else 6
            _grid6 = max(1, _part)
            specs.append((k, (6, _sched6.smem[1],
                              _sched6.threads[1], _grid6, ())))
            continue
        if role == 9:
            exchange = SM90GCMoERoleKernel(config, layout, role, schedule, has_stats)
            specs.append((exchange, (role, exchange.smem, exchange.threads, exchange.grid, ())))
            continue
        if role == 7:
            gate = SM90GCMoERoleKernel(config, layout, role, schedule, has_stats)
            specs.append((gate, (role, gate.smem, gate.threads, gate.grid, ())))
            continue
        if role == 5:
            k = SM90GCMoERoleKernel(config, layout, 5, schedule, has_stats)
            # [ECO-WARP] thread count comes from the kernel (512 since the
            # warp split), not a literal.
            specs.append((k, (5, k.eco_smem, k.threads, 1, ())))
            continue
        index = 1 if role in (4, 8) else role - 1
        # Workspace routed offsets are a strict prefix of the shared layout.
        role_config = replace(config, shared_experts=0) if role == 2 else config
        role_schedule = shared if role in (4, 8) else (routed.schedule if role == 2 else schedule)
        if role == 8 and schedule.shared_l2_grid:
            role_schedule = replace(shared, grids=(shared.grids[0], schedule.shared_l2_grid, shared.grids[2]))
        kernel = SM90GCMoERoleKernel(role_config, layout, role, role_schedule, has_stats,
                                    routed_n_factor=routed.n_factor if role == 2 else 1)
        wait_for = (4,) if config.shared_experts and role == 2 and (schedule.split_shared or schedule.tile_m >= 32) else ()
        if role == 1 and eco and config.plan_dispatch:
            wait_for = (9,) if 9 in roles else (7,)
        launch_after = ()
        if role == 8:
            if role_schedule.grids[1] < schedule.compute_sms:
                # CUDA launch-order port: all shared L1 CTAs have started.
                launch_after = ((4, 2, 0, 1),)
            else:
                wait_for = (4,)
        launch = (role, role_schedule.smem[index], role_schedule.threads[index],
                  role_schedule.grids[index], wait_for)
        if launch_after:
            launch += (launch_after,)
        specs.append((kernel, launch))
    if os.getenv("SM90_SIX_ARM") == "1" and config.tokens == 256 and shared and not config.split_shared:
        built = {s[0]: (k, s) for k, s in specs}
        kernel, launch = built[4]
        print(f"[shared-unsplit] tokens={config.tokens} shared_m={kernel.max_m} "
              f"grid={launch[3]} threads={launch[2]} smem={launch[1]} "
              f"phases={tuple(range(kernel.shared_phase_start, kernel.shared_phase_end))} "
              f"routed_wait={built[2][1][4]} roles={roles}", flush=True)
    return tuple(specs)


def _compile_roles(specs, identity):
    pointers = tuple(make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=16)
                     for dtype in _POINTER_TYPES)
    binaries = []
    for kernel, launch in specs:
        role = launch[0]
        cubin = compile_kernel(
            kernel, (*pointers, Uint32(0), Uint32(0), Float32(0)), identity,
            lambda ptx, dump_dir: _assemble_role_ptx(ptx, role, dump_dir, identity))
        binaries.append(RoleBinary(role, cubin, *launch[1:]))
    return tuple(binaries)


def _binary_key(identity, specs):
    # Pointer compile arguments have fixed types. Kernel attributes and launch
    # resources cover every constexpr/layout field, without CUDA addresses.
    return (identity, tuple((tuple(sorted(vars(kernel).items())), launch)
                            for kernel, launch in specs))


def _get_or_compile_binaries(key, identity, specs):
    with COMPILE_LOCK:
        binaries = _BINARY_CACHE.get(key)
        if binaries is None:
            binaries = _compile_roles(specs, identity)
            expected = tuple(launch[0] for _, launch in specs)
            if (tuple(item.role for item in binaries) != expected):
                raise RuntimeError('SM90 compilation did not produce all role binaries')
            if _compiler_identity('sm_90a') != identity:
                raise RuntimeError('SM90 compiler/source identity changed while compiling')
            _BINARY_CACHE[key] = binaries
        return binaries



def prepared_split_geometry(layout, tokens):
    """Read the actual child-node geometry used by the measured split ECO graph."""
    with COMPILE_LOCK:
        variants = {
            tuple((b.role, b.grid, b.threads) for b in prepared.binaries)
            for (config, cached_layout, *_), prepared in _CACHE.items()
            if config.tokens == tokens and cached_layout == layout
            and (prepared.plan_slack is not None) == layout.eco
        }
    if len(variants) != 1:
        raise ValueError(f'ambiguous prepared split role geometry for {tokens} tokens: {variants}')
    return {role: (grid, threads) for role, grid, threads in variants.pop()}


def prepared_tail_l1_priority(layout, tokens):
    with COMPILE_LOCK:
        flags = {prepared.tail_l1_priority for (cfg, cached_layout, *_), prepared in _CACHE.items()
                 if cfg.tokens == tokens and cached_layout == layout and prepared.plan_slack is not None}
    if len(flags) != 1:
        raise ValueError(f'expected one prepared ECO routed scheduler, got {flags}')
    return flags.pop()


def prepared_peak_policy(layout, tokens):
    with COMPILE_LOCK:
        flags = {(p.peak_move, p.second_min_gain) for (cfg, cached_layout, *_), p in _CACHE.items()
                 if cfg.tokens == tokens and cached_layout == layout and p.plan_slack is not None}
    if len(flags) != 1:
        raise ValueError(f'expected one prepared ECO peak-move policy, got {flags}')
    return flags.pop()


def prepared_peak_move(layout, tokens):
    return prepared_peak_policy(layout, tokens)[0]


def prepared_routed_m(layout, tokens):
    with COMPILE_LOCK:
        heights = {variant.routed_m for (cfg, cached_layout, *_), variant in _CACHE.items()
                   if cfg.tokens == tokens and cached_layout == layout}
    if len(heights) != 1:
        raise ValueError(f"ambiguous prepared routed block height for {tokens} source rows: {heights}")
    return heights.pop()


def prepared_matrix_price(layout, tokens):
    """Report the mode and actual role-5 constexpr prepared for this measured batch."""
    with COMPILE_LOCK:
        prices = {
            (config.eco_cost_mode, prepared.plan_slack)
            for (config, cached_layout, *_), prepared in _CACHE.items()
            if config.tokens == tokens and cached_layout == layout and prepared.plan_slack is not None
        }
    if len(prices) != 1:
        raise ValueError(f'expected one prepared ECO price for {tokens} tokens, got {prices}')
    mode, slack = prices.pop()
    return dict(mode=mode, slack=slack)


def prepare_role_binaries(config, y, w1, w2, buffer, stats=None, context=None,
                          shared_l1_weights=None, shared_l2_weights=None):
    if torch.cuda.get_device_capability(y.device) != (9, 0):
        raise ValueError('SM90 CuTe GC requires compute capability 9.0')
    if context is None:
        context = get_context(plan_dispatch=bool(config.eco_logical_experts and config.plan_dispatch))
    # A prepared entry holds immutable configuration and cubins, never live
    # CUDA addresses. Resident JIT code does not need filesystem scans on each
    # call. CuTe resolves its compiler environment at initialization; identity
    # is audited on preparation/compilation misses, not by rescanning os.environ.
    key = (config, buffer.layout, stats is not None, context.dispatch_sms,
           context.compute_sms)
    prepared = _CACHE.get(key)
    if prepared is None:
        with COMPILE_LOCK:
            prepared = _CACHE.get(key)
            if prepared is None:
                schedule = get_sm90_role_config(config, context)
                identity = _compiler_identity('sm_90a')
                specs = _role_specs(config, buffer.layout, schedule, stats is not None)
                binaries = _get_or_compile_binaries(_binary_key(identity, specs), identity, specs)
                slack = next((kernel.eco_slack for kernel, launch in specs if launch[0] == 5), None)
                priority = next(k.tail_l1_priority for k, launch in specs if launch[0] == 2)
                plan_policy = next(((k.peak_move, k.second_min_gain) for k, launch in specs if launch[0] == 5), (False, 0))
                prepared = _Prepared(binaries, slack, schedule.tile_m, priority, *plan_policy)
                _CACHE[key] = prepared
    addresses = [buffer.buffer.data_ptr(), buffer.peer_table.data_ptr(), y.data_ptr(),
                 *(t.data_ptr() for t in (*w1, *w2)), 0 if stats is None else stats.data_ptr(),
                 *(t.data_ptr() for pair in (shared_l1_weights, shared_l2_weights) for t in pair)
                 ] if config.shared_experts else [buffer.buffer.data_ptr(), buffer.peer_table.data_ptr(), y.data_ptr(),
                 *(t.data_ptr() for t in (*w1, *w2)), 0 if stats is None else stats.data_ptr(), 0, 0, 0, 0]
    arguments = [*(ctypes.c_void_p(p) for p in addresses),
                 ctypes.c_uint32(buffer.rank_idx), ctypes.c_uint32(config.tokens),
                 ctypes.c_float(config.clamp)]
    return prepared.binaries, arguments


def launch_sm90_gc_moe(config, y, w1, w2, buffer, stats,
                       shared_l1_weights=None, shared_l2_weights=None):
    context = get_context(plan_dispatch=bool(config.eco_logical_experts and config.plan_dispatch))
    binaries, arguments = prepare_role_binaries(
        config, y, w1, w2, buffer, stats, context,
        shared_l1_weights, shared_l2_weights)
    context.launch(binaries, arguments)
