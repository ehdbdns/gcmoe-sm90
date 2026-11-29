"""Read existing SM90 device rings for native, independently generated decode."""
import os
from pathlib import Path

import numpy as np
import torch

from sm90_eight import count_graph_replays


def placement_demand(buf, origin, experts):
    # Each segment retains only successful, full decode calls. Prefill and
    # discarded partial steps never enter DeepInfer's per-step peak objective.
    counts = torch.cat(buf.live_stats).reshape(1000, 40, -1)
    buf.live_stats.clear()
    width = counts.shape[-1]
    slots = origin[:, buf.rank_idx * width:(buf.rank_idx + 1) * width].long()
    hist = counts.new_zeros((1000, 40, experts))
    return hist.scatter_add_(2, slots.expand_as(counts), counts)


def register_live_rpc(worker, get_buffer):
    @torch.inference_mode()
    def begin(self, phase):
        buf = get_buffer()
        first = int(buf.header[0].item())
        if (first - 1) % buf.layout.n_layers:
            raise ValueError(f"unaligned decode epoch {first}")
        buf.live_first = first
        if phase == "measure":
            if buf.layout.ready_clocks:
                buf.ready_clocks.zero_()
            buf.long_clocks.zero_()
            buf.long_clocks[:, :2].fill_(-1)
        buf.live_stop = count_graph_replays(buf, 8 * int(os.environ["GC_MOE_SOURCE_BATCH"]))
        return first

    @torch.inference_mode()
    def end(self, phase, steps, directory, offset):
        buf = get_buffer()
        buf.live_stop()
        if steps == 0:  # The scheduler could not keep this segment full.
            return None
        calls = steps * buf.layout.n_layers
        if buf.full_replays != steps or int(buf.header[0].item()) != buf.live_first + calls:
            raise ValueError("full-batch replay count or MoE epoch count differs")
        epochs = torch.arange(buf.live_first, buf.live_first + calls, device=buf.buffer.device)
        ring = buf.placement_history
        rows = ring.index_select(0, epochs % len(ring))
        if not torch.equal(rows[:, -1], epochs) or (rows[:, :-1] < 0).any().item():
            raise ValueError("invalid per-slot device history")
        counts = rows[:, :-1].contiguous()
        if phase == "stats":
            if os.environ["GC_MOE_MATRIX_ARM"] != "vanilla":
                if offset == 0:
                    buf.live_stats = []
                buf.live_stats.append(counts)
            return True
        idx = epochs % len(buf.long_clocks)
        clocks = buf.long_clocks.index_select(0, idx)
        if not torch.equal(clocks[:, 4], epochs):
            raise ValueError("stale clock records")
        data = dict(counts=counts.cpu().numpy(), clocks=clocks.cpu().numpy())
        if buf.layout.ready_clocks:
            data["ready"] = buf.ready_clocks.index_select(0, idx).cpu().numpy()
            if offset == 0 and buf.rank_idx == 0:
                np.save(Path(directory) / "installed-slots.npy", buf.slot_logical.cpu().numpy(), allow_pickle=False)
        if buf.eco:
            data["auction"] = buf.auction_counts.index_select(0, idx).cpu().numpy()
            if torch.count_nonzero(buf.auction_small.index_select(0, idx)).item():
                raise ValueError("whole-block run accepted a sub-block bid")
        np.savez(Path(directory) / f"s{offset:04}-r{buf.rank_idx}.npz", **data)
        return True

    def setup(self):
        from gc_moe.jit_kernels.impls.sm90_fp8_fp4_gc_moe import (
            prepared_matrix_price, prepared_peak_policy, prepared_routed_m, prepared_split_geometry, prepared_tail_l1_priority)
        buf = get_buffer()
        size = int(os.environ["GC_MOE_SOURCE_BATCH"])
        out = dict(rank=int(buf.rank_idx), slots=buf.physical // 8, m=prepared_routed_m(buf.layout, size),
                   geometry=prepared_split_geometry(buf.layout, size), ready_clocks=buf.layout.ready_clocks)
        if buf.eco:
            peak_move, second_min_gain = prepared_peak_policy(buf.layout, size)
            out.update(price=prepared_matrix_price(buf.layout, size), peak_move=peak_move, second_min_gain=second_min_gain,
                       tail_l1=prepared_tail_l1_priority(buf.layout, size))
        return out

    worker._gc_live_begin = begin
    worker._gc_live_end = end
    worker._gc_live_setup = setup
