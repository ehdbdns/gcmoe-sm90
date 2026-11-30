"""Read existing SM90 device rings for native, independently generated decode."""
import json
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
    sample_index_pair = os.getenv("SM90_SELF_ROUTE_PAIR") == "1" or os.getenv("SM90_DISPATCH_TABLE_PAIR") == "1"

    @torch.inference_mode()
    def begin(self, phase):
        buf = get_buffer()
        first = int(buf.header[0].item())
        if (first - 1) % buf.layout.n_layers:
            raise ValueError(f"unaligned decode epoch {first}")
        buf.live_first = first
        if hasattr(buf, "replica_pair"):
            buf.replica_pair_replay = os.getenv("SM90_PAIR_REPLAY", str(int(buf.layout.static_replicas))) == "1"
            buf.replica_pair.begin(os.environ["SM90_REPLICA_BASE"], phase, buf.rank_idx,
                                   replay=buf.replica_pair_replay)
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
        if phase == "stats" and os.getenv("SM90_LIVE_24") == "1" and os.environ["GC_MOE_MATRIX_ARM"] == "vanilla":
            # Native placement is fixed. This arm only needs the measurement window's counts.
            return True
        epochs = torch.arange(buf.live_first, buf.live_first + calls, device=buf.buffer.device)
        ring = buf.placement_history
        rows = ring.index_select(0, epochs % len(ring))
        if not torch.equal(rows[:, -1], epochs) or (rows[:, :-1] < 0).any().item():
            raise ValueError("invalid per-slot device history")
        counts = rows[:, :-1].contiguous()
        if hasattr(buf, "replica_pair"):
            if offset != 0 or steps != 1000:
                raise ValueError("H20 replica comparison requires a single full phase")
            buf.replica_pair.finish(directory, phase, buf.rank_idx, replay=buf.replica_pair_replay)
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
        if sample_index_pair:
            # The last completed MoE layer still owns these compact valid rows.
            # Read actual pull metadata and weights after the timed window.
            n = counts[-1].long()
            slot = torch.arange(len(n), device=n.device).repeat_interleave(n)
            row = torch.arange(len(slot), device=n.device) - (n.cumsum(0) - n)[slot]
            if buf.layout.dispatch_tables:
                gen = (buf.live_first + calls - 1) % 2
                np.save(Path(directory) / f"source-counts-r{buf.rank_idx}.npy",
                        buf.dispatch_counts[gen].cpu().numpy(), allow_pickle=False)
            np.savez(Path(directory) / f"last-pulls-r{buf.rank_idx}.npz",
                     source_ids=buf.replica_pair.ids[-1].cpu().numpy(),
                     source_weights=buf.replica_pair.weights[-1].cpu().numpy(),
                     slots=slot.cpu().numpy(), meta=buf.route_meta[slot, row].cpu().numpy(),
                     weights=buf.route_weight[slot, row].cpu().numpy())
        if hasattr(buf, "replica_pair"):
            np.savez(Path(directory) / f"final-plan-r{buf.rank_idx}.npz",
                     quota=buf.eco_quota.cpu().numpy(), start=buf.eco_quota_start.cpu().numpy(),
                     state=buf.eco_state.cpu().numpy())
            tail = epochs[-240:]
            marks = buf.eco_tl.reshape(256, 21).index_select(0, tail % 256)
            if not torch.equal(marks[:, 0], tail.to(marks.dtype)):
                raise ValueError("stale plan stage timestamps in last six decode steps")
            np.save(Path(directory) / f"plan-stages-r{buf.rank_idx}.npy", marks[:, 2:8].cpu().numpy())
        if buf.eco:
            data["auction"] = buf.auction_counts.index_select(0, idx).cpu().numpy()
            if buf.layout.auction_granularity_audit and torch.count_nonzero(buf.auction_small.index_select(0, idx)).item():
                raise ValueError("whole-block run accepted a sub-block bid")
        np.savez(Path(directory) / f"s{offset:04}-r{buf.rank_idx}.npz", **data)
        return True

    @torch.inference_mode()
    def sample_start(self):
        buf = get_buffer()
        first = int(buf.header[0].item())
        if (first - 1) % buf.layout.n_layers:
            raise ValueError("sample does not start at layer zero")
        if sample_index_pair:
            # Force both post-window diagnostic replays to consume step 1000's bank.
            buf.replica_pair.cursor.fill_(buf.replica_pair.calls - buf.layout.n_layers)
            buf.replica_pair.replay.fill_(True)
        if buf.layout.eager_combine:
            buf.combine_audit.zero_()
        buf.sample_count.zero_()
        buf.sample_roles[:, 0].fill_(torch.iinfo(torch.int64).max)
        buf.sample_roles[:, 1].zero_()
        buf.sample_pull_end.zero_()
        epoch = first + 8  # zero-based layer 8 in the next decode
        if buf.layout.first_pull_sample:
            # The 40,000-call ring wraps at the extra replay. Its previous
            # measurement is already on disk; prime just the sampled origin.
            buf.long_clocks[epoch % len(buf.long_clocks), 0].fill_(-1)
        buf.sample_epoch.fill_(epoch)
        torch.cuda.synchronize()
        buf.stop_sample_replay_count = count_graph_replays(buf, 8 * int(os.environ["GC_MOE_SOURCE_BATCH"]))
        return epoch

    @torch.inference_mode()
    def sample_stop(self):
        buf = get_buffer()
        torch.cuda.synchronize()
        buf.stop_sample_replay_count()
        if sample_index_pair:
            buf.replica_pair.replay.fill_(False)
        buf.sample_epoch.zero_()
        return buf.full_replays

    @torch.inference_mode()
    def sample_end(self, epoch, directory):
        buf = get_buffer()
        if int(buf.header[0].item()) != epoch - 8 + buf.layout.n_layers:
            raise ValueError("sample must cover one full 40-layer replay")
        n = int(buf.sample_count.item())
        if not 0 <= n <= len(buf.sample_tiles):
            raise ValueError("sample tile buffer overflow")
        if int(buf.pull_tl.view(256, -1)[epoch % 256, 0].item()) != epoch:
            raise ValueError("sample slot counts belong to a different epoch")
        extra = {}
        if buf.layout.eager_combine:
            checked, different, nonfinite = buf.combine_audit.cpu().tolist()
            audit = dict(rank=buf.rank_idx, layer=buf.layout.n_layers - 1,
                         checked=checked, different=different, nonfinite=nonfinite)
            (Path(directory) / f"combine-audit-r{buf.rank_idx}.json").write_text(json.dumps(audit))
            if [checked, different, nonfinite] != [int(os.environ["GC_MOE_SOURCE_BATCH"]) * buf.layout.hidden, 0, 0]:
                raise ValueError(f"combine output differs from ordered BF16 reference: {audit}")
        if buf.layout.first_pull_sample:
            extra["graph_start_ns"] = int(buf.long_clocks[epoch % len(buf.long_clocks), 0].item())
        if sample_index_pair:
            ticks = buf.pull_tl.view(256, -1)[epoch % 256]
            extra["exchange_ticks_us"] = ticks[20:22].cpu().numpy()
        np.savez(Path(directory) / f"sample-r{buf.rank_idx}.npz", epoch=epoch, **extra,
                 roles=buf.sample_roles.cpu().numpy(), tiles=buf.sample_tiles[:n].cpu().numpy(),
                 counts=buf.profile_slot_counts[epoch % 256].cpu().numpy(), pull_end=int(buf.sample_pull_end.item()))
        return True

    def setup(self):
        from gc_moe.jit_kernels.impls.sm90_fp8_fp4_gc_moe import (
            prepared_matrix_price, prepared_peak_policy, prepared_routed_m, prepared_split_geometry, prepared_tail_l1_priority)
        buf = get_buffer()
        size = int(os.environ["GC_MOE_SOURCE_BATCH"])
        out = dict(rank=int(buf.rank_idx), slots=buf.physical // 8, m=prepared_routed_m(buf.layout, size),
                   geometry=prepared_split_geometry(buf.layout, size), ready_clocks=buf.layout.ready_clocks)
        if os.getenv("SM90_LIVE_24") == "1":
            out["launch_order"] = list(out["geometry"])
        if buf.layout.main_table_only:
            out.update(static_replicas=buf.layout.static_replicas, self_route=buf.layout.self_route,
                       dispatch_tables=buf.layout.dispatch_tables, eager_combine=buf.layout.eager_combine,
                       capacity=buf.num_max_tokens_per_rank, workspace_bytes=buf.layout.nbytes)
        if hasattr(buf, "replica_pair"):
            if buf.layout.eager_combine:
                out["eager_combine"] = True
            out["static_replicas"] = buf.layout.static_replicas
            if sample_index_pair:
                out["self_route"] = buf.layout.self_route
            if buf.layout.first_pull_sample:
                out["dispatch_tables"] = buf.layout.dispatch_tables
        if buf.eco:
            peak_move, second_min_gain = prepared_peak_policy(buf.layout, size)
            out.update(price=prepared_matrix_price(buf.layout, size), peak_move=peak_move, second_min_gain=second_min_gain,
                       tail_l1=prepared_tail_l1_priority(buf.layout, size))
        return out

    worker._gc_live_begin = begin
    worker._gc_live_end = end
    worker._gc_live_setup = setup
    worker._gc_live_sample_start = sample_start
    worker._gc_live_sample_stop = sample_stop
    worker._gc_live_sample_end = sample_end
