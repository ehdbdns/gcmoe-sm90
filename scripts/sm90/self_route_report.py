"""Verify routed rows and export the H20 receiver-self-route sample on the CPU."""
import json

import numpy as np


def check_pulls(directory, placement, check_count_table=False):
    """Read the final measured layer's actual routed rows, including gate weights."""
    with_inputs = []
    for rank in range(8):
        with np.load(directory / f"last-pulls-r{rank}.npz", allow_pickle=False) as z:
            with_inputs.append({name: z[name] for name in ("source_ids", "source_weights", "slots", "meta", "weights")})
    ids = np.stack([r["source_ids"] for r in with_inputs])
    weights = np.stack([r["source_weights"] for r in with_inputs])
    if ids.shape != (8, 64, 6) or weights.shape != ids.shape:
        raise ValueError("expected per-source top-6 inputs for 64 streams")
    if check_count_table:
        logical_counts = np.stack([np.bincount(row[row >= 0], minlength=384) for row in ids], axis=1)
        for rank, slots in enumerate(placement):
            panel = np.load(directory / f"source-counts-r{rank}.npy", allow_pickle=False)
            np.testing.assert_array_equal(panel, logical_counts[slots])
    tickets = []
    for dest, data in enumerate(with_inputs):
        src, token, gate = data["meta"].T
        slots = data["slots"]
        if (len(slots) != len(src) or np.any((slots < 0) | (slots >= 56)) or np.any((src < 0) | (src >= 8))
                or np.any((token < 0) | (token >= 64)) or np.any((gate < 0) | (gate >= 6))):
            raise ValueError(f"out-of-range pull coordinate on rank {dest}")
        np.testing.assert_array_equal(placement[dest, slots], ids[src, token, gate])
        np.testing.assert_array_equal(data["weights"].view(np.uint32), weights[src, token, gate].view(np.uint32))
        tickets.append((src * 64 + token) * 6 + gate)
    np.testing.assert_array_equal(np.sort(np.concatenate(tickets)), np.arange(ids.size))
    return ids.size


def write_traces(directory, dest, setup, receiver, first_pull=False):
    """Sampled device intervals in microseconds relative to each rank's own graph start."""
    roles = {4: "shared GEMM L1", 9: "self-route index build" if receiver else "source index exchange",
             5: "ECO plan", 1: "dispatch / token pull", 8: "shared GEMM L2", 3: "combine"}
    kernel, tiles, rank_counts = [], [], []
    for rank in range(8):
        with np.load(directory / f"sample-r{rank}.npz", allow_pickle=False) as z:
            spans, work, counts = z["roles"], z["tiles"], z["counts"].astype(np.int64)
            origin = (int(z["graph_start_ns"]) if first_pull
                      else min(int(spans[role, 0]) for role in roles))
            if origin <= 0:
                raise ValueError(f"missing graph origin on rank {rank}")
            begin, end = map(int, z["exchange_ticks_us"])
            exchange_us = (end - begin) & 0xffffffff
            if exchange_us > 1_000_000:
                raise ValueError(f"invalid exchange timestamps on rank {rank}")
        def span(track, name, start, end):
            if not origin <= start <= end:
                raise ValueError(f"invalid GPU clocks on rank {rank}: {name}")
            return dict(ph="X", pid=rank, tid=track, name=name, ts=(int(start)-origin)/1000,
                        dur=(int(end)-int(start))/1000, args=dict(rank=rank, layer=8))
        for role, name in roles.items():
            kernel.append(span(f"role {role}", name, *spans[role]))
        if first_pull and counts.sum():
            # Role zero has no kernel. Its first sample word is the earliest
            # activation TMA issue on this rank, in device globaltimer ns.
            issue = int(spans[0, 0])
            if not int(spans[1, 0]) <= issue <= int(spans[1, 1]):
                raise ValueError(f"missing or invalid first token TMA on rank {rank}")
            kernel.append(dict(ph="i", s="t", pid=rank, tid="role 1", name="first token TMA",
                               ts=(issue-origin)/1000, args=dict(rank=rank, layer=8)))
        if len(work):
            kernel.append(span("routed", "routed GEMM", work[:, 1].min(), work[:, 2].max()))
        for cta, start, end in work:
            tiles.append(span(f"compute CTA {cta}", "routed tile", start, end))
        m = setup[rank]["m"]
        rank_counts.append(dict(rank=rank, exchange_us=exchange_us,
                                first_routed_us=(int(work[:, 1].min())-origin)/1000 if len(work) else None,
                                slot_counts=counts.tolist(), tokens=int(counts.sum()),
                                m_blocks=int(((counts+m-1)//m).sum()), active_slots=int((counts>0).sum())))
        if first_pull:
            rank_counts[-1]["first_pull_us"] = (issue-origin)/1000 if counts.sum() else None
    for name, records in (("kernel", kernel), ("absolute", kernel + tiles)):
        (dest / f"layer08.{name}.perfetto.json").write_text(json.dumps({"traceEvents": records}, separators=(",", ":")))
    (dest / "layer08.ranks.json").write_text(json.dumps(rank_counts, indent=2))
    return rank_counts
