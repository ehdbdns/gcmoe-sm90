"""H20 legacy upstream M selection for the supported per-source workloads."""
SLOT_BUDGETS = {"vanilla": 0, "rr": 1, "eco8": 8, "eco12": 12}
SIZES = (8, 16, 32, 64, 128, 256, 512, 1024)


def routed_m(local):
    if local not in SIZES:
        raise ValueError(f"unsupported local H20 batch {local}")
    if local < 32:
        return 8
    rows_per_expert = local * 8 * 6 / 384
    return 16 if rows_per_expert <= 12 else (32 if rows_per_expert <= 24 else 64)


def run_local_moe(group, rank, batch, output, hidden, weights, ids, run, *, pad_tail=False):
    if group.world_size != 8 or group.rank_in_group != rank:
        raise ValueError("source-sharded EP8 requires identical TP and EP rank order")
    rows = output.shape[0]
    if any(x.shape[0] != rows for x in (hidden, weights, ids)):
        raise ValueError("hidden, routes and output must share the full ordered TP batch")
    if rows != 8 * batch and not (pad_tail and rows > 0 and batch == (rows + 7) // 8):
        raise ValueError("unexpected TP row count for this EP8 shard")

    def source(x):
        start, end = rank * batch, (rank + 1) * batch
        if end <= rows:
            return x[start:end]
        # Only used outside formal full decode. Keep equal collective sizes,
        # using valid rows/route IDs; discard padded outputs after the gather.
        import torch
        real = x[start:rows]
        return torch.cat((real, x[-1:].expand(batch - len(real), *x.shape[1:])))

    result = output.new_empty((batch, *output.shape[1:]))
    run(result, source(hidden), source(weights), source(ids))
    gathered = group.all_gather(result, dim=0)
    output.copy_(gathered[:rows] if pad_tail else gathered)
