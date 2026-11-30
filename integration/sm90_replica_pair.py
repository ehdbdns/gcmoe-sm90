"""Device-resident routing inputs for the two H20 ECO planner variants."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


class ReplicaPairRoutes:
    def __init__(self, device, batch, topk, layers, steps=1000):
        self.layers = layers
        self.calls = steps * layers
        shape = (self.calls, batch, topk)
        self.ids = torch.zeros(shape, dtype=torch.int32, device=device)
        self.weights = torch.zeros(shape, dtype=torch.float32, device=device)
        self.tags = torch.full((self.calls,), -1, dtype=torch.int32, device=device)
        self.cursor = torch.zeros(1, dtype=torch.long, device=device)
        self.index = torch.zeros_like(self.cursor)
        self.replay = torch.zeros((), dtype=torch.bool, device=device)

    def select(self, ids, weights, layer):
        # Capture the same operations in both graphs. The measured MoE device
        # interval starts after supplying these source-local inputs to GC.
        torch.remainder(self.cursor, self.calls, out=self.index)
        self.tags.index_fill_(0, self.index, layer)
        selected = []
        for bank, live in ((self.ids, ids), (self.weights, weights)):
            saved = bank.index_select(0, self.index)
            item = torch.where(self.replay, saved, live.reshape_as(saved).to(bank.dtype))
            bank.index_copy_(0, self.index, item)
            selected.append(item[0])
        self.cursor.add_(1)
        return selected

    def begin(self, bank, phase, rank, replay):
        if replay:
            with np.load(Path(bank) / f'{phase}-routes-r{rank}.npz', allow_pickle=False) as archive:
                for key in ('ids', 'weights'):
                    target = getattr(self, key)
                    src = torch.from_numpy(archive[key])
                    if target.shape != src.shape or target.dtype != src.dtype:
                        raise ValueError(f'incompatible {phase} rank {rank} route {key}')
                    target.copy_(src)
        self.cursor.zero_()
        self.tags.fill_(-1)
        self.replay.fill_(replay)

    def finish(self, directory, phase, rank, replay):
        if self.cursor.item() != self.calls or not np.array_equal(
                self.tags.cpu().numpy(), np.arange(self.calls) % self.layers):
            raise ValueError(f'{phase} rank {rank}: missing or misordered routing inputs')
        self.replay.fill_(False)
        arrays = {k: getattr(self, k).cpu().numpy() for k in ('ids', 'weights')}
        if not replay:
            path = Path(directory) / f'{phase}-routes-r{rank}.npz'
            temp = path.with_suffix('.tmp.npz')
            np.savez(temp, **arrays)
            temp.replace(path)
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in arrays.items()}
        (Path(directory) / f'{phase}-route-hashes-r{rank}.json').write_text(json.dumps(hashes))
