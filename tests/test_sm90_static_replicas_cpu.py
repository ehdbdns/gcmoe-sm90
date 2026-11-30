"""Exercise the H20 placement index and the paired route recorder without CUDA."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source"), str(ROOT / "integration")]
from gc_moe.eco.meta_sm90 import install_into_buffer
from gc_moe.eco.unit_ref import UnitPlanner
from gc_moe.layout.sm90_gc_moe import SM90GCBufferLayout
from sm90_replica_pair import ReplicaPairRoutes


def test_index():
    ranks, experts, physical = 8, 32, 48
    rng = np.random.default_rng(4101)
    # Expert zero has eight active copies and a passive slot on rank zero.
    first = np.array([0, 0, 1, 2, 3, 4] + [v for r in range(1, 8) for v in
                     [0, *(1 + ((4 + 5*(r-1) + j) % 31) for j in range(5))]])
    layers = np.stack([first, rng.permutation(first)])
    args = (ranks, experts, 128, 6, 512, 256, 0, physical, True)
    with patch.dict(os.environ, GC_MOE_LAYERS="2", GC_MOE_ECO_PER_LAYER="1", GC_MOE_SM90_STATIC_REPLICAS="0"):
        off = SM90GCBufferLayout(*args)
        with patch.dict(os.environ, GC_MOE_SM90_STATIC_REPLICAS="1"):
            on = SM90GCBufferLayout(*args)
    with patch.dict(os.environ, GC_MOE_LAYERS="2", GC_MOE_ECO_PER_LAYER="1"):
        os.environ.pop("GC_MOE_SM90_STATIC_REPLICAS", None)
        default = SM90GCBufferLayout(*args)
        assert default == on and not default.self_route
        assert not default.dispatch_tables
        with patch.dict(os.environ, GC_MOE_SM90_DISPATCH_TABLES="1"):
            dispatch = SM90GCBufferLayout(*args)
            assert dispatch.views["dispatch_counts"].shape == (2, physical // ranks, ranks)
            assert all(dispatch.views[k] == v for k, v in default.views.items())
        with patch.dict(os.environ, GC_MOE_SM90_SELF_ROUTE="1"):
            receiver = SM90GCBufferLayout(*args)
            assert receiver.static_replicas and receiver.self_route
            assert receiver.views["self_route_counts"].shape == (physical // 8, 8)
            assert all(receiver.views[k] == v for k, v in default.views.items())
    assert off != on and "eco_replica_index" not in off.views
    assert all(on.views[k] == v for k, v in off.views.items())
    assert on.views["eco_replica_index"].offset >= off.nbytes
    with patch.dict(os.environ, GC_MOE_LAYERS="2", GC_MOE_ECO_PER_LAYER="1", GC_MOE_SM90_EAGER_COMBINE="0"):
        common = (*args[:6], 1, *args[7:])
        standard = SM90GCBufferLayout(*common)
        with patch.dict(os.environ, GC_MOE_SM90_EAGER_COMBINE="1"):
            candidate = SM90GCBufferLayout(*common)
        assert candidate.eager_combine and not standard.eager_combine
        assert all(candidate.views[k] == v for k, v in standard.views.items())
        assert candidate.views["combine_writer_mask"].shape == (2, experts)
    buf = SimpleNamespace(layout=candidate, physical=physical,
        combine_writer_mask=torch.empty((2, experts), dtype=torch.int32),
        eco_meta=torch.empty(on.views["eco_meta"].shape, dtype=torch.int32),
        eco_replica_index=torch.empty(on.views["eco_replica_index"].shape, dtype=torch.int32),
        eco_state=torch.ones((2, 2*physical), dtype=torch.int32))
    for maps in (layers, layers[::-1], np.stack([first]*2)):
        buf.eco_state.fill_(1)
        install_into_buffer(buf, maps, ranks, experts)
        assert not buf.eco_state.any()
        for ids, masks in zip(maps, buf.combine_writer_mask.numpy()):
            owners = ids.reshape(ranks, -1)
            expected = [sum(1 << rank for rank, local in enumerate(owners) if e in local)
                        for e in range(experts)]
            np.testing.assert_array_equal(masks, expected)
        for phy, index in zip(maps, buf.eco_replica_index.numpy()):
            ref = UnitPlanner(phy, ranks, experts, block_m=16, wb=26, wa=1)
            planner = UnitPlanner(phy, ranks, experts, block_m=16, wb=26, wa=1)
            desc, slots, flags = index[:experts], index[experts:experts+physical], index[-physical:]
            start, count = desc >> 8, desc & 255
            n = experts + physical
            rep = index[n+1:n+1+index[n]]
            assert rep.tolist() == list(ref.copies)
            planner.copies = {e: slots[start[e]:start[e]+count[e]].tolist() for e in rep}
            planner.active = (flags >> 16).astype(bool)
            planner.slot_of = slots[start]
            assert np.array_equal(flags & 65535, phy)
            assert planner.copies == ref.copies and np.array_equal(planner.active, ref.active)
            assert np.array_equal(planner.slot_of, ref.slot_of)
            prev_a = prev_b = None
            for demand in (rng.integers(0, 128, experts), np.zeros(experts, dtype=int),
                           rng.integers(0, 128, experts), rng.integers(0, 128, experts)):
                a = ref.plan(demand, prev_a)
                b = planner.plan(demand, prev_b)
                np.testing.assert_array_equal(a, b)
                prev_a, prev_b = (a, demand), (b, demand)


def test_route_pair():
    with TemporaryDirectory() as temp:
        base, new = Path(temp) / "scan", Path(temp) / "static"
        base.mkdir()
        new.mkdir()
        bank = ReplicaPairRoutes("cpu", 2, 2, layers=3, steps=2)
        ids = torch.arange(4, dtype=torch.long).reshape(2, 2)
        for phase, offset in (("stats", 7), ("measure", 13)):
            for replay, dest in ((False, base), (True, new)):
                bank.begin(base, phase, 3, replay)
                for i in range(6):
                    source = ids + offset + i
                    live = source + 9 if replay else source
                    pair = bank.select(live, live.float()/31, i % 3)
                    torch.testing.assert_close(pair[0].long(), source)
                    torch.testing.assert_close(pair[1], source.float()/31)
                bank.finish(dest, phase, 3, replay)
            filename = f"{phase}-route-hashes-r3.json"
            assert (base/filename).read_bytes() == (new/filename).read_bytes()


if __name__ == "__main__":
    test_index()
    test_route_pair()
    print("SM90 static replicas: index, cold/warm quotas and paired route bank PASS")
