"""Check post-pull idle intervals against complete, independently identifiable rank samples."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "scripts/sm90"), str(root / "integration")]
from live_bs_receipt import longest_gap, sample


def test_sample():
    assert longest_gap([(100, 140), (120, 160), (200, 240)], 180) == .020
    assert longest_gap([(100, 140), (200, 240)], 250) == 0
    first = 100_000
    epoch = 49
    setups = []
    counts = np.zeros(56, dtype=np.int32)
    counts[0] = 192
    tiles = []
    for i in range(12 * 38):
        start = first + 1_000*i + (12_000 if i >= 228 else 0)
        tiles.append((i % 2, start, start + 1_000))
    roles = np.zeros((10, 2), dtype=np.int64)
    order = [4, 9, 5, 1, 8, 2, 3]
    for index, role in enumerate(order):
        roles[role] = [first + index*100, first + (index + 10)*100]
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        (out/"sample.json").write_text(json.dumps(dict(epoch=epoch, layer=8)))
        for r in range(8):
            setups.append(dict(rank=r, m=16, slots=56, geometry={"2": [144, 384]}, launch_order=order))
            np.savez(out/f"sample-r{r}.npz", roles=roles, tiles=tiles, counts=counts,
                     epoch=epoch, pull_end=first+3_000)
        run = dict(setup=setups, global_streams=256)
        for row in sample(out, run)["ranks"]:
            assert row["max_all_ctas_idle_us"] == 12 and row["max_cta_gap_us"] == 13
            assert row["ctas_with_gap_ge10us"] == 2 and row["dispatch_minus_shared_us"] == .1
            assert abs(row["shared_exchange_plan_overlap_us"] - .8) < 1e-9
        np.savez(out/"sample-r7.npz", roles=roles, tiles=tiles[:-1], counts=counts,
                 epoch=epoch, pull_end=first+3_000)
        try:
            sample(out, run)
        except ValueError as exc:
            assert "incomplete tile sample on rank 7" in str(exc)
        else:
            raise AssertionError("missing tile accepted as evidence")


if __name__ == "__main__":
    test_sample()
    print("SM90 post-pull sample checks passed")
