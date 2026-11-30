"""Exercise 32-bit upstream probe containment without a GPU."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/sm100"))
from glm53_natureal import CLOCK_MASK, rank_span_ns, summary_routed


def test_summary_containment():
    # Three EP8 calls cross timer rollover. Call 2 ends late on rank 7.
    # Call 3 starts early on rank 0 but has a shorter duration than whole MoE.
    start = CLOCK_MASK - 1000
    ticks = np.tile(np.array([CLOCK_MASK - start, CLOCK_MASK - start - 10,
                              CLOCK_MASK - start - 20, 999], np.uint32), (1, 3, 8, 1))
    marks = np.tile(np.array([CLOCK_MASK - start - 100, 500], np.uint32), (1, 3, 8, 1))
    marks[0, 1, 7, 1] = 1300
    marks[0, 2, 0] = [CLOCK_MASK - start + 11, 100]
    span = rank_span_ns(ticks)
    assert np.all(span == 2000) and span.dtype == np.int64
    routed, good, audit = summary_routed(ticks, marks, np.ones_like(span, dtype=bool), span)
    assert good.tolist() == [[True, False, False]]
    assert audit["valid_ep8_calls"] == 1 and audit["invalid_rank_records"] == 2
    assert audit["affected_with_visible_wrap"] == 2
    assert audit["max_late_finish_ns"] == 301 and audit["max_early_start_ns"] == 11
    assert audit["duration_exceeds_span"] == 1 and routed[0, 2, 0] < span[0, 2, 0]


if __name__ == "__main__":
    test_summary_containment()
