"""Static host tables for the Blackwell online unit planner."""
import numpy as np

from .meta_sm90 import COPIES_WORDS_PER_EXPERT, K_EMPTY, build_eco_meta, reorder_single_copy_first
from .unit_ref import unit_section


def build_eco_meta_sm100(phy, num_ranks, num_logical, *, canonical_scan=False, combine_masks=False):
    core = build_eco_meta(phy, num_ranks, num_logical)
    ordered, _ = reorder_single_copy_first(phy, num_ranks)
    if not np.array_equal(ordered, phy):
        raise ValueError("Blackwell ECO requires the active single-copy prefix on each rank")
    # Blackwell dispatch terminates the packed i16 copy list at -1.
    end = 16 + num_logical * COPIES_WORDS_PER_EXPERT
    copies = core[16:end].view(np.uint16)
    copies[copies == K_EMPTY] = 0xffff
    # The CUDA plan role uses int4 loads relative to meta + header[15].
    start = (len(core) + 3) // 4 * 4
    sections = [core, np.zeros(start - len(core), np.int32)]
    if canonical_scan:
        if num_logical % 8 or len(core) != start:
            raise ValueError("canonical scan requires aligned packed owner metadata")
        # Upstream canon_pk16 uses bit 15 for replicated logical experts and the
        # remaining bits for the first active physical slot in the installed placement.
        row = copies.reshape(num_logical, 2 * COPIES_WORDS_PER_EXPERT)
        owners = row[:, 0] | ((row[:, 1] < 0x8000).astype(np.uint16) << 15)
        sections.append(owners.view(np.int32))
        start += num_logical // 2
    core[15] = start
    unit = unit_section(phy, num_ranks, num_logical)
    sections.append(unit)
    if combine_masks:
        # Append to preserve every existing planner-table offset. A repeated
        # physical copy on the same rank contributes the same writer bit.
        if num_ranks > 32:
            raise ValueError("combine masks support up to 32 ranks")
        core[14] = start + len(unit)
        masks = np.zeros(num_logical, dtype=np.uint32)
        bits = np.left_shift(np.uint32(1), np.arange(num_ranks, dtype=np.uint32))
        np.bitwise_or.at(masks, ordered, np.repeat(bits, len(ordered) // num_ranks))
        sections.append(masks.view(np.int32))
    return np.concatenate(sections)
