"""Select measured gfx1151 schedules or the portable fixed-panel policy."""

from adaptive import Config, matmul_fp8, prepare
from gfx1151 import prepare_once, supports
from grouped import Grouped

__all__ = ["matmul_fp8", "prepare_tuned"]


# fmt: off
_SHARED = Config(
    name="shared32", block_m=32, block_n=16, stage_k=64,
    waves_m=1, waves_n=1, wave_groups_n=1, split_k=4, group_m=1,
    operand_path="shared", lds_mode="swizzle", lds_buffer_stages=1,
    overlap=False, decode_order="even", stagger_k=0, dot=False,
    left_cache_modifier=0, right_cache_modifier=0, k_unroll=1,
    prefetch="none", grid_split=False, tail_width=1,
)
# fmt: on


class Tuned(Grouped):
    def schedule(self, m):
        if (self.n, self.k) == (16384, 5120) and 17 <= m <= 32:
            return _SHARED
        return super().schedule(m)


def prepare_shared(b):
    """Keep one ordinary E4M3FN buffer for all row counts."""
    w = prepare(b, "8x512")
    return Tuned(w.data, w.n, w.k, w.layout)


def prepare_tuned(b):
    """Use one persistent weight buffer for all activation row counts."""
    return prepare_once(b) if supports(b) else prepare_shared(b)
