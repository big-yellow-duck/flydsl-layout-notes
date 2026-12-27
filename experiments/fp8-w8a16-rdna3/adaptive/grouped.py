"""Experimental N grouping for the 5120x6144 output projection."""

from adaptive import ROTATED_LAYOUT, Config, matmul_fp8, prepare
from once import OncePrepared

__all__ = ["matmul_fp8", "prepare_grouped"]

# Each split uses a wave per N group. Only the final FP32 reduction needs LDS.
# fmt: off
_OUTPUT = Config(
    name="reg2-n32-s4", block_m=64, block_n=64, stage_k=32,
    waves_m=1, waves_n=1, wave_groups_n=2, split_k=4, group_m=1,
    operand_path="registers", lds_mode="none", lds_buffer_stages=0,
    overlap=False, decode_order="even", stagger_k=0, dot=False,
)
# fmt: on


class Grouped(OncePrepared):
    def schedule(self, m):
        if (self.n, self.k) == (5120, 6144) and 32 < m <= 64:
            return _OUTPUT
        return super().schedule(m)


def prepare_grouped(b, *, rotated=False):
    """Pack once per matrix. All other shapes reuse the fixed reader."""
    w = prepare(b, ROTATED_LAYOUT if rotated else "8x512")
    return Grouped(w.data, w.n, w.k, w.layout)
