"""Construct full-range BF16 pairs from four finite E4M3FN bytes."""

import flydsl.expr as fx
from direct import _perm


def _expand(word):
    mag = word & 0x7F7F7F7F
    idx = mag + (word & 0x08080808)
    hi_fix = _perm(0xFFFFFFFF, 0xF8F8F8C3, idx)
    lo_fix = _perm(0xEFDF8FBF, 0x0F5FEFFF, idx)
    normal_hi = ((word >> 4) & 0x07070707) + 0x3C3C3C3C
    hi = normal_hi ^ (word & fx.Uint32(0x80808080)) ^ hi_fix ^ fx.Uint32(0xFFFFFFFF)
    lo = ((word << 4) & fx.Uint32(0xF0F0F0F0)) ^ lo_fix ^ fx.Uint32(0xFFFFFFFF)
    # 0x7f and 0xff carry a NaN. Force exponent 255 and retain the nonzero mantissa.
    invalid = (mag + 0x01010101) & fx.Uint32(0x80808080)
    hi = hi | (invalid - (invalid >> 5))
    return _perm(hi, lo, 0x05010400), _perm(hi, lo, 0x07030602)
