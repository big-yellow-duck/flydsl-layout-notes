"""Reuse a shared A tile while each wave keeps its weights in registers."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i, _, _ = shape
    n, k = (i, h) if gate else (h, i)
    for gm in (16, 32, 48, 64):
        for gn in (16,) if gate else (16, 32):
            for waves in (2, 4, 8, 16):
                bn = gn * waves
                if n % bn:
                    continue
                for bk in (64, 128):
                    if bk > 64 and (gm > 32 or waves < 4):
                        continue
                    if gm == 64 and waves == 2:
                        continue
                    for mode in (1, 2, 3):
                        for load, flags in ((0, 4612), (1, 6660), (6, 4868)):
                            if load == 0 and waves != 4:
                                continue
                            cfg = (
                                gm,
                                bn,
                                bk,
                                gm,
                                gn,
                                flags,
                                1 + (mode << 9) + (load << 11),
                            )
                            if valid(gate, n, k, cfg):
                                yield cfg
