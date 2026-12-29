"""Keep each wave's activation fragments in registers and share decoded weights."""

from panels import valid


def layouts(shape, gate, tiles):
    h, i, _, _ = shape
    n, k = (i, h) if gate else (h, i)
    for gm in (16, 32, 48, 64):
        for gn in (16, 32) if gate else (16, 32, 64):
            if gn * gm * (2 if gate else 1) > 2048:
                continue
            for group in (2, 3, 4, 6, 8):
                for replicas in (1, 2, 4):
                    if replicas * group > 16 or gm * group > 256:
                        continue
                    if gn * replicas * (2 if gate else 1) > 128:
                        continue
                    if group == 6 and replicas != 1:
                        continue
                    for bk in (64, 128):
                        if bk > 64 and gm > 32:
                            continue
                        for bits in (0, 128, 64, 256):
                            if bits in (64, 256) and (
                                replicas > 1 or group not in (2, 4)
                            ):
                                continue
                            flags = (1 << 61) + 4612 + bits
                            cfg = gm * group, gn * replicas, bk, gm, gn, flags, 1
                            if valid(gate, n, k, cfg):
                                yield cfg
