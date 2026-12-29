"""Challenge each boundary with recombinations of neighboring schedules."""

from common import SHAPES
from extensions import BANDS

FINISH = 8191
SCHEDULE = 1 << 18


def options(table, model, m):
    _, _, experts, top = SHAPES[model]
    # Carry the route conversion and reduction with down, and the worklist and
    # input conversion with gate. The projections exchange sorted BF16 rows.
    # A fused gate that already writes FP8 has its own pairing constraints.
    neighbors = [1 << j for j in range(5, 14)]
    neighbors.sort(key=lambda size: abs(size.bit_length() - m.bit_length()))
    candidates = {}
    for size in neighbors:
        gate, down, direct, post = table[model, size][0]
        if direct or gate[0] == 1 or down[0] <= 1:
            continue
        if len(gate) == 7 and (gate[5] & BANDS or gate[6] >> 31 & 1):
            continue
        candidates[gate, down, post] = None
    primary = table[model, m][0]
    active = primary[3]
    # Include schedules from the neighboring capacity classes. Discard any
    # front that exceeds the limit on the number of routes it can hold.
    routes = m * top
    for j, (gate, _, prefix) in enumerate(candidates):
        for k, (_, down, tail) in enumerate(candidates):
            if j + k > 7:
                continue
            post = (prefix & ~FINISH) | (tail & FINISH)
            group, fields = divmod(post, SCHEDULE)
            if routes > 16384 and (group <= 16 or min(gate[0], down[0]) < 16):
                post = fields
            yield gate, down, False, post
            if len(down) == 7 and down[6] >> 27 & 1 and active % 16 == 1:
                continue
            if j + k <= 4:
                yield gate, down, False, active
            if j + k <= 2:
                yield gate, down, False, (active & ~FINISH) | (tail & FINISH)
                yield gate, down, False, (post & ~FINISH) | (active & FINISH)
                if routes <= 16384:
                    for threads in (512, 1024):
                        if threads < experts:
                            continue
                        # Fuse token encoding with a retained route list.
                        key = 15 if threads == 512 else 16
                        yield gate, down, False, key * SCHEDULE + fields
                if down[0] >= 16:
                    for width in (130, 132, 194, 210):
                        yield gate, down, False, (post & ~255) | width
