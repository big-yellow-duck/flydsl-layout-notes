"""Redistribute only the live rows of vectors at a shorter final K panel."""

from common import RESULTS, SHAPES
from extensions import BANDS, carry_store
from panels import valid
from rank import projections
from tune import rows


def modes(k):
    for mask in range(1, 8):
        # An eight-byte scale read requires every row stride to be aligned.
        if (mask & 1) and k % 128:
            continue
        yield mask


def candidates(model, m):
    h, i = SHAPES[model][:2]
    measured = projections([RESULTS / "ragged.jsonl"])
    yield from measured.get((model, m, "down"), [])[:8]
    for bm, bn, gn in (
        (32, 64, 16),
        (48, 128, 32),
        (32, 128, 32),
        (48, 64, 16),
        (64, 64, 16),
    ):
        for mode, policy in ((80, 5), (76, 5)):
            f = 4612 | (mode << 47) | (policy << 30)
            if mode == 76:
                f |= 256
            tile = bm, bn, 256, 16, gn, f, 1
            if valid(False, h, i + (-i % 256), tile):
                yield tile


def configurations(model, m):
    k = SHAPES[model][1]
    for tile in dict.fromkeys(candidates(model, m)):
        if not k % tile[2]:
            continue
        for mask in modes(k):
            for output in (0, 1 << 17):
                yield *tile[:5], tile[5] | output, 1 | (mask << 109)


def layouts(shape, gate, tiles):
    if gate or shape[1] % 256 == 0:
        return
    model = next(name for name, dims in SHAPES.items() if dims == shape)
    for m in (64, 128, 256, 512, 1024):
        yield from configurations(model, m)


def options(table, model, m):
    gate, down, direct, post = table[model, m][1]
    if direct or SHAPES[model][1] % 256 == 0 or (len(down) == 7 and down[5] & BANDS):
        return
    compiled = {
        tuple(r["config"]): not (
            r["vgpr_spill_count"]
            or r["sgpr_spill_count"]
            or r["private_segment_fixed_size"]
        )
        for r in rows(RESULTS / "fringe-isa.jsonl")
        if r.get("model") == model
    }
    for proposed in configurations(model, m):
        if compiled[proposed]:
            yield gate, proposed, False, post
            if len(down) == 7 and not (proposed[5] ^ down[5]) & (1 << 17):
                yield gate, carry_store(proposed, down), False, post


def probes(model):
    k = SHAPES[model][1]
    gate = 64, 64, 128, 16, 16, 4612, 1
    for depth in (128, 256):
        if not k % depth:
            continue
        for mask in modes(k):
            for j, (bm, bn) in enumerate(((32, 64), (48, 128), (64, 64))):
                f = 4612 | (5 << 30)
                if j:
                    f |= (1 << 17) | (1 << 49) | (1 << 53)
                if j == 2:
                    f |= 256 | 2048 | (2 << 21)
                down = bm, bn, depth, 16, bn // 4, f, 1 | (mask << 109)
                yield "final K vectors", gate, down
