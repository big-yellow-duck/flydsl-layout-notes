"""Inspect both tail strategies and prove exact per-wave tile ownership."""

import os
from collections import Counter
from dataclasses import asdict, replace
from itertools import product

import torch

from lab1151.isa import inspect_code

from . import fold_down, strip_down
from .grid import PREFILL, read, records, route, save


def folded():
    for n, r, w, k in (
        (64, 16, 1, 64),
        (64, 16, 2, 128),
        (128, 16, 2, 64),
        (128, 16, 4, 128),
        (32, 16, 1, 128),
        (64, 16, 1, 128),
        (64, 32, 2, 128),
        (128, 32, 4, 128),
    ):
        for schedule, tail in product((0, 1), (0, 1, 2)):
            p = fold_down.Config(n, r, w, k, schedule, tail)
            yield p
            if schedule == 0 and n == 64:
                yield replace(p, transpose=1)
    for n, r, w, k in (
        (64, 16, 2, 64),
        (64, 16, 4, 128),
        (128, 16, 4, 64),
        (32, 16, 1, 64),
    ):
        for schedule in (0, 1):
            yield fold_down.Config(n, r, w, k, schedule)
    for n, r, w, k in ((64, 16, 1, 64), (128, 16, 2, 64)):
        for cache, rotate in ((6, 0), (0, 1), (3, 3)):
            for tail in (1, 2):
                yield fold_down.Config(
                    n, r, w, k, tail=tail, cache=cache, rotate=rotate
                )


def strips():
    for bm, bn, bk, wk in (
        (32, 32, 512, 8),
        (32, 64, 512, 8),
        (32, 64, 256, 4),
        (64, 64, 256, 4),
        (64, 32, 512, 8),
        (32, 64, 128, 4),
        (64, 64, 128, 4),
    ):
        for shift, first in product((0, 1), (0, 1)):
            yield strip_down.Config(bm, bn, bk, wk, shift, first)


def coverage(m, p):
    slots = Counter()
    if isinstance(p, fold_down.Config):
        n, r, wn = p.group_tile_n, p.wave_rows, p.waves_n
        wm = 256 // n
        bm = wm * r
        cn = n // wn
        groups = m // r
        w = wm * wn
        for i in range(groups):
            row, col = (i % (m // bm), i // (m // bm)) if p.transpose else divmod(i, wm)
            for wave in range(w):
                start = (row * wm + wave % wm) * r // 16
                left = (col * wn + wave // wm) * cn // 16
                for x in range(start, start + r // 16):
                    for y in range(left, left + cn // 16):
                        slots[x, y] += 1
                    if left == 0 if p.tail == 2 else wave == col:
                        slots[x, 16] += 1
        loads = groups * (bm + n) * 32
        loads += groups * (1024 if p.tail == 0 else 512 if p.tail == 1 else 512 // wm)
    else:
        bm, n, w = p.group_tile_m, p.group_tile_n, p.waves_k
        rows = m // bm
        groups = rows * (256 // n + 1)
        loads = rows * ((bm + n) * (256 // n) + bm + 16) * 64
        for i in range(groups):
            is_tail = i < rows if p.first else i >= groups - rows
            col = 16 if is_tail else (i // rows - int(p.first)) * n // 16
            for x in range((i % rows) * bm // 16, (i % rows + 1) * bm // 16):
                for y in range(col, col + (1 if is_tail else n // 16)):
                    slots[x, y] += 1
    assert slots == Counter(product(range(m // 16), range(17)))
    return {
        "groups": groups,
        "wave_count": groups * w,
        "block_size": 32 * w,
        "expected_wmma": len(slots) * 512,
        "expected_loads": loads,
        "expected_stores": m * 272 // 32,
    }


def inspect(m, mod, p):
    args = mod.parameters(m, p)
    t = [
        torch.empty(shape, dtype=torch.bfloat16)
        for shape in ((m, 8192), (272, 8256), (m, 272))
    ]
    t[1] = t[1][:, :8192]
    binary = mod.compile_kernel(t, args, None)
    info = inspect_code(binary)
    assert info["wavefront_size"] == 32 and info["wmma"] > 0
    if mod is fold_down:
        assert (
            info["wmma"]
            == (p.group_tile_n // p.waves_n // 16 + 1)
            * (p.wave_rows // 16)
            * (p.stage_k // 16)
            * 2
        )
        assert info["stores"] == (p.group_tile_n // p.waves_n + 16) * p.wave_rows // 32
    spilled = any(
        info[k]
        for k in (
            "scratch",
            "private_segment_fixed_size",
            "vgpr_spill_count",
            "sgpr_spill_count",
        )
    )
    return {**info, **coverage(m, p), "spills": int(spilled)}


def main():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    plan = read("high_grid")
    for name, mod, configs in (
        ("fold_down", fold_down, folded),
        ("strip_down", strip_down, strips),
    ):
        rows = []
        for m in PREFILL:
            clean = []
            for p in configs():
                d = {"kernel": name, **asdict(p)}
                info = inspect(m, mod, p)
                rows.append({"m": m, **d, **info})
                if not info["spills"]:
                    plan[route(m)].append(d)
                    clean.append(info)
            print(
                name,
                m,
                len(clean),
                min(v["expected_loads"] for v in clean),
                min(v["vgpr_count"] for v in clean),
                flush=True,
            )
        records(name + "_isa", rows)
    save("prefill_grid", plan)


if __name__ == "__main__":
    main()
