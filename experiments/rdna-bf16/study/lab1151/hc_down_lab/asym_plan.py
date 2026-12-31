"""Asymmetric tile grid and branch-specific instruction checks."""

import os
import subprocess
from collections import Counter
from dataclasses import asdict, replace
from itertools import product

import torch

from lab1151.isa import LLVM, inspect_code

from . import asym_down
from .asym_walk import count
from .grid import PREFILL, asym_controls, read, records, route, save


def candidates():
    for bm, bn, wm, wn, t in (
        (64, 64, 2, 2, 80),
        (64, 96, 2, 2, 80),
        (64, 64, 4, 1, 80),
        (64, 96, 4, 1, 80),
        (64, 64, 2, 2, 16),
        (64, 80, 4, 1, 32),
        (32, 64, 2, 1, 80),
        (32, 96, 2, 1, 80),
        (32, 64, 1, 2, 80),
    ):
        base = asym_down.Config(bm, bn, wm, wn, remainder=t)
        for schedule, stages in ((1, 1), (0, 1), (5, 2)):
            p = replace(base, schedule=schedule, stages=stages)
            yield p
            if p.schedule == 5 and p.remainder == 80:
                yield replace(p, order=0)
                yield replace(p, order=2)
            if p.schedule == 1 and bm == 64 and wn == 2:
                yield replace(p, stage_k=128)
                yield replace(p, rotate=3)


def audit(m, p):
    params = asym_down.parameters(m, p)
    m, bm, bn, wm, wn, bk, st, _s, o, rot, t = params
    a = torch.empty((m, 8192), dtype=torch.bfloat16)
    b = a.new_empty((272, 8256))[:, :8192]
    c = a.new_empty((m, 272))
    code = asym_down.compile_kernel((a, b, c), params, None)
    info = inspect_code(code)
    wave = wm * wn
    rows = m // bm
    cols = (272 - t) // bn
    groups = rows * (cols + 1)
    visits = Counter()
    loads = 0
    for gid in range(groups):
        if o == 2:
            x, y = divmod(gid, cols + 1)
        else:
            x = gid % rows
            y = (gid // rows + o * cols) % (cols + 1)
        u, v, d = (wave, 1, t) if y == cols else (wm, wn, bn)
        assert u * v == wave and {
            (z + gid * rot) % (8192 // bk) for z in range(8192 // bk)
        } == set(range(8192 // bk))
        loads += (bm + d) * 32
        for w in range(wave):
            nr, nc = bm // u // 16, d // v // 16
            left = x * bm // 16 + w % u * nr
            top = y * bn // 16 + w // u * nc
            visits.update(product(range(left, left + nr), range(top, top + nc)))
    assert visits == Counter(product(range(m // 16), range(17)))
    assert info["wavefront_size"] == 32
    assert info["stores"] == bm * (bn + t) // (wave * 32)
    asm = subprocess.check_output(
        [LLVM / "llvm-objdump", "-d", "-"], input=code.binaries()["kernels"]
    ).decode()
    main, tail = count(asm, p)
    assert info["group_segment_fixed_size"] == 2 * (bm + max(bn, t)) * st * bk
    spill = any(
        info[k]
        for k in (
            "scratch",
            "private_segment_fixed_size",
            "sgpr_spill_count",
            "vgpr_spill_count",
        )
    )
    return {
        **info,
        "issue_per_main_wave": main,
        "issue_per_tail_wave": tail,
        "expected_issue": rows * wave * (cols * main + tail),
        "groups": groups,
        "wave_count": groups * wave,
        "block_size": 32 * wave,
        "expected_wmma": len(visits) * 512,
        "expected_loads": loads,
        "expected_stores": m * 272 // 32,
        "spills": int(spill),
    }


def main():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    summary = []
    grid = read("high_grid")
    for m in PREFILL:
        for p in candidates():
            r = audit(m, p)
            s = {"kernel": "asym_down", **asdict(p)}
            summary.append({"m": m, **s, **r})
            if not r["spills"]:
                grid[route(m)].append(s)
        print(
            m,
            sum(r["m"] == m for r in summary),
            sum(r["m"] == m and not r["spills"] for r in summary),
            flush=True,
        )
    records("asym_down_isa", summary)
    save("asym_grid", grid)
    asym_controls()


if __name__ == "__main__":
    main()
