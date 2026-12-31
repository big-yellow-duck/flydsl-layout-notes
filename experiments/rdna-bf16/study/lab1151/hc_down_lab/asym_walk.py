"""Audit the two paths of a single-workgroup asymmetric WMMA kernel.

LLVM emits a backward test, or unrolls two steps with a conditional exit
after the first. The latter changes the counter by two between comparisons.
The first split is the tile choice. Each path has one scalar loop over K.
"""

import re
from collections import Counter
from itertools import pairwise


def decode(asm):
    code = {}
    for line in asm.splitlines():
        m = re.search(r"^\s*(\S+).*//\s*([0-9a-f]+):", line, re.IGNORECASE)
        if not m or m[1] == "s_code_end":
            continue
        pc = int(m[2], 16)
        op = m[1]
        target = None
        if "branch" in op:
            assert op in ("s_branch", "s_cbranch_scc1", "s_cbranch_scc0"), line
            delta = int(line.split()[1], 0)
            if delta >= 32768:
                delta -= 65536
            target = pc + 4 + 4 * delta
        code[pc] = (op, target)
    return code


def trace(code, taken, rounds):
    first = True
    pcs = list(code)
    step = dict(pairwise(pcs))
    pc = pcs[0]
    tests = 0
    limit = rounds
    spec = Counter()
    for _ in range(len(code) * (rounds + 1)):
        op, target = code[pc]
        spec[op] += 1
        if op == "s_endpgm":
            assert not first and tests == limit
            return spec
        if target is None:
            pc = step[pc]
            continue
        if first:
            assert target > pc and op != "s_branch"
            first = False
            choose = taken
        elif op == "s_branch":
            choose = True
        else:
            if target > pc:
                # The unrolled path compares k with steps-2, advances by
                # two and jumps back unconditionally after the second update.
                limit = (rounds + 1) // 2
            tests += 1
            choose = tests < limit if target < pc else tests == limit
        pc = target if choose else step[pc]
    raise AssertionError("No terminating K loop")


def count(asm, p):
    code = decode(asm)
    bm, bn, t = p.group_tile_m, p.group_tile_n, p.remainder
    wave = p.waves_m * p.waves_n
    rounds = 8192 // p.stage_k // p.stages - 1
    if any(op == "s_branch" and target < pc for pc, (op, target) in code.items()):
        assert re.search(r"s_add_i32 (s\d+), \1, 2\s", asm)
        if not re.search(rf"s_cmpk_eq_i32 s\d+, {rounds - 1:#x}\s", asm):
            # ROT=3 decouples the rotated index and the trip counter.
            counter = re.search(rf"s_movk_i32 (s\d+), {rounds - 1:#x}\s", asm)[1]
            assert f"s_cmp_eq_u32 {counter}, 0 " in asm
            assert f"s_add_i32 {counter}, {counter}, -2 " in asm
    result = {}
    for taken in (False, True):
        cnt = trace(code, taken, rounds)
        wmma = sum(n for op, n in cnt.items() if "wmma" in op)
        loads = sum(n for op, n in cnt.items() if "buffer_load" in op)
        stores = sum(n for op, n in cnt.items() if "buffer_store" in op)
        width = wmma * wave * 256 // bm // 512
        assert width in (bn, t) and width not in result
        assert wmma * wave == bm * width // 256 * 512
        assert loads * wave == (bm + width) * 32
        assert stores * wave == bm * width // 32
        result[width] = sum(cnt.values())
    return result[bn], result[t]
