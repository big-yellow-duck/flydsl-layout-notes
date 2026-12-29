"""Track LDS operands, pending reads, K16 scales and live sums without a GPU."""

import argparse
import re
from collections import deque
from pathlib import Path

from common import digest, load
from k_pairs import SHIFT as PAIR_SHIFT
from lds_planes import LEFT, RIGHT
from ordered_reads import SHIFT as READ_ORDER
from packed_reads import ROWS, SHIFT
from pulses import SHIFT as BATCH
from tune import rows


def verify(
    schedule,
    bands,
    columns,
    gate,
    bk,
    policy,
    left,
    right,
    width=None,
    strided=False,
    pitch=0,
    base=0,
    layout=0,
    bm=0,
    batch=0,
):
    adjacent_k = width is not None and not strided
    if strided:
        repeat = 1 + int(gate)
        bounds = (pitch, base) if pitch else ()
        if layout:
            small = min(bk // 16, 1 << ((layout - 1) % 4))
            pointers = max(1 << ((layout - 1) // 4), 1 + ((policy - 1) & 1))
            assert small % pointers == 0 and bm
            bounds = (pitch, base, layout, bm)
        if batch:
            bounds = (pitch, base, layout, bm, batch)
        text, rules = schedule(
            bands, columns // repeat, repeat, width, bk, policy, *bounds
        )
    elif adjacent_k:
        bounds = (pitch, base) if pitch else ()
        text, rules = schedule(bands, columns, gate, width, bk, policy, *bounds)
    else:
        text, rules = schedule(bands, columns, gate, bk, policy, left, right)
    steps = bk // 16
    pitch = pitch or bands
    assert 0 <= base and base + bands <= pitch
    size = pitch * columns * 8
    fixed = [
        tuple(map(int, indices))
        for indices in re.findall(r"=&\{v\[(\d+):(\d+)\]\}", rules)
    ]
    first = 2 * len(fixed)
    scratch = set(map(int, re.findall(r"~\{v(\d+)\}", rules)))
    start = fixed[0][0]
    sums = {j: 0 for lo, hi in fixed for j in range(lo, hi + 1)}
    assert set(sums) == set(range(start, start + size)) and not scratch.intersection(
        sums
    )
    assert max(scratch) < 256 and "~{memory}" in rules
    registers = {}
    queue = deque()
    clobbered = set()

    def define(dest, value):
        assert dest in scratch and dest not in clobbered
        registers[dest] = value

    for line in text.splitlines():
        op = line.split()[0]
        if op.startswith("ds_load_"):
            a, b, ptr, *other = map(int, re.findall(r"\d+", line.split(" ", 1)[1]))
            t, side = divmod(ptr - first, 2)
            if strided:
                t, side = divmod(ptr - first, 2 if layout else columns + 2)
                assert 0 <= t < steps and side in (0, 1)
                if op == "ds_load_2addr_stride64_b64":
                    assert len(other) == 4 and other[0::2] == [0, 1]
                    offsets = [512 * i for i in other[1::2]]
                else:
                    assert op == "ds_load_b64" and len(other) == 1
                    offsets = other
                assert b - a + 1 == 2 * len(offsets)
                orders = {}
                for index, offset in enumerate(offsets):
                    if layout:
                        # An immediate names a plane, row group and K16
                        # position. Its base selects the low step bits.
                        extent = width * repeat if side else bm
                        block, position = divmod(offset, 16 * small * extent)
                        num, position = divmod(position, 256 * small)
                        assert position % (256 * pointers) == 0 and t < pointers
                        step = block * small + position // 256 + t
                        assert step < steps
                    else:
                        num, residue = divmod(offset, 16 * bk)
                        assert not residue
                        step = t
                    if side and gate:
                        plane, num = divmod(num, width // 16)
                        assert plane < 2 and num < columns // 2
                        num += plane * (columns // 2)
                    assert num < (columns if side else bands)
                    j = a + 2 * index
                    orders[j] = orders[j + 1] = (step, side, num)
            elif adjacent_k:
                assert 0 <= t < steps // 2 and b - a == 3
                (offset,) = other
                assert offset % (16 * bk) == 0
                num = offset // (16 * bk)
                if side:
                    if gate:
                        plane, num = divmod(num, width // 16)
                        assert plane < 2 and num < columns // 2
                        num += plane * (columns // 2)
                    assert num < columns
                else:
                    assert num < bands
                orders = {i: (2 * t + (i - a) // 2, side, num) for i in range(a, b + 1)}
            else:
                assert 0 <= t < steps
                offset = other[0] if other else 0
                assert offset % (32 * bk) == 0
                origin = 2 * (offset // (32 * bk))
                assert b - a + 1 == (2 if not side and bands == 1 else 4)
                orders = {}
                for j in range(a, b + 1, 2):
                    num = origin + (j - a) // 2
                    if side:
                        if 3 <= right <= 5:
                            num ^= t // 2 % 2
                        if gate:
                            num = num // 2 + num % 2 * (columns // 2)
                        assert 0 <= num < columns
                    else:
                        if 3 <= left <= 5:
                            num ^= t % 2
                        assert 0 <= num < bands
                    orders[j] = orders[j + 1] = (t, side, num)
            assert not clobbered.intersection(orders)
            clobbered.update(orders)
            queue.append(orders)
        elif op == "s_wait_dscnt":
            limit = int(line.split()[1])
            assert 0 <= limit <= len(queue)
            while len(queue) > limit:
                current = queue.popleft()
                clobbered.difference_update(current)
                for dest, val in current.items():
                    define(dest, val)
        elif op.startswith("v_cvt"):
            packed = op.startswith("v_cvt_pk")
            dst, *indices = map(int, re.findall(r"\d+", line.split(" ", 1)[1]))
            src, offset = indices[-2:]
            copies = 1 + packed
            col, t = divmod(
                4 * (src - first - (steps if adjacent_k else 2 * steps))
                + copies * offset,
                steps,
            )
            assert 0 <= col < columns and t + copies <= steps
            for j in range(copies):
                define(dst + j, ("scale", t + j, col))
        elif op.startswith("v_wmma"):
            (low, high), a, b = [
                tuple(map(int, v)) for v in re.findall(r"v\[(\d+):(\d+)\]", line)
            ]
            assert high - low == 7 and line.endswith(", 0")
            assert not clobbered.intersection((*a, *b))
            assert all(registers[u] == registers[v] for u, v in (a, b))
            t, which, band = registers[a[0]]
            k, other, col = registers[b[0]]
            assert which == 0 and other == 1 and t == k
            for j in range(8):
                define(low + j, ("product", t, col, band, j))
        elif op == "v_dual_fmac_f32":
            for part in line.split(" :: "):
                dest, src, scale = map(int, re.findall(r"[v$](\d+)", part))
                assert src not in clobbered
                marker, t, col, band, index = registers[src]
                assert marker == "product"
                if strided:
                    offset = (
                        2 * pointers + t * columns if layout else t * (columns + 2) + 2
                    )
                    assert "$" in part and scale == first + offset + col
                else:
                    assert scale not in clobbered and registers[scale] == (
                        "scale",
                        t,
                        col,
                    )
                assert dest == start + 8 * (col * pitch + base + band) + index
                assert sums[dest] == t
                sums[dest] += 1
        else:
            raise AssertionError(line)
    assert not queue and not clobbered
    for reg, count in sums.items():
        row = (reg - start) // 8 % pitch
        assert count == (steps if base <= row < base + bands else 0)


def inspect(source, isa):
    entries = rows(isa)
    meta = next(entries)
    assert digest(source) == meta["source"]
    checked = set()
    module = load(source)
    count = 0
    for record in entries:
        count += 1
        tile = record["tile"]
        if record["kind"] == "_launch_commit_impl":
            tile = tile[0]
        if len(tile) != 7:
            continue
        bm, bn, bk, gm, gn, _, tag = tile
        packed = tag >> SHIFT & 255
        adjacent = tag >> PAIR_SHIFT & 255
        stride = tag >> READ_ORDER & 255
        if not (packed or adjacent or stride):
            continue
        assert sum(map(bool, (packed, adjacent, stride))) == 1
        gate = record["gate"]
        layout = (tag >> LEFT) & 15 if stride else 0
        if stride:
            assert layout == (tag >> RIGHT) & 15
        # Short waves keep the full accumulator footprint. Check every
        # possible prefix and second partition, including untouched sums.
        spans = [(gm // 16, 0, 0)]
        paired_rows = 0 < adjacent < 128 and (tile[5] >> 57 & 3 or tag >> 157 & 31)
        if stride >= 128 or paired_rows:
            spans = [(j, gm // 16, 0) for j in range(1, gm // 16 + 1)]
            if gm == 64 and (tag >> 157) & 31 == 7:
                spans.extend([(1, 4, 2), (2, 4, 2)])
        for bands, pitch, base in spans:
            key = (
                bands,
                gn // 16 * (1 + gate),
                gate,
                bk,
                packed or adjacent or stride,
                tag >> ROWS & 15,
                tag >> (ROWS + 4) & 15,
                bn if adjacent or stride else None,
                bool(stride),
                pitch,
                base,
                layout,
                bm if layout else 0,
                (tag >> BATCH) & 127 if stride else 0,
            )
            if key in checked:
                continue
            schedule = (
                module._matrix_schedule
                if stride
                else module._two_k_schedule
                if adjacent
                else module._paired_schedule
            )
            verify(schedule, *key)
            checked.add(key)
    assert count == meta["kernels"] and checked
    return len(checked)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("isa", type=Path)
    args = p.parse_args()
    print(inspect(args.source, args.isa), "register schedules passed")
