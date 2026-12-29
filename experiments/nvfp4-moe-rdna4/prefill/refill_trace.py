"""Check each overlapping LDS refill without a GPU."""

import argparse
import re
from pathlib import Path

import numpy as np
from common import digest, load
from late_rows import threads
from refill import POLICY, REFILL
from register_trace import verify
from tune import rows


def physical(byte):
    """One 16-byte vector per lane, XOR-swizzled inside a 64-byte row."""
    return byte ^ ((byte >> 3) & 48)


def check_addresses(count, lanes, a, b):
    # A writes its natural K16 cell. B writes two permuted K16 cells per
    # packed K32 load. The final cell of either array must not cross stages.
    for size, count_per_lane, packet in ((count, a, 16), (128, b, 32)):
        visited = set()
        for j in range(count_per_lane):
            for tid in range(lanes):
                for bit in range(0, packet, 16):
                    address = (physical(tid * packet) ^ bit) + j * lanes * packet
                    assert address == physical((j * lanes + tid) * packet + bit)
                    assert address not in visited
                    visited.add(address)
        assert visited == set(range(0, size * 64, 16))


def check_writes(lines, first, a, b, lanes, scratch):
    """Run the bit operations on all input bytes at all four byte positions."""
    word = np.arange(256, dtype=np.uint32) * np.uint32(0x01010101)
    source = first + 4 + a
    raw = {
        j: word ^ np.uint32(0x03070B11 * (1 + j - source))
        for j in range(source, source + 4 * b)
    }
    inputs = {first + 3: np.uint32(0x80808080), **raw}
    prev = {}
    seen = set()
    for op, *rest in (s.split() for s in lines):
        args = " ".join(rest).replace(" offset:", ", offset:").split(", ")
        if op == "ds_store_b128":
            ptr, offset = map(
                int, re.findall(r"\d+", args[0] + " " + args[-1].split("offset:")[-1])
            )
            assert (ptr, offset) not in seen
            seen.add((ptr, offset))
            if ptr == first:
                assert args[1] == "$" + str(first + 4 + offset // (16 * lanes))
            else:
                lo, hi = map(int, re.findall(r"\d+", args[1]))
                assert hi == lo + 3
                for half in range(2):
                    # A K32 load contains four words. The consuming half wave
                    # needs the same K8 half in two successive matrix products.
                    packed = raw[
                        source
                        + 4 * (offset // (32 * lanes))
                        + 2 * half
                        + ptr
                        - first
                        - 1
                    ]
                    for odd in (0, 1):
                        nibble = packed >> (4 * odd)
                        want = ((nibble & 0x07070707) << 2) | (
                            (nibble & 0x08080808) << 4
                        )
                        assert np.array_equal(prev[lo + half * 2 + odd], want)
            continue
        dst = int(args[0][1:])
        assert dst in scratch
        if op in ("v_lshlrev_b32", "v_lshrrev_b32"):
            amount = int(args[1])
            value = inputs[int(args[2][1:])]
            result = value << amount if op == "v_lshlrev_b32" else value >> amount
        elif op == "v_and_b32":
            result = prev[int(args[2][1:])] & int(args[1], 0)
        else:
            assert op == "v_bfi_b32"
            mask = inputs[int(args[1][1:])]
            u = int(args[2][1:])
            positive = inputs[u] if args[2].startswith("$") else prev[u]
            result = (mask & positive) | (~mask & prev[int(args[3][1:])])
        prev[dst] = result
    assert seen == {(first, 16 * j * lanes) for j in range(a)} | {
        (first + 1 + bit, 32 * j * lanes) for j in range(b) for bit in (0, 1)
    }


def check(module, tile, gate):
    bm, bn, bk, gm, gn, f, u = tile
    rule = u >> POLICY & 255
    refill = u >> REFILL & 15
    assert rule >= 128 and bk == 64 and bn * (1 + gate) == 128
    assert gm in (32, 64) and gn * (1 + gate) == 32
    assert bool(f & 16) == (refill <= 8)
    assert f & 2048 and (f >> 59) & 3 == 3 and f & 4 and not (f >> 13) & 3
    assert u >> 70 & 7 == 6
    bands = gm // 16
    size = 16 * bands
    n = threads(tile)
    a, b = bm * 4 // n, 256 // n
    check_addresses(bm, n, a, b)
    verify(module._two_k_schedule, bands, 2, gate, bk, rule, 0, 0, bn)
    core, bindings = module._two_k_schedule(bands, 2, gate, bn, bk, rule)
    text, rules = module._refill_schedule(bands, 2, gate, bn, bk, rule, n, a, b, refill)

    def clobbers(s):
        return set(map(int, re.findall(r"~\{v(\d+)\}", s)))

    regs = clobbers(rules)
    assert clobbers(bindings) < regs and len(regs - clobbers(bindings)) == 5
    assert min(regs) >= size and max(regs) < 256
    first = size // 16 + 6
    assert rules.split(",~")[0].split(",") == bindings.split(",~")[0].split(",") + [
        "v"
    ] * (4 + a + 4 * b)
    lines = text.splitlines()
    assert lines.pop() == "s_wait_dscnt 0"
    if refill >= 9:
        assert f & 8 and (rule >> 4) & 3 == 3 and not (u >> 252)
        at = lines.index("s_barrier_signal -1")
        assert lines.count("s_barrier_signal -1") == 1
        assert lines[at - 1] == "s_wait_dscnt 0"
        assert lines[at + 1] == "s_barrier_wait 0xffff"
        assert not any(s.startswith("ds_store") for s in lines[:at])
        assert not any(s.startswith("ds_load") for s in lines[at:])
        del lines[at - 1 : at + 2]
    writes = []
    current = iter(core.splitlines())
    expected = next(current)
    for line in lines:
        if line == expected:
            expected = next(current, None)
        else:
            writes.append(line)
    assert expected is None
    check_writes(writes, first, a, b, n, regs - clobbers(bindings))


def inspect(source, isa):
    data = rows(isa)
    header = next(data)
    assert header["source"] == digest(source)
    module = load(source)
    seen = set()
    count = 0
    for v in data:
        count += 1
        tile = v["tile"][0] if v["kind"] == "_launch_commit_impl" else v["tile"]
        if len(tile) != 7 or not (tile[6] >> REFILL & 15):
            continue
        key = (*tile[:5], tile[6] >> POLICY, v["gate"])
        if key not in seen:
            check(module, tile, v["gate"])
            seen.add(key)
    assert count == header["kernels"] and seen
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("isa", type=Path)
    args = parser.parse_args()
    print(inspect(args.source, args.isa), "refill schedules checked")
