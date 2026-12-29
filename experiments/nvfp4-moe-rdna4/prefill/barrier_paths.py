"""Walk gfx1201 control flow and check the order of LDS barriers offline."""

import re
from collections import Counter
from functools import cache


def parse(isa):
    lines = {}
    for line in isa.splitlines():
        if line.startswith("\t") and "//" in line:
            text, pc = line.split("//", 1)
            lines[int(pc.split(":", 1)[0], 16)] = text.strip()
    positions = {addr: j for j, addr in enumerate(lines)}
    out = []
    for j, (addr, line) in enumerate(lines.items()):
        op, *args = line.split()
        if op == "s_endpgm":
            targets = ()
        elif op == "s_branch" or op.startswith("s_cbranch_"):
            delta = int(args[0], 0)
            if delta >= 32768:
                delta -= 65536
            target = positions[addr + 4 + delta * 4]
            targets = (target,) if op == "s_branch" else (target, j + 1)
        else:
            assert not re.match(r"s_(setpc|swappc|rfe|call|trap|sendmsghalt)", op)
            targets = (j + 1,)
        out.append((op, args, targets))
    return out


def evidence(isa):
    """Keep the branch targets and ordering events from the emitted code."""
    ops = parse(isa)
    events = {}
    for j, (op, args, targets) in enumerate(ops):
        if op.startswith(("s_cbranch", "s_branch", "s_barrier", "s_endpgm")):
            events[str(j)] = (op, args, targets)
        elif op.startswith(("ds_", "buffer_load", "global_load")):
            events[str(j)] = (op, [], targets)
        elif op.endswith("_dscnt"):
            events[str(j)] = (op, args, targets)
    return {"length": len(ops), "events": events}


def audit(proof):
    ops = [
        proof["events"].get(str(j), ("other", (), (j + 1,)))
        for j in range(proof["length"])
    ]
    assert ops
    states = [(0, False, False, 0)]
    visited = set()
    signals, waits, vmem = set(), set(), set()
    paths = Counter()

    @cache
    def next_barrier(start):
        seen = set()
        work = [start]
        stops = set()
        while work:
            k = work.pop()
            if k in seen:
                continue
            seen.add(k)
            op, _, targets = ops[k]
            if op.startswith("s_barrier") or not targets:
                stops.add(k)
            else:
                work.extend(targets)
        return stops

    while states:
        item = states.pop()
        if item in visited:
            continue
        visited.add(item)
        j, waiting, dirty, count = item
        op, args, targets = ops[j]
        if op.startswith(("s_cbranch_exec", "s_cbranch_vcc")):
            a, b = targets
            assert next_barrier(a) == next_barrier(b), (
                j,
                op,
                next_barrier(a),
                next_barrier(b),
            )
        if not targets:
            assert not waiting
        elif op == "s_barrier_signal":
            assert not waiting and not dirty and args == ["-1"], (j, item)
            waiting = True
            signals.add(j)
        elif op == "s_barrier_wait":
            assert waiting and int(args[0], 0) in (-1, 65535)
            paths[count] += 1
            count = 0
            waiting = False
            waits.add(j)
        elif op.startswith("ds_"):
            assert not waiting, (j, op)
            dirty = True
        elif (
            op in ("s_wait_dscnt", "s_wait_loadcnt_dscnt", "s_wait_storecnt_dscnt")
            and int(args[0], 0) == 0
        ):
            dirty = False
        elif waiting and op.startswith(("buffer_load", "global_load")):
            vmem.add(j)
            count += 1
            assert count <= 64
        states.extend((target, waiting, dirty, count) for target in targets)
    assert signals and waits and vmem
    return {
        "signals": len(signals),
        "waits": len(waits),
        "issued_loads": len(vmem),
        "max_before_wait": max(paths),
        "states": len(visited),
    }
