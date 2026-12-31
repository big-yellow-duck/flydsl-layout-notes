"""Recover instruction counts for the 256+16 local-K launch paths."""

import argparse
import os
import re
from collections import Counter
from itertools import pairwise

from .grid import ROOT, read, records
from .traffic_walk import parse


def configs():
    for tag in ("width", "short"):
        for key, pair in read(tag + "_hold").items():
            spec = pair["candidate"]
            assert spec["kernel"] == "strip_down"
            m = int(key.split("/")[1])
            yield tag, m, key, spec, ROOT / f"{tag}_{m}.asm"


def dump():
    import subprocess
    from contextlib import nullcontext
    from unittest.mock import patch

    import flydsl.compiler as flyc
    import torch

    from lab1151 import isa

    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    assert (ROOT / "strip_package/strip_down.py").read_bytes() == (
        ROOT.parent / "rdna_linear/strip_down.py"
    ).read_bytes()

    def record(*a, **k):
        binary = isa.build(*a, **k)
        asm = subprocess.check_output(
            [isa.LLVM / "llvm-objdump", "-d", "-"], input=binary.binaries()["kernels"]
        ).decode()
        path.write_text(asm)
        stat = isa.inspect_code(binary)
        assert parse(asm)[1] == stat["digest"]

        def launch(*args):
            isa.calls.append(stat)

        return launch

    with (
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(flyc, "compile", side_effect=record),
        torch.inference_mode(),
    ):
        for tag, m, key, spec, path in configs():
            (obj,) = isa.measure(key, spec)
            print(tag, m, obj["digest"][:16], obj["loads"], obj["wmma"], flush=True)


def trace(code, first_branch, rounds, writes):
    # One branch picks the whole tile. Each side has a backward K loop
    # and may mask waves whose output tile index exceeds the local count.
    pcs = list(code)
    step = dict(pairwise(pcs))
    pc = pcs[0]
    first = True
    steps = 0
    result = Counter()
    for _ in range(len(pcs) * (rounds + 1)):
        op, target = code[pc]
        result[op] += 1
        if op == "s_endpgm":
            assert steps == rounds and not first
            return result
        if target is None:
            pc = step[pc]
            continue
        if op == "s_branch":
            taken = True
        elif first:
            assert op in ("s_cbranch_scc1", "s_cbranch_scc0") and target > pc
            first = False
            taken = first_branch
        elif op in ("s_cbranch_execz", "s_cbranch_execnz"):
            # All lanes enter K. A shared output block may branch forward
            # to store, skip an inactive wave or jump back to s_endpgm.
            live = steps < rounds or writes
            taken = live if op == "s_cbranch_execnz" else not live
        elif target < pc:
            assert op in ("s_cbranch_scc1", "s_cbranch_scc0")
            steps += 1
            taken = steps < rounds
        elif op == "s_cbranch_scc0" and steps == rounds:
            # BM16's single 16x16 tail tile is written by wave zero.
            taken = writes
        else:
            raise AssertionError((hex(pc), op, hex(target)))
        pc = target if taken else step[pc]
    raise AssertionError("Nonterminating strip")


def dynamic(code, m, spec):
    bm = spec["group_tile_m"]
    bn = spec["group_tile_n"]
    waves = spec["waves_k"]
    rounds = 8192 // spec["stage_k"]

    def count(counters, fragment):
        return sum(n for name, n in counters.items() if fragment in name)

    result = {}
    totals = Counter()
    for first_branch in (False, True):
        active = trace(code, first_branch, rounds, True)
        idle = trace(code, first_branch, rounds, False)
        wmma = count(active, "wmma")
        n = wmma * waves * 256 // bm // 512
        assert n in (bn, 16) and n not in result
        assert wmma == count(idle, "wmma") and wmma * waves == bm * n // 256 * 512
        tiles = bm * n // 256
        writers = min(tiles, waves)
        assert count(active, "buffer_store") * writers == bm * n // 32
        if writers < waves:
            assert not count(idle, "buffer_store")
        assert (
            count(active, "buffer_load")
            == count(idle, "buffer_load")
            == ((bm + n) * 64 // waves)
        )
        groups = (m // bm) * (256 // bn if n == bn else 1)
        for tally, number in ((active, writers), (idle, waves - writers)):
            totals.update({op: groups * number * v for op, v in tally.items()})
        result[n] = (groups, writers, sum(active.values()), sum(idle.values()))
    out = {"expected_issue": sum(totals.values())}
    for n, role in ((bn, "main"), (16, "tail")):
        for field, value in zip(
            ("groups", "writers", "full", "idle"), result[n], strict=True
        ):
            out[role + "_" + field] = value
    assert count(totals, "s_endpgm") == m // bm * (256 // bn + 1) * waves
    for label, fragment in (
        ("wmma", "wmma"),
        ("loads", "buffer_load"),
        ("stores", "buffer_store"),
    ):
        out["expected_" + label] = count(totals, fragment)
    return out


def check():
    import csv

    rows = []
    for tag, m, _key, spec, path in configs():
        text = path.read_text()
        code, digest = parse(text)
        with (ROOT / (tag + "_strip_isa.csv")).open() as f:
            (entry,) = [
                r
                for r in csv.DictReader(f)
                if int(r["m"]) == m and r["digest"] == digest
            ]
        assert all(str(v) == entry[k] for k, v in spec.items())
        try:
            data = dynamic(code, m, spec)
        except Exception:
            print(tag, m, "branches", re.findall(r"\b(s_(?:c)?branch\w*)\s", text))
            raise
        assert all(
            int(entry[k]) == data[k]
            for k in ("expected_wmma", "expected_loads", "expected_stores")
        )
        rows.append({"tag": tag, "m": m, "digest": digest, **data})
        print(tag, m, data["expected_issue"])
    records("strip_paths", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dump", action="store_true")
    if p.parse_args().dump:
        dump()
    else:
        check()
