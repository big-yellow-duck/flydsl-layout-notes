"""Reproduce SQ_INSTS_ALL for the four selected gfx1151 wave-dot paths."""

import argparse
import csv
import json
import os
import re

from .grid import ROOT, read, records
from .report import low_metadata
from .traffic_walk import parse


def dump():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    import subprocess
    from contextlib import nullcontext
    from unittest.mock import patch

    import flydsl.compiler as flyc
    import torch

    from lab1151 import isa

    def instrument(*a, **k):
        obj = isa.build(*a, **k)
        asm = subprocess.check_output(
            [isa.LLVM / "llvm-objdump", "-d", "-"], input=obj.binaries()["kernels"]
        ).decode()
        with open(ROOT / f"low_{m}.asm", "w") as f:
            f.write(asm)
        stat = isa.inspect_code(obj)

        def visit(*args):
            isa.calls.append(stat)

        return visit

    with (
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(flyc, "compile", side_effect=instrument),
        torch.inference_mode(),
    ):
        for key, (spec,) in read("low_pass").items():
            m = int(key.split("/")[1])
            (r,) = isa.measure(key, spec)
            print(m, r["digest"][:16], r["loads"], r["stores"])


def walk():
    rows = []
    for key, (spec,) in read("low_pass").items():
        m = int(key.split("/")[1])
        isa = low_metadata(m, spec)
        assert tuple(spec[k] for k in ("kernel", "lanes", "waves", "cols")) == (
            "row_dot",
            32,
            16,
            1,
        )
        asm = (ROOT / f"low_{m}.asm").read_text()
        code, digest = parse(asm)
        assert digest == isa["digest"]
        pcs = list(code)
        assert all(
            op == "s_cbranch_execz"
            for op, target in code.values()
            if target is not None
        )
        branches = [pc for pc in pcs if code[pc][1] is not None]
        assert len(branches) in (2, 3)
        # A partial store has at least one lane in every wave. In the
        # final stage at least one lane in each participating wave also
        # reaches the BF16 store. Only the idx < 16*M guard can bypass work.
        (width,) = re.findall(r"v_cmpx_gt_u32_e32 (\S+), v0", asm)
        count = int(width, 0)
        assert count == 16 * m
        pc = branches[-2]
        assert code[code[pc][1]][0] in ("s_nop", "s_endpgm", "s_mov_b32")
        active = (count + 31) // 32
        full = len(code)
        short = full - (pcs.index(code[pc][1]) - pcs.index(pc) - 1)
        total = 272 * (active * full + (16 - active) * short)
        assert isa["expected_loads"] == int(isa["loads"]) * 272 * 16
        assert isa["expected_stores"] == int(isa["stores"]) * 272 * active
        rows.append(
            {
                "m": m,
                "digest": digest,
                "active": active,
                "full": full,
                "short": short,
                "expected_issue": total,
                "loads": isa["expected_loads"],
                "stores": isa["expected_stores"],
            }
        )
        print(m, active, full, short, total)
    records("low_paths", rows)


def latest():
    with (ROOT / "latest_low_isa.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = read("extra_grid")
    assert len(rows) == sum(map(len, expected.values()))

    for r in rows:
        key = r["key"]
        s = json.loads(r["spec"])
        assert s in expected[key]
        assert low_metadata(int(key.split("/")[1]), s)["digest"] == r["digest"]
    print(len(rows), "unchanged low-batch digests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dump", action="store_true")
    p.add_argument("--latest", action="store_true")
    args = p.parse_args()
    if args.dump:
        dump()
    walk()
    if args.latest:
        latest()
