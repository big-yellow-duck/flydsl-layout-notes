"""Trace active and inactive wave paths for the three traffic ablations.

The interpretation is restricted to the exact digests from these five
gfx1151 binaries. Count native instructions, including scalar control,
endpgm and one issue per dual-VALU instruction. The K-loop exits come
from BK64 (127 advances plus a final compute) and BK512 (16 steps).
"""

import argparse
import csv
import re
from collections import Counter
from hashlib import sha256
from itertools import pairwise

from .grid import ROOT, read, records


def dump():
    import os
    import subprocess

    import torch

    from lab1151.isa import LLVM

    from . import fold_down, strip_down

    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    for key, plan in read("traffic").items():
        m = int(key.split("/")[1])
        for slot, s in plan.items():
            if s["kernel"] not in ("strip_down", "fold_down"):
                continue
            mod = strip_down if s["kernel"] == "strip_down" else fold_down
            p = mod.Config(**{k: v for k, v in s.items() if k != "kernel"})
            args = mod.parameters(m, p)
            x = [
                torch.empty(sh, dtype=torch.bfloat16)
                for sh in ((m, 8192), (272, 8256), (m, 272))
            ]
            x[1] = x[1][:, :8192]
            code = mod.compile_kernel(x, args, None)
            asm = subprocess.check_output(
                [LLVM / "llvm-objdump", "-d", "-"], input=code.binaries()["kernels"]
            ).decode()
            (ROOT / f"traffic_{m}_{slot}.asm").write_text(asm)


def trace(code, kind, own):
    # Each tuple describes the first exit test, its trip count and the
    # branch opcode. The remaining conditions implement tail ownership.
    counts = Counter()
    visit = Counter()
    pcs = list(code)
    pc = pcs[0]
    step = dict(pairwise(pcs))
    controls = [p for p, (op, _) in code.items() if "cbranch" in op]
    if kind == 3:
        assert len(controls) == 4
        loop = (controls[1], controls[3])
    elif kind == 2:
        assert len(controls) == 15
        loop = (controls[3],)
    else:
        assert len(controls) == 10
        loop = (controls[0],)
    for _ in range(len(code) * 129):
        op, target = code[pc]
        counts[op] += 1
        if op == "s_endpgm":
            assert sum(visit[p] for p in loop) == (
                16 if kind == 3 else 128 if kind == 2 else 127
            )
            return counts
        if target is None:
            pc = step[pc]
            continue
        visit[pc] += 1
        if op == "s_branch":
            taken = True
        elif pc in loop:
            if kind == 3:
                assert op == "s_cbranch_scc1" and target < pc
                taken = visit[pc] < 16
            else:
                assert op == ("s_cbranch_scc1" if kind == 2 else "s_cbranch_scc0")
                taken = visit[pc] == (128 if kind == 2 else 127)
        elif kind == 3:
            # Main CTAs have eight tiles. Tail CTAs only have two, so
            # the six other waves return after publishing their partials.
            assert op in ("s_cbranch_scc1", "s_cbranch_execz")
            taken = own == 0 if op == "s_cbranch_scc1" else own == 2
        elif op == "s_cbranch_scc0":
            taken = not own
        elif op == "s_cbranch_scc1":
            taken = own
        elif op == "s_cbranch_vccz":
            # Select the initial tail read and its initial publication.
            # The staged store sets s14=-1 on the first owner vote.
            taken = own and visit[pc] == 1
        elif op == "s_cbranch_vccnz":
            taken = own
        elif op == "s_cbranch_execz":
            taken = False
        else:
            raise AssertionError((kind, op))
        pc = target if taken else step[pc]
    raise AssertionError("Nonterminating K loop")


def parse(text):
    asm = []
    code = {}
    for line in text.splitlines():
        match = re.search(r"^\s*(\S+).*//\s*([0-9a-f]+):", line, re.IGNORECASE)
        if not match:
            continue
        pc = int(match[2], 16)
        op = match[1]
        asm.append(line.split("//")[0].strip())
        if op == "s_code_end":
            continue
        target = None
        if "branch" in op:
            delta = int(line.split()[1], 0)
            target = pc + 4 + 4 * ((delta + 32768) % 65536 - 32768)
        code[pc] = (op, target)
    return code, sha256(("\n".join(asm)).encode()).hexdigest()


def check():
    basis = []
    for tag in ("strip_down_256", "fold_down"):
        with (ROOT / (tag + "_isa.csv")).open() as f:
            basis.extend(csv.DictReader(f))
    table = []
    for key, plan in read("traffic").items():
        m = int(key.split("/")[1])
        for slot, s in plan.items():
            if s["kernel"] not in ("fold_down", "strip_down"):
                continue
            text = (ROOT / f"traffic_{m}_{slot}.asm").read_text()
            code, digest = parse(text)
            (entry,) = [
                r
                for r in basis
                if int(r["m"]) == m
                and r["digest"] == digest
                and all(r[k] == str(v) for k, v in s.items())
            ]
            kind = s.get("tail", 3)
            waves = int(entry["wave_count"])
            if kind == 3:
                # 32 main CTAs and 8 narrower remainder CTAs of 8 waves.
                paths = (256, 16, 48)
                assert (
                    "s_cmp_gt_i32 s2, 7 " in text
                    and "v_cmpx_gt_u32_e32 64, v0 " in text
                )
            else:
                # 1 in 4 waves owns a tail tile in each of the 3 modes.
                paths = (waves * 3 // 4, waves // 4)
                assert "0x7f " in text
            assert sum(paths) == waves
            out = {"m": m, "slot": slot, "digest": digest, "tail": kind}
            totals = Counter()
            for own, weight in enumerate(paths):
                counts = trace(code, kind, own)
                out["per_wave_" + str(own)] = sum(counts.values())
                totals.update({op: n * weight for op, n in counts.items()})
            for label, match in (
                ("wmma", "wmma"),
                ("loads", "buffer_load"),
                ("stores", "buffer_store"),
            ):
                observed = sum(v for op, v in totals.items() if match in op)
                assert observed == int(entry["expected_" + label]), (
                    m,
                    slot,
                    label,
                    observed,
                    entry["expected_" + label],
                )
                out[label] = observed
            out.setdefault("per_wave_2", "")
            out["expected_issue"] = sum(totals.values())
            table.append(out)
            print(m, slot, kind, out["loads"], out["stores"], out["expected_issue"])
    records("traffic_paths", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dump", action="store_true")
    if p.parse_args().dump:
        dump()
    check()
