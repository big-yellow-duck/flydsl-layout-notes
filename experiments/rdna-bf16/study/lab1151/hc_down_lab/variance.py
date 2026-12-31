"""Track ISA stability of low-M probes independently of functional accuracy."""

import argparse
import csv
import json
import os
from collections import Counter

from .grid import ROOT, read, records, route, save
from .report import low_metadata


def compare():
    with (ROOT / "latest_low_isa.csv").open() as f:
        rows = list(csv.DictReader(f))
    original = read("extra_grid")
    winners = read("low_pass")
    seen = set()
    changes = []
    results = []
    for r in rows:
        key = r["key"]
        m = int(key.split("/")[1])
        s = json.loads(r["spec"])
        assert s in original[key] and (key, r["spec"]) not in seen
        seen.add((key, r["spec"]))
        prior = low_metadata(m, s)
        changed = {
            k: (prior[k], v)
            for k, v in r.items()
            if k not in ("spec", "digest", "table") and v != prior[k]
        }
        same = prior["digest"] == r["digest"]
        promoted = s in winners[key]
        assert same or not promoted, (key, s, "accepted code changed")
        if same:
            assert not changed
        else:
            # The target experiment still compiled to the original launch
            # geometry, register counts, LDS allocation and load/store counts.
            assert changed and set(changed) <= {"dot", "waits", "instructions"}, (
                s,
                changed,
            )
            changes.append((key, s))
        results.append(
            {
                "m": m,
                "selected": promoted,
                "same_digest": same,
                "prior": prior["digest"],
                "latest": r["digest"],
                "diff": json.dumps(changed, sort_keys=True),
                "spec": r["spec"],
            }
        )
    assert len(seen) == sum(map(len, original.values()))
    assert sum(r["selected"] for r in results) == len(winners)
    records("low_recompile", results)
    print(
        len(results) - len(changes),
        "/",
        len(results),
        "unchanged digests, all",
        len(winners),
        "winners exact",
    )
    print(
        "Changes by row count and family",
        Counter((k.split("/")[1], s["kernel"]) for k, s in changes),
    )
    selected = {k: list(v) for k, v in winners.items()}
    for k, s in changes:
        selected[k].append(s)
    save("stability_raw", selected)
    save("drift_grid", {k: v for k, v in selected.items() if len(v) > 1})


def compile_again(tag, reverse):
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

    def record(*a, **k):
        binary = isa.build(*a, **k)
        info = isa.inspect_code(binary)
        asm = subprocess.check_output(
            [isa.LLVM / "llvm-objdump", "-d", "-"], input=binary.binaries()["kernels"]
        ).decode()
        decoded = [
            (s.split("//")[0].strip(), int(s.split("//")[1].split(":")[0], 16))
            for s in asm.splitlines()
            if s.startswith("\t") and "//" in s and "s_code_end" not in s
        ]
        lines = [op for op, _ in decoded]
        counts = [s.count("dot2") for s in lines]
        assert max(counts) in (1, 2)
        # The packed epilogue branches on VCC after the barrier to select
        # the storing wave. Check the static dot count only when no branch
        # skips or revisits any part of the unrolled arithmetic.
        last_dot = max(pc for op, pc in decoded if "dot2" in op)
        for op, pc in decoded:
            if "branch" in op:
                kind, offset = op.split()
                assert kind in ("s_cbranch_execz", "s_cbranch_vccz"), op
                delta = (int(offset, 0) + 32768) % 65536 - 32768
                assert min(pc, pc + 4 * (delta + 1)) > last_dot, (op, pc, last_dot)
        assert sum(counts) == 128 * m * spec["cols"] // spec["waves"]
        info.update(
            live=len(lines),
            dot_ops=sum(counts),
            dual_dot=counts.count(2),
            dual=sum(" :: " in s for s in lines),
        )

        def launch(*args):
            isa.calls.append(info)

        return launch

    rows = []
    samples = [(key, s) for key, opts in read("stability_raw").items() for s in opts]
    if reverse:
        samples.reverse()
    with (
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(flyc, "compile", side_effect=record),
        torch.inference_mode(),
    ):
        for key, spec in samples:
            m = int(key.split("/")[1])
            assert key == route(m)
            (obj,) = isa.measure(key, spec)
            rows.append({"m": m, "spec": json.dumps(spec, sort_keys=True), **obj})
            print(
                m,
                spec["kernel"],
                obj["digest"][:12],
                obj["dot_ops"],
                obj["dual_dot"],
                flush=True,
            )
    records(tag, rows)


def summarize():
    def get(tag):
        with (ROOT / (tag + ".csv")).open() as f:
            return list(csv.DictReader(f))

    a, b = get("stability_a"), get("stability_b")
    old = {
        (r["m"], json.dumps(json.loads(r["spec"]), sort_keys=True)): r
        for r in get("low_recompile")
    }
    out = []
    for r, s in zip(a, reversed(b), strict=True):
        assert r["spec"] == s["spec"] and r["m"] == s["m"]
        control = old[r["m"], r["spec"]]
        ids = [control["prior"], control["latest"], r["digest"], s["digest"]]
        assert control["selected"] == "False" or len(set(ids)) == 1
        assert r["dot_ops"] == s["dot_ops"]
        out.append(
            {
                "m": r["m"],
                "accepted": control["selected"],
                "unique": len(set(ids)),
                "dot_ops": r["dot_ops"],
                "double_a": r["dual_dot"],
                "double_b": s["dual_dot"],
                "waits_a": r["waits"],
                "waits_b": s["waits"],
                "a": r["digest"],
                "b": s["digest"],
                "spec": r["spec"],
            }
        )
    records("stability_summary", out)
    print(len(out), "families", Counter((r["accepted"], r["unique"]) for r in out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compile")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    if args.compile:
        compile_again(args.compile, args.reverse)
    elif args.summary:
        summarize()
    else:
        compare()
