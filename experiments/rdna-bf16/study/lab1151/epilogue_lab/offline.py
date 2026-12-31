"""Compile one true projection signature and inspect the actual gfx1151 kernel."""

import argparse
import inspect
import json
import os
import subprocess
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

assert os.environ.get("ROCR_VISIBLE_DEVICES") == ""
assert os.environ.get("FLYDSL_GPU_ARCH") == "gfx1151"

import flydsl.compiler as flyc
import torch
from lab1151.isa import LLVM, inspect_code
from lab1151.rdna_linear.execute import _COMPILED, _PLANS
from lab1151.rdna_linear.ops import resolve

ROOT = Path(__file__).resolve().parent


def compile_variant(m, n, k, pitch, spec, label):
    _COMPILED.clear()
    _PLANS.clear()
    if spec["kernel"] == "vector_store":
        from .vector_store import VectorStoreConfig, matmul_vector_store

        op = matmul_vector_store
        cfg = VectorStoreConfig(**{q: v for q, v in spec.items() if q != "kernel"})
    elif "width" in spec:
        from .trial import EpiConfig, matmul_prefetch

        op = matmul_prefetch
        cfg = EpiConfig(**{q: v for q, v in spec.items() if q != "kernel"})
    else:
        op, cfg = resolve(spec)
    project = inspect.unwrap(op)
    x = torch.empty((m, k), dtype=torch.bfloat16)
    w = torch.empty((n, pitch), dtype=x.dtype)[:, :k]
    build = flyc.compile
    launch = []

    def capture(*args, compile_only=False):
        obj = build(*args, compile_only=True)
        launch.append(obj)
        return lambda *params: None

    with (
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(flyc, "compile", side_effect=capture),
        patch.dict(project.__globals__, projection_shape=lambda a, b: (m, n, k)),
        torch.inference_mode(),
    ):
        project(x, w, cfg)
    (obj,) = launch
    data = obj.binaries()["kernels"]
    stats = inspect_code(obj)
    asm = subprocess.check_output(
        [LLVM / "llvm-objdump", "-d", "-"], input=data
    ).decode()
    path = ROOT / "isa"
    path.mkdir(exist_ok=True)
    ops = Counter(
        line.split()[0]
        for line in asm.splitlines()
        if line.startswith("\t") and "//" in line
    )
    stats["opcounts"] = {
        op: v
        for op, v in ops.items()
        if any(
            s in op
            for s in (
                "store",
                "cvt",
                "perm",
                "dpp",
                "bfe",
                "cndmask",
                "bfi",
                "cmp_",
                "lshr",
                "add_nc",
                "and_b32",
                "mul_lo",
            )
        )
    }
    stats["dpp"] = asm.count("dpp")
    stats["body_instructions"] = stats["instructions"] - ops["s_code_end"]
    result = {"stats": stats, "spec": spec, "shape": [m, n, k, pitch]}
    if label:
        (path / (label + ".s")).write_text(asm)
        (path / (label + ".json")).write_text(json.dumps(result, indent=2) + "\n")
        print(label, stats, flush=True)
    return result


def batch(shapes, plan, name):
    from .runner import QGRAPHS, SHAPES, variants

    with (ROOT / (name + ".jsonl")).open("w") as out:
        for case in shapes:
            sid, m = map(int, case.split("/"))
            n, k, s = SHAPES[sid]
            key = f"gfx1151/{m}/{n}/{k}/{s}"
            tests = variants(QGRAPHS[key][0], plan)
            for i, spec in enumerate(tests):
                row = compile_variant(m, n, k, s, spec, None)
                st = row["stats"]
                print(
                    case,
                    i,
                    spec.get("width", 0),
                    spec.get("fast_rne", 0),
                    *[
                        st[f]
                        for f in (
                            "wmma",
                            "stores",
                            "instructions",
                            "vgpr_count",
                            "scratch",
                        )
                    ],
                    flush=True,
                )
                row.update(key=key, idx=i)
                print(json.dumps(row), file=out, flush=True)


def inspect_plan(name, save=False):
    assert Path(name).name == name
    plan = json.loads((ROOT / (name + ".json")).read_text())
    with (ROOT / (name + "_isa.jsonl")).open("w") as out:
        for key, specs in plan.items():
            shape = tuple(map(int, key.split("/")[1:]))
            for idx, spec in enumerate(specs):
                label = f"{name}_{key.replace('/', '_')}_{idx}" if save else None
                row = compile_variant(*shape, spec, label)
                st = row["stats"]
                print(
                    key,
                    idx,
                    st["vgpr_count"],
                    st["scratch"],
                    st["instructions"],
                    flush=True,
                )
                row.update(key=key, idx=idx)
                print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shape", type=int, nargs=4, default=[512, 8192, 256, 256])
    p.add_argument("--widths", type=int, nargs="+", default=[0])
    p.add_argument("--override", type=json.loads, default={})
    p.add_argument("--tag", default="")
    p.add_argument("--plan", default="pilot")
    p.add_argument("--batch", nargs="+")
    p.add_argument("--input")
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    if a.input:
        inspect_plan(a.input, a.save)
        raise SystemExit(0)
    if a.batch:
        batch(a.batch, a, a.tag or "pilot_isa")
        raise SystemExit(0)
    key = "gfx1151/" + "/".join(map(str, a.shape))
    qgraphs = json.loads((ROOT.parent / "runs/qgraphs.json").read_text())
    spec = qgraphs[key][0] | a.override
    for width in a.widths:
        cfg = spec | {"width": width} if width else spec
        compile_variant(*a.shape, cfg, f"{a.tag}m{a.shape[0]}_w{width}")
