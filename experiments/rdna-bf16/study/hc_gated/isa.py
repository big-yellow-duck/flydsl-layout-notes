"""Compile without a device. Drop spill code and exact duplicates per shape."""

import argparse, json, os
from importlib import import_module
from pathlib import Path

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from lab1151.isa import inspect_code
from .plans import resolve, parse


def compile_plan(key, spec):
    arch, m, pitch = parse(key)
    assert os.environ["FLYDSL_GPU_ARCH"] == arch
    module = import_module("hc_gated." + spec["kernel"])
    _, cfg = resolve(spec)
    if not cfg.silu:
        pitch = 256
    params = (module._constants if spec["kernel"] == "dot" else module.parameters)(
        m, cfg
    )
    tensors = [
        flyc.from_torch_tensor(
            torch.empty((r, p), dtype=torch.bfloat16)[:, :n], use_32bit_stride=True
        )
        for r, p, n in [
            (m, pitch, 256),
            (8192, 256, 256),
            (m, 8192, 8192),
            (m, 2048, 2048),
        ]
    ]
    code = flyc.compile(
        module._launch, *tensors, *params, fx.Stream(None), compile_only=True
    )
    return inspect_code(code)


def spilled(row):
    return any(
        row[k]
        for k in (
            "private_segment_fixed_size",
            "scratch",
            "vgpr_spill_count",
            "sgpr_spill_count",
        )
    )


def identity(key, v):
    return key, json.dumps(v, sort_keys=True, separators=(",", ":"))


def run(args):
    jobs = json.loads(args.plan.read_bytes())
    jobs = {k: v if isinstance(v, list) else [v] for k, v in jobs.items()}
    path = args.out.with_suffix(".isa.jsonl")
    seen = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            seen[identity(row["key"], row["spec"])] = row
    t = 0
    with path.open("a") as f:
        for k, choices in jobs.items():
            for v in choices:
                idx = identity(k, v)
                if idx in seen:
                    continue
                result = compile_plan(k, v)
                row = dict(key=k, spec=v, **result)
                assert row["wavefront_size"] == 32
                print(json.dumps(row, sort_keys=True), file=f, flush=True)
                seen[idx] = row
                t += 1
                if t % 50 == 0:
                    print(k, t, flush=True)
                if args.limit and t >= args.limit:
                    return
    out = {}
    private = total = 0
    for k, choices in jobs.items():
        distinct = {}
        for v in choices:
            row = seen[identity(k, v)]
            total += 1
            if spilled(row):
                private += 1
                if args.check:
                    raise ValueError((k, v, "scratch"))
                continue
            # Same outer dispatch is necessary too. Distinguish the case
            # where SiLU is evaluated by a separate kernel.
            digest = (row["digest"], v["silu"])
            distinct.setdefault(digest, v)
        assert distinct, k
        out[k] = list(distinct.values())
    print(
        "launched",
        total,
        "scratch",
        private,
        "unique clean",
        sum(map(len, out.values())),
    )
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--check", action="store_true")
    with torch.inference_mode():
        run(ap.parse_args())
