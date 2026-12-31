"""Compile real launch signatures offline and record AMDGPU metadata.

Use with ROCR_VISIBLE_DEVICES="" FLYDSL_GPU_ARCH=gfx1151. No device buffers
are created. The production wrappers choose the precise pitches and guards.
"""

import argparse, csv, hashlib, inspect, json, re, os, subprocess, sysconfig
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import flydsl.compiler as flyc
import torch
from lab1151.rdna_linear.ops import resolve
from fp32_head.ops import resolve as fp32
from fp32_head.softcap import resolve as capped

LLVM = Path(sysconfig.get_path("purelib")) / "_rocm_sdk_core/lib/llvm/bin"
build = flyc.compile
calls = []


def inspect_code(obj):
    data = obj.binaries()["kernels"]

    def llvm(tool, arg):
        cmd = LLVM / tool
        return subprocess.check_output(
            [cmd if cmd.is_file() else tool, arg, "-"], input=data
        ).decode()

    meta = llvm("llvm-readobj", "--notes")
    assert os.environ["FLYDSL_GPU_ARCH"] in meta
    stats = {
        name: int(re.search(r"\." + name + r":\s*(\d+)", meta)[1])
        for name in [
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "group_segment_fixed_size",
            "wavefront_size",
        ]
    }
    asm = llvm("llvm-objdump", "-d")
    lines = [
        s.split("//")[0].strip()
        for s in asm.splitlines()
        if s.startswith("\t") and "//" in s
    ]
    assert lines
    op = Counter(s.split()[0] for s in lines if s)
    for tag, patterns in {
        "wmma": ["wmma"],
        "dot": ["dot2"],
        "barriers": ["barrier"],
        "waits": ["waitcnt"],
        "reads": ["ds_load", "ds_read"],
        "writes": ["ds_store", "ds_write"],
        "loads": ["buffer_load", "global_load"],
        "stores": ["buffer_store", "global_store"],
        "scratch": ["scratch_"],
    }.items():
        stats[tag] = sum(
            n for code, n in op.items() if any(p in code for p in patterns)
        )
    stats.update(
        instructions=len(lines),
        digest=hashlib.sha256("\n".join(lines).encode()).hexdigest(),
    )
    return stats


def compile_one(launch, *params, compile_only=False):
    assert compile_only
    stats = inspect_code(build(launch, *params, compile_only=True))

    def run(*args):
        calls.append(stats)

    return run


def measure(key, spec):
    arch, m, n, k, s = key.split("/")
    assert arch == os.environ["FLYDSL_GPU_ARCH"]
    if arch != "gfx1151":
        assert spec["kernel"] in ("row_dot", "iterate", "quadrant"), (
            "Only compare shared launches across targets"
        )
    m, n, k, s = map(int, (m, n, k, s))
    op, cfg = (
        fp32
        if spec["kernel"].startswith("head_")
        else capped
        if spec["kernel"].startswith("capped_")
        else resolve
    )(spec)
    project = inspect.unwrap(op)
    x = torch.empty((m, k), dtype=torch.bfloat16)
    w = torch.empty((n, s), dtype=x.dtype)[:, :k]
    calls.clear()
    with patch.dict(project.__globals__, projection_shape=lambda a, b: (m, n, k)):
        project(x, w, cfg)
    assert calls
    return list(calls)


def main(paths, out):
    assert os.environ["FLYDSL_GPU_ARCH"] in ("gfx1151", "gfx1100", "gfx1201")
    seen = set()
    with (
        patch.object(torch.cuda, "current_stream", return_value=None),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(flyc, "compile", side_effect=compile_one),
        torch.inference_mode(),
        out.open("w") as handle,
    ):
        writer = None
        for p in paths:
            for key, options in json.loads(p.read_bytes()).items():
                if not key.startswith(os.environ["FLYDSL_GPU_ARCH"] + "/"):
                    continue
                for spec in options if isinstance(options, list) else [options]:
                    record = json.dumps(spec, sort_keys=True, separators=(",", ":"))
                    if (key, record) in seen:
                        continue
                    seen.add((key, record))
                    blocks = measure(key, spec)
                    for j, b in enumerate(blocks):
                        row = dict(
                            table=p.name,
                            key=key,
                            spec=record,
                            kernel=spec["kernel"],
                            part=j,
                            **b,
                        )
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    if len(seen) % 100 == 0:
                        handle.flush()
                        print("checked", len(seen), flush=True)
    rows = list(csv.DictReader(out.open()))
    spills = [
        r
        for r in rows
        if any(
            int(r[q])
            for q in (
                "private_segment_fixed_size",
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch",
            )
        )
    ]
    print(
        len(seen),
        "cases",
        len(rows),
        "launches",
        len({r["digest"] for r in rows}),
        "binaries",
        len(spills),
        "with private storage or spills",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("plans", nargs="+", type=Path)
    a = p.parse_args()
    main(a.plans, a.out)
