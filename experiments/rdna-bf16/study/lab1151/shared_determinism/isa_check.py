"""Compare object-code instruction streams for paired native/DPP controls."""

import json
import os
import re
import subprocess
from contextlib import nullcontext
from unittest.mock import patch

import flydsl.expr as fx
import torch
from lab1151.isa import LLVM, inspect_code
from lab1151.shared_determinism.dpp import HERE, load
from shared_mlp import ordered
from shared_mlp.grid import geometry


def code(backend, m, stage, cfg):
    up = stage == "up"
    args = geometry(m, 2112, up, 512)
    p = backend.parameters(m, up, backend.Ordered(**cfg), 512, fused_activation=False)
    obj = backend.compile_tile(up, args, p, fx.Stream(None))
    stats = inspect_code(obj)
    assert stats["wavefront_size"] == 32 and stats["dot"] > 0
    assert not stats["scratch"]
    data = obj.binaries()["kernels"]
    llvm = LLVM / "llvm-objdump"
    asm = subprocess.check_output(
        [llvm if llvm.is_file() else llvm.name, "-d", "-"], input=data
    ).decode()
    lines = [
        l.split("//")[0].strip()
        for l in asm.splitlines()
        if l.startswith("\t") and "//" in l
    ]
    # VOPD issues can contain two dot products in one instruction.
    stats["dot_operations"] = sum(inst.count("dot2") for inst in lines)
    shifts = [int(k) for l in lines for k in re.findall("row_shr:(\\d+)", l)]
    clean = [re.sub("row_shr:\\d+", "row_shr:X", l) for l in lines]
    assert shifts, asm[:400]
    return stats, shifts, clean


def main():
    assert (
        os.getenv("ROCR_VISIBLE_DEVICES") == ""
        and os.getenv("FLYDSL_GPU_ARCH") == "gfx1151"
    )
    alt, hashes = load()
    plan = json.loads((HERE / "plan.json").read_bytes())
    output = []
    with (
        torch.inference_mode(),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
    ):
        for m in (1, 2, 4, 8):
            for stage, cfg in plan[str(m)]["ordered"].items():
                native, original, a = code(ordered, m, stage, cfg)
                reverse, control, b = code(alt, m, stage, cfg)
                assert (
                    native["digest"] != reverse["digest"]
                    and native["dot_operations"] == reverse["dot_operations"]
                )
                assert len(original) == len(control)
                assert all(
                    x * y == 8 for x, y in zip(original, control, strict=True)
                ), (original, control)
                if (m, stage) != (8, "up"):
                    assert a == b
                print(
                    m,
                    stage,
                    len(original),
                    "DPP changes",
                    native["dot_operations"],
                    "dots",
                    a == b,
                )
                output.append(
                    {
                        "m": m,
                        "stage": stage,
                        "ordered": native,
                        "dpp": reverse,
                        "initial_shifts": original,
                        "control_shifts": control,
                        "otherwise_identical": a == b,
                    }
                )
    (HERE / "isa_summary.json").write_text(
        json.dumps({"kernels": hashes, "stats": output}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
