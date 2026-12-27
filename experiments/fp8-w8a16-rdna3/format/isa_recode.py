"""Count static opcodes from the same dispatch specialization used in the profiler."""

import contextlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path


def audit(root):
    os.environ.update(
        COMPILE_ONLY="1",
        ARCH="gfx1151",
        FLYDSL_GPU_ARCH="gfx1151",
        FLYDSL_DUMP_IR="1",
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(root),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
    )
    import flydsl.expr as fx
    import torch
    from recode import build

    data = {}
    n, k = 14336, 5120
    for m in (1, 32, 64, 1024):
        data[m] = {}
        tensors = (
            torch.empty((m, k), dtype=torch.bfloat16),
            torch.empty((n, k), dtype=torch.uint8),
            torch.empty(1),
            torch.empty((m, n), dtype=torch.bfloat16),
        )
        for name in (
            "raw",
            "finite",
            "bridge",
            "rotated",
            "exact",
            "raw_128_64",
            "bridge_128_64",
            "exact_128_64",
        ):
            for old in root.glob("*/*_final_isa.s"):
                old.unlink()
            mod = build(name, root).__globals__
            tile = mod["_select_tile"](m, n, k)
            with contextlib.redirect_stdout(sys.stderr):
                mod["_compile_tile"](*tensors, fx.Stream(0), tile)
            (src,) = root.glob("*/*_final_isa.s")
            asm = src.read_text()
            assert ".amdgcn_target" in asm and "gfx1151" in asm
            counts = {
                op: asm.count(op)
                for op in (
                    "v_perm_b32",
                    "v_cvt_f32_f16",
                    "v_fma_mix_f32",
                    "v_mul_f32",
                    "v_wmma_f32_16x16x16_bf16",
                    "v_dot2_f32_bf16",
                    "buffer_load_b128",
                    "scratch_load",
                    "scratch_store",
                )
            }
            counts["vgpr_count"] = int(re.search(r"\.vgpr_count:\s+(\d+)", asm)[1])
            counts["private_bytes"] = int(
                re.search(r"\.private_segment_fixed_size:\s+(\d+)", asm)[1]
            )
            data[m][name] = counts
            print(
                m,
                name,
                counts["v_perm_b32"],
                counts["v_cvt_f32_f16"],
                counts["vgpr_count"],
                flush=True,
            )
    return data


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        result = audit(Path(tmp))
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
