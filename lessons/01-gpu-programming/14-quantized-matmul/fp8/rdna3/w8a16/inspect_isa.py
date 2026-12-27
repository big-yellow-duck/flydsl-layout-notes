"""Compile each dispatch path from CPU placeholders and check the AMDGPU ISA."""

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import runpy
import sys
import tempfile
from pathlib import Path


def check_launch(asm, tile, meta, counts, m, n):
    """Verify the native ABI and memory allocations against the selected tile."""
    # Offsets and sizes are in bytes. The B pointer needs 4 bytes of padding.
    arguments = [
        (int(offset), int(size), kind)
        for offset, size, kind in re.findall(
            r"\.offset:\s+(\d+)\s+\.size:\s+(\d+)\s+\.value_kind:\s+(\w+)", asm
        )
    ]
    expected = [
        (0, 8, "global_buffer"),  # A
        (8, 4, "by_value"),  # M of A
        (16, 8, "global_buffer"),  # B
        (24, 8, "global_buffer"),  # scales
        (32, 8, "global_buffer"),  # C
        (40, 4, "by_value"),  # M of C
    ]
    if (
        arguments != expected
        or asm.count(".value_kind:") != len(expected)
        or meta["kernarg_segment_size"] != 44
    ):
        raise RuntimeError(f"unexpected kernel arguments for {tile.name}: {arguments}")
    required = re.search(r"\.reqd_workgroup_size:\s+- (\d+)\s+- (\d+)\s+- (\d+)", asm)
    block = [tile.threads_per_block, 1, 1]
    if (
        meta["max_flat_workgroup_size"] != tile.threads_per_block
        or not required
        or [int(x) for x in required.groups()] != block
    ):
        raise RuntimeError(f"wrong workgroup size for {tile.name}")
    if not counts["buffer_load_b128"]:
        raise RuntimeError(f"missing vector buffer loads for {tile.name}")
    if tile.dot:
        shared_bytes = 0
    else:
        if not counts["ds_load_b128"] or not counts["ds_store_b128"]:
            raise RuntimeError(f"missing vector LDS copies for {tile.name}")
        pitch = tile.stage_k + 8 if tile.lds_mode == "padding" else tile.stage_k
        panel_bytes = 2 * (tile.block_m + tile.block_n) * pitch
        shared_bytes = panel_bytes * tile.lds_buffer_stages * tile.split_k
        if tile.split_k > 1:
            shared_bytes += 4 * tile.block_m * tile.block_n * tile.split_k
    if meta["group_segment_fixed_size"] != shared_bytes:
        raise RuntimeError(f"wrong LDS size for {tile.name}, expected {shared_bytes}")
    meta.update(
        assembly_sha256=hashlib.sha256(asm.encode()).hexdigest(),
        block=block,
        tile=[tile.block_m, tile.block_n, tile.stage_k],
        waves_per_split=[tile.waves_m, tile.waves_n],
        split_k=tile.split_k,
        group_m=tile.group_m,
        lds_buffer_stages=tile.lds_buffer_stages,
        lds_mode=tile.lds_mode,
        overlap=tile.overlap,
        stagger_k=tile.stagger_k,
        dot=tile.dot,
        grid=[
            n // tile.block_n * tile.group_m,
            math.ceil(m / (tile.block_m * tile.group_m)),
            1,
        ],
    )


def audit(arch, work):
    os.environ.update(
        COMPILE_ONLY="1",
        ARCH=arch,
        FLYDSL_GPU_ARCH=arch,
        FLYDSL_DUMP_IR="1",
        FLYDSL_DEBUG_DUMP_ASM="1",
        FLYDSL_DUMP_DIR=str(work),
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
    )
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import torch
    from flydsl.utils import env

    if not env.compile.compile_only:
        raise RuntimeError("require compile-only mode")
    rows = []
    for path in sorted(Path(__file__).parent.glob("[0-9][0-9]-*/solution.py")):
        module = runpy.run_path(str(path))
        selector = module.get("_select_tile")
        shapes = [(1, 14336, 5120)]
        if selector:
            shapes += [(m, 14336, 5120) for m in (8, 16, 32, 64, 128, 256, 512, 1024)]
            shapes += [
                (16, 64, 384),
                (17, 64, 64),
                (32, 5120, 6144),
                (64, 5120, 6144),
                (64, 5184, 512),
                (128, 5184, 512),
                (9, 16, 16),
                (11, 16, 32),
            ]
        modes = (False, True) if selector else (False,)
        for (m, n, k), channel in itertools.product(shapes, modes):
            tile = selector(m, n, k) if selector else None
            schedule = (tile.name, tile.group_m) if tile else None
            tensors = (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((n, k), dtype=torch.uint8),
                torch.empty(n if channel else 1),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
            for stale in work.glob("*/*_final_isa.s"):
                stale.unlink()
            with contextlib.redirect_stdout(sys.stderr):
                if tile:
                    # Exercise the same specialization and ABI as the live dispatcher.
                    module["_compile_tile"](*tensors, fx.Stream(0), tile)
                else:
                    args = [
                        flyc.from_torch_tensor(x, use_32bit_stride=True)
                        for x in tensors
                    ]
                    args[0].mark_shape_dynamic(0)
                    args[3].mark_shape_dynamic(0)
                    launch = module["_launch_matmul_fp8"]
                    if path.parent.name == "02-packed-decode":
                        flyc.compile(
                            launch, *args, n, k, fx.Stream(0), CHANNEL=False, UNROLL=4
                        )
                    else:
                        flyc.compile(launch, *args, n, k, fx.Stream(0), CHANNEL=False)
            (src,) = work.glob("*/*_final_isa.s")
            asm = src.read_text()
            if not re.search(r"\.amdgcn_target .*" + arch, asm):
                raise RuntimeError(asm.splitlines()[0])
            meta = {}
            for field in (
                "vgpr_count",
                "group_segment_fixed_size",
                "private_segment_fixed_size",
                "kernarg_segment_size",
                "max_flat_workgroup_size",
            ):
                meta[field] = int(re.search(r"\." + field + r":\s+(\d+)", asm)[1])
            counts = {
                op: asm.count(op)
                for op in (
                    "v_wmma_f32_16x16x16_bf16",
                    "v_dot2_f32_bf16",
                    "v_perm_b32",
                    "buffer_load_b128",
                    "ds_load_b128",
                    "ds_store_b128",
                    "scratch_load",
                    "scratch_store",
                )
            }
            if tile:
                check_launch(asm, tile, meta, counts, m, n)
            dot = tile and tile.dot
            if not counts["v_dot2_f32_bf16" if dot else "v_wmma_f32_16x16x16_bf16"]:
                raise RuntimeError(
                    f"missing compute instruction for {schedule}: {counts}"
                )
            if (
                meta["private_segment_fixed_size"]
                or counts["scratch_load"]
                or counts["scratch_store"]
            ):
                raise RuntimeError(
                    f"unexpected scratch use for {schedule}, {(m, n, k)}"
                )
            rows.append(
                {
                    "lesson": path.parent.name,
                    "schedule": schedule,
                    "shape": [m, n, k],
                    "scale": "channel" if channel else "tensor",
                    **meta,
                    **counts,
                }
            )
    if not rows:
        raise RuntimeError("no lesson solutions found")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", choices=["gfx1100", "gfx1151"])
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as work:
        print(
            json.dumps(
                {
                    "arch": args.arch,
                    "compile_only": True,
                    "kernels": {
                        path.parent.name[:2]: hashlib.sha256(
                            path.read_bytes()
                        ).hexdigest()
                        for path in sorted(
                            Path(__file__).parent.glob("[0-9][0-9]-*/solution.py")
                        )
                    },
                    "rows": audit(args.arch, Path(work)),
                },
                indent=2,
            )
        )
