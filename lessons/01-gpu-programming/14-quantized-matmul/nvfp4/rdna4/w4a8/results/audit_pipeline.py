"""Verify every changed conversion and WMMA schedule and inspect compiled loads."""

import contextlib
import io
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

output = Path(sys.argv[1]).resolve()
dump = output / "pipeline-isa"
dump.mkdir(parents=True, exist_ok=True)
os.environ.update(
    FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
)
import torch
from audit import metadata
from pipeline_shapes import cases
from previous import config as old
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.nvfp4.rdna4 import activation, config, wmma


def variants():
    groups = {}
    for n, k, ms in cases():
        for m in ms:
            width, columns = config.select_activation(m, n, k)
            if columns or config.overlap_rows(m, n, k):
                continue
            tile = config.select_schedule(m, n, k)
            if config.stream_activation(m, n, k) != old.stream_activation(m, n, k):
                assert config.stream_activation(m, n, k)
                assert not config.activation_counter_count(tile, m, n, k, width)
                key = (k, width, None)
                groups.setdefault(key, []).append((m, n, k))
            if asdict(tile) != asdict(old.select_schedule(m, n, k)):
                key = (k, 0, tile)
                groups.setdefault(key, []).append((m, n, k))
    # Exercise all other K and conversion-width pairs reached by the
    # prefill rule, including the K=7168 width switch at M=576.
    for k in range(2048, 8193, 256):
        for m in (512, 1024):
            n = 4096
            a = config.select_activation(m, n, k)
            if a is None:
                continue
            width, columns = a
            assert not columns and k % (32 * width) == 0
            assert config.stream_activation(m, n, k)
            groups.setdefault((k, width, None), [(m, n, k)])
    return groups


def check(m, n, k, width, tile):
    x = torch.randn((m + 1, k), device="cuda", dtype=torch.bfloat16)[1:]
    x[::17] = 0
    x[1::31] *= 2**-18
    fp8, scale = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    if width:
        dst = x.new_empty((m, n))
        a, tokens = activation.quantize_or_dot(x, None, None, None, dst, width, 0)
        assert torch.equal(a.view(torch.int32), fp8.view(torch.int32))
        assert torch.equal(tokens, scale.flatten())
        return
    shape = ((n + 63) // 64, k // 64, 64)
    weights = torch.randint(256, (*shape, 32), device="cuda", dtype=torch.uint8)
    scales = torch.randint(48, 66, (*shape, 4), device="cuda", dtype=torch.uint8)
    factor = torch.tensor([0.125], device="cuda")
    dst = x.new_full((m + 2, n), -7)
    ref = torch.empty_like(dst[1:-1])
    args = (fp8, weights, scales, factor, scale.flatten())
    before = config.NvFp4GemmConfig(**asdict(old.select_schedule(m, n, k)))
    wmma.packed_wmma(*args, ref, before)
    wmma.packed_wmma(*args, dst[1:-1], tile)
    assert torch.equal(dst[1:-1], ref)
    assert (dst[0] == -7).all() and (dst[-1] == -7).all()


torch.manual_seed(69213)
with torch.inference_mode(), (output / "isa.jsonl").open("w") as file:
    for (_, width, tile), shapes in variants().items():
        for p in dump.rglob("*final_isa.s"):
            p.unlink()
        for shape in shapes:
            with contextlib.redirect_stdout(io.StringIO()):
                check(*shape, width, tile)
        hint = "TH_LOAD_NT_HT" if width else "TH_LOAD_RT_NT"
        matches = [p for p in dump.rglob("*final_isa.s") if hint in p.read_text()]
        assert len(matches) == 1, (shapes, matches)
        path = matches[0]
        meta = metadata(
            path.parent, "v_cvt_pk_fp8_f32" if width else "v_wmma_f32_16x16x16_fp8_fp8"
        )
        loads = len(re.findall(r"\bbuffer_load_.*?\b" + hint + r"\b", path.read_text()))
        assert loads > 0
        assert not any(
            meta[key]
            for key in (
                "sgpr_spill_count",
                "vgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        )
        print(
            json.dumps(
                dict(
                    shapes=shapes,
                    width=width,
                    tile=asdict(tile) if tile else None,
                    loads=loads,
                    hint=hint,
                    **meta,
                )
            ),
            file=file,
            flush=True,
        )
