"""Audit all 16-column increments within the short-batch dispatch range."""

import contextlib
import io
import json
import os
import sys
from itertools import product
from pathlib import Path

folder = Path(sys.argv[1]).resolve()
idx = int(sys.argv[2])
dump = folder / f"asm{idx}"
dump.mkdir(parents=True, exist_ok=True)
os.environ.update(
    FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
)
import torch
from audit import metadata
from vllm.model_executor.kernels.linear.nvfp4.rdna4 import activation, config


def short_options():
    for k, n in product((7168, 8192), range(384, 2049, 16)):
        seen = set()
        for m in (2, 3, 4):
            rows = config.small_wmma_rows(m, n, k)
            if not rows or rows in seen:
                continue
            seen.add(rows)
            w, c = config.select_activation(m, n, k)
            assert k * rows % (32 * w) == 0 and n % c == 0
            yield n, k, w, rows, c


def packed_options():
    from previous.config import select_activation

    for k, limit in (
        (2048, 8192),
        (5120, 51200),
        (6144, 24576),
        (7168, 8192),
        (8192, 8192),
    ):
        for n in range(256, limit + 1, 32):
            for rows in (8, 16):
                w, c = config.select_activation(rows, n, k)
                if (w, c) != select_activation(rows, n, k):
                    assert c == 32 and (k * rows) % (32 * w) == 0
                    yield n, k, w, rows, c


packed = "--packed-max" in sys.argv
options = packed_options if packed else short_options
with torch.inference_mode(), (folder / f"isa{idx}.jsonl").open("w") as file:
    for i, (n, k, w, rows, c) in enumerate(options()):
        if i % int(sys.argv[3]) != idx:
            continue
        # FP4 ±1 on alternating columns, FP8 group scale 0.5 and tensor scale 0.25.
        shape = ((n + 63) // 64, k // 64, 64)
        weight = torch.full((*shape, 32), 0x22, dtype=torch.uint8, device="cuda")
        weight[:, :, 1::2, :].fill_(0xAA)
        scale = torch.full((*shape, 4), 0x30, dtype=torch.uint8, device="cuda")
        factor = torch.full((1,), 0.25, device="cuda")
        x = torch.tensor([1, -2, 4, 0] * 4, device="cuda", dtype=torch.bfloat16)[
            :rows, None
        ].repeat(1, k)
        expected = (x[:, :1].float() * (k / 8)).bfloat16().repeat(1, n)
        expected[:, 1::2].neg_()
        for p in dump.rglob("*final_isa.s"):
            p.unlink()
        if packed:
            from previous.config import select_activation

            batches = [
                m
                for m in range(5, 17)
                if config.select_activation(m, n, k) == (w, c)
                and (w, c) != select_activation(m, n, k)
                and (8 if m <= 8 else 16) == rows
            ]
        else:
            batches = [m for m in (2, 3, 4) if config.small_wmma_rows(m, n, k) == rows]
        assert batches
        for m in batches:
            assert config.select_activation(m, n, k) == (w, c)
            out = x.new_full((m, n), float("nan"))
            with contextlib.redirect_stdout(io.StringIO()):
                activation.quantize_or_dot(x[:m], weight, scale, factor, out, w, c)
            torch.testing.assert_close(out, expected[:m], atol=0, rtol=0)
        meta = metadata(dump, "v_wmma_f32_16x16x16_fp8_fp8")
        if packed:
            assert any(
                "v_pk_max_u16" in p.read_text() for p in dump.rglob("*final_isa.s")
            )
        ok = not any(
            meta[key]
            for key in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        )
        print(
            json.dumps(
                dict(
                    n=n,
                    k=k,
                    width=w,
                    rows=rows,
                    columns=c,
                    i=i,
                    ok=ok,
                    batches=batches,
                    **meta,
                )
            ),
            file=file,
            flush=True,
        )
