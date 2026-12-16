"""Verify the fused QKV path on partial and full 16-row tiles."""

import contextlib
import io
import json
import os
import sys
from pathlib import Path

folder = Path(sys.argv[1]).resolve()
idx = int(sys.argv[2])
negative = "--controls" in sys.argv
tag = "control" if negative else "isa"
dump = folder / f"asm-{tag}-{idx}"
dump.mkdir(parents=True, exist_ok=True)
os.environ.update(
    FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
)
import torch
from audit import metadata
from pair_shapes import audited, controls
from vllm.model_executor.kernels.linear.nvfp4.rdna4 import activation, config

with torch.inference_mode(), (folder / f"{tag}{idx}.jsonl").open("w") as file:
    for i, (n, k) in enumerate(controls() if negative else audited()):
        if i % int(sys.argv[3]) != idx:
            continue
        w, c = config.select_activation(16, n, k)
        shape = ((n + 63) // 64, k // 64, 64)
        wt = torch.full((*shape, 32), 0x22, dtype=torch.uint8, device="cuda")
        wt[:, :, 1::2, :].fill_(0xAA)
        scale = torch.full((*shape, 4), 0x30, dtype=torch.uint8, device="cuda")
        factor = torch.full((1,), 0.25, device="cuda")
        x = torch.tensor([1, -2, 4, 0] * 4, device="cuda", dtype=torch.bfloat16)[
            :, None
        ].repeat(1, k)
        expected = (x[:, :1].float() * (k / 8)).bfloat16().repeat(1, n)
        expected[:, 1::2].neg_()
        for p in dump.rglob("*final_isa.s"):
            p.unlink()
        for m in range(9, 17):
            assert config.select_activation(m, n, k) == (w, c) and c == 32
            out = x.new_full((m, n), float("nan"))
            with contextlib.redirect_stdout(io.StringIO()):
                activation.quantize_or_dot(x[:m], wt, scale, factor, out, w, c)
            torch.testing.assert_close(out, expected[:m], atol=0, rtol=0)
        meta = metadata(dump, "v_wmma_f32_16x16x16_fp8_fp8")
        packed = any(
            "v_pk_max_u16" in p.read_text() for p in dump.rglob("*final_isa.s")
        )
        assert packed != negative, (n, k)

        assert not any(
            meta[name]
            for name in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        )
        print(
            json.dumps(dict(n=n, k=k, width=w, columns=c, **meta)),
            file=file,
            flush=True,
        )
