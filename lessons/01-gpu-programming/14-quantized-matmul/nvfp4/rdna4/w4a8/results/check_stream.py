"""Check streamed KV-A conversion in isolation and compare dynamic layer results."""

import contextlib
import io
import json
import os
import sys
from pathlib import Path

folder = Path(sys.argv[1]).resolve()
dump = folder / "isa"
dump.mkdir(parents=True, exist_ok=True)
os.environ.update(
    FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
)
import torch
from audit import metadata
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.nvfp4.rdna4 import activation, config

n, k = 576, 7168
torch.manual_seed(7384)
with torch.inference_mode():
    checks = []
    seen = set()
    for m in (
        224,
        256,
        288,
        319,
        320,
        447,
        448,
        512,
        576,
        577,
        960,
        961,
        1024,
        1025,
        1279,
        1280,
        1281,
        1536,
        1664,
        1695,
        1792,
    ):
        width, columns = config.select_activation(m, n, k)
        assert not columns
        streamed = config.stream_activation(m, n, k)
        key = width, streamed
        assert config.stream_activation(m, n, k, chunk=True) == (m == 1024 or m >= 1280)
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        x[1].mul_(1e-7)
        x[2, 0::2] = -0.0
        x[3, 1::2] = -1024.0
        dst = x.new_empty((m, n))
        with contextlib.redirect_stdout(io.StringIO()):
            a, s = activation.quantize_or_dot(x, None, None, None, dst, width, 0)
        ref, sc = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        assert torch.equal(a.view(torch.int32), ref.view(torch.int32))
        assert torch.equal(s, sc.flatten())
        if key not in seen:
            seen.add(key)
            meta = metadata(dump, "v_cvt_pk_fp8_f32")
            assert not any(
                meta[key]
                for key in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "scratch_ops",
                    "private_segment_fixed_size",
                )
            )
            checks.append(dict(streamed=streamed, width=width, **meta))
            for p in dump.rglob("*final_isa.s"):
                p.unlink()
    print(json.dumps(checks))
