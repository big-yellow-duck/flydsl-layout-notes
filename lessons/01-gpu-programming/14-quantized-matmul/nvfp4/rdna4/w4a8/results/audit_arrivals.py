"""Check exact projections, split-K arrivals, output guards and generated ISA."""

import contextlib
import io
import json
import os
import sys
from pathlib import Path

folder = Path(sys.argv[1]).resolve()
idx, total = map(int, sys.argv[2:4])
dump = folder / f"asm{idx}"
dump.mkdir(parents=True, exist_ok=True)
os.environ.update(
    FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(dump)
)

import torch
from arrival_shapes import dots, splits
from audit import metadata
from vllm.model_executor.kernels.linear.nvfp4.rdna4 import activation, config, wmma


def check(n, k, c, sizes):
    shape = ((n + 63) // 64, k // 64, 64)
    weight = torch.full((*shape, 32), 0x22, dtype=torch.uint8, device="cuda")
    weight[:, :, 1::2, :].fill_(0xAA)
    scale = torch.full((*shape, 4), 0x30, dtype=torch.uint8, device="cuda")
    factor = torch.full((1,), 0.25, device="cuda")
    x = torch.tensor(
        [1, -2, 4, 0, 8, -16, 32, -64] * 6, device="cuda", dtype=torch.bfloat16
    )[:, None].repeat(1, k)
    expected = (x[:, :1].float() * (k / 8)).bfloat16().repeat(1, n)
    expected[:, 1::2].neg_()
    q = x.to(torch.float8_e4m3fn)
    tokens = torch.ones(48, device="cuda")
    for path in dump.rglob("*final_isa.s"):
        path.unlink()
    for m in sizes:
        storage = x.new_full((m + 2, n), -7)
        out = storage[1:-1]
        with contextlib.redirect_stdout(io.StringIO()):
            if c:
                assert config.select_activation(m, n, k) == (16, c)
                assert config.prefetch_dot(m, n, k, c)
                activation.quantize_or_dot(x[:m], weight, scale, factor, out, 16, c)
            else:
                cfg = config.select_schedule(m, n, k)
                assert (
                    cfg.group_tile_m == 48
                    and cfg.split_k in (2, 4)
                    and cfg == config.select_schedule(48, n, k)
                )
                count = cfg.output_groups(m, n) * cfg.group_threads
                counters = torch.zeros(count + 8, device="cuda", dtype=torch.int32)
                counters[:4].fill_(-1)
                counters[-4:].fill_(-1)
                wmma.packed_wmma(
                    q[:m], weight, scale, factor, tokens[:m], out, cfg, counters[4:-4]
                )
                assert (counters[4:-4] == cfg.split_k).all()
                assert (counters[:4] == -1).all() and (counters[-4:] == -1).all()
        assert (storage[0] == -7).all() and (storage[-1] == -7).all()
        torch.testing.assert_close(out, expected[:m], atol=0, rtol=0)
    meta = metadata(dump, "v_dot4_f32_fp8_fp8" if c else "v_wmma_f32_16x16x16_fp8_fp8")
    assert not any(
        meta[key]
        for key in (
            "vgpr_spill_count",
            "sgpr_spill_count",
            "scratch_ops",
            "private_segment_fixed_size",
        )
    )
    (asm,) = dump.rglob("*final_isa.s")
    text = asm.read_text()
    meta["packed_max"] = text.count("v_pk_max_u16")
    meta["atomics"] = text.count("global_atomic_add")
    assert (meta["atomics"] > 0) == (c == 0)
    return dict(n=n, k=k, columns=c, sizes=sizes, **meta)


with torch.inference_mode(), (folder / f"isa{idx}.jsonl").open("w") as file:
    for i, args in enumerate([*splits(), *dots(full=True)]):
        if i % total == idx:
            print(json.dumps(check(*args)), file=file, flush=True)
