"""Compare the final WMMA barrier counts and check exact output for row tails."""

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
from audit import metadata
from previous import wmma as previous
from vllm.model_executor.kernels.linear.nvfp4.rdna4 import config, wmma
from wave_shapes import cases, skip_barrier, tile


def check(module, cfg, n, k, sizes):
    shape = (n // 64, k // 64, 64)
    weights = torch.full((*shape, 32), 0x22, dtype=torch.uint8, device="cuda")
    weights[:, :, 1::2, :].fill_(0xAA)
    scales = torch.full((*shape, 4), 0x30, dtype=torch.uint8, device="cuda")
    factor = torch.full((1,), 0.25, device="cuda")
    x = torch.tensor([1, 2, 0, -1] * 32, dtype=torch.float32, device="cuda")[
        :, None
    ].repeat(1, k)
    token = torch.tensor(
        [2, 0.5, 1, 4, 1, 1, 0.25, 2] * 16, dtype=torch.float32, device="cuda"
    )
    expected = (x[:, :1] * token[:, None] * (k / 8)).bfloat16().repeat(1, n)
    expected[:, 1::2].neg_()
    x = x.to(torch.float8_e4m3fn)
    for file in dump.rglob("*final_isa.s"):
        file.unlink()
    for m in sizes:
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
        with contextlib.redirect_stdout(io.StringIO()):
            module.packed_wmma(x[:m], weights, scales, factor, token[:m], out, cfg)
        torch.testing.assert_close(out, expected[:m], atol=0, rtol=0)
    meta = metadata(dump, "v_wmma_f32_16x16x16_fp8_fp8")
    assert not any(
        meta[key]
        for key in (
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "scratch_ops",
        )
    )
    (asm,) = dump.rglob("*final_isa.s")
    text = asm.read_text()
    meta["barriers"] = text.count("s_barrier_wait")
    assert meta["barriers"] == text.count("s_barrier_signal")
    return meta


with torch.inference_mode(), (folder / f"isa{idx}.jsonl").open("w") as file:
    grid = {}
    for m, n, k in cases():
        cfg = config.select_schedule(m, n, k)
        assert tile(cfg, n, k)
        grid.setdefault((n, k, cfg), []).append(m)
    for i, ((n, k, cfg), sizes) in enumerate(grid.items()):
        if i % total != idx:
            continue
        before = check(previous, cfg, n, k, sizes)
        after = check(wmma, cfg, n, k, sizes)
        assert before["barriers"] == after["barriers"] + skip_barrier(n, k), (
            n,
            k,
            before,
            after,
        )
        print(
            json.dumps(
                {"n": n, "k": k, "sizes": sizes, "before": before, "after": after}
            ),
            file=file,
            flush=True,
        )
