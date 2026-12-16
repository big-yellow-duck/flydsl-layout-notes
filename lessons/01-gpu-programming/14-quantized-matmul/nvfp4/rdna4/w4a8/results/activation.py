"""Measure the vLLM BF16 to FP8 conversion alone for the narrow cases."""

import json
import statistics
from pathlib import Path

import torch
from vllm import _custom_ops as ops


@torch.inference_mode()
def bench(m, n, k):
    torch.manual_seed(494683 + m)
    x = [torch.randn((m, k), dtype=torch.bfloat16, device="cuda") for _ in range(2)]

    def quant(i):
        return ops.scaled_fp8_quant(x[i % 2], use_per_token_if_dynamic=True)

    for i in range(10):
        quant(i)
    g = torch.cuda.CUDAGraph()
    r = 128
    g.capture_begin()
    for i in range(r):
        _y, _s = quant(i)
    g.capture_end()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    warm = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    for i in range(20):
        torch.mm(warm, warm)
        start.record()
        g.replay()
        end.record()
        end.synchronize()
        if i >= 7:
            times.append(start.elapsed_time(end) * 1000 / r)
    ideal = max((9 * n * k / 16 + 4 + 2 * m * (n + k)) / 640000, 2 * m * n * k / 383e6)
    print(
        n,
        k,
        m,
        round(ideal, 3),
        round(ideal / 0.85, 3),
        round(statistics.median(times), 3),
        flush=True,
    )
    return {"m": m, "n": n, "k": k, "us": times, "ideal_us": ideal}


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = [
            bench(m, n, k)
            for n, k in [(96, 5120), (576, 7168), (2048, 8192)]
            for m in [1, 4, 16, 32, 64, 128, 512]
        ]
    Path(__file__).with_suffix(".json").write_text(json.dumps(rows))
