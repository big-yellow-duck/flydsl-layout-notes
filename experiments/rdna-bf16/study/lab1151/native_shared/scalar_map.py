"""Profile native BF16 scalar-gate scheduling and test all rows against GSU4."""

import argparse
import ctypes
import json
from pathlib import Path

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as native

import wmma_order

from . import gate_partials


def compare(m, w, x, target, count):
    import flydsl.expr as fx

    stream = torch.cuda.current_stream()
    ctx = fx.Stream(stream)
    # Read a separate 16-column tile per row group. Masked rows from a
    # partial tile cannot enter the final reference comparison.
    parts = [w.new_empty((64, 16), dtype=torch.float32) for _ in x.split(16)]
    jobs = [
        (gate_partials.build(left, w, t, 2, ctx), left, t)
        for left, t in zip(x.split(16), parts, strict=True)
    ]

    def run():
        y = native(x, w, None)
        for fn, left, t in jobs:
            fn(left, w, t, 2, ctx)
        return y

    x.fill_(1)
    w.fill_(1)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        answer = run()
    graph.replay()
    assert torch.equal(target, answer)
    buckets = []
    for i in range(2 * count):
        if i < count:
            x.normal_(std=(0.25, 1, 5)[i % 3])
            w.normal_(std=2048**-0.5)
        else:
            w.fill_(1)
            x.zero_()
            step = 16 * 2 ** (i % 6)
            vals = (2 ** torch.randint(1, 24, (m, 4), device="cuda")).bfloat16()
            a, b = (i // 6) % 4, (i // 24) % 4
            if a == b:
                b = (a + 1) % 4
            vals[:, a] = 2 ** (25 + i % 6)
            vals[:, b] = -(2 ** (25 + i % 6))
            x[:, : 4 * step : step] = vals
        graph.replay()
        deltas = []
        for y, z in zip(answer.split(16), parts, strict=True):
            p = z.view(4, 16, 16)[:, : len(y), 0]
            ref = (p[0] + p[1] + p[2] + p[3]).bfloat16()
            deltas.append((ref.view(torch.int16) != y[:, 0].view(torch.int16)).sum())
        buckets.append(torch.stack(deltas))
    data = torch.stack(buckets).cpu()
    return {
        "values": 2 * m * count,
        "ordinary": data[:count].sum(0).tolist(),
        "cancellation": data[count:].sum(0).tolist(),
    }


def examine(m, prof, samples):
    x = torch.ones((m, 2048), device="cuda", dtype=torch.bfloat16)
    w = x.new_full((1, 2112), float("nan"))[:, :2048]
    w.fill_(1)
    stream = torch.cuda.current_stream()
    native(x, w, None)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        y = native(x, w, None)
    g.replay()
    assert (y == 2048).all()
    if prof:
        torch.cuda.synchronize()
        prof.roctxProfilerResume(0)
        for i in range(3):
            prof.roctxRangePushA(f"gate_{m}_{i}".encode())
            g.replay()
            torch.cuda.synchronize()
            prof.roctxRangePop()
        prof.roctxProfilerPause(0)
    row = {"m": m}
    if m <= 64:
        row.update(compare(m, w, x, y, samples))
    raw = wmma_order.probe(x, w, g, y)
    signature, anchor = wmma_order.calibrate(2048, x.device)
    starts, _, bad = wmma_order.rotations(raw, signature, anchor)
    row.update(
        {
            "cyclic_bad": bad,
            "starts": starts[::16, 0].tolist(),
            "signature": raw[:, ::16, 0].T.tolist(),
        }
    )
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--profile", action="store_true")
    p.add_argument(
        "--ms",
        nargs="+",
        type=int,
        default=[
            8,
            16,
            24,
            32,
            40,
            48,
            56,
            64,
            128,
            256,
            512,
            768,
            960,
            1024,
            1088,
            1856,
            2048,
        ],
    )
    p.add_argument("--samples", type=int, default=192)
    a = p.parse_args()
    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    torch.manual_seed(780793)
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1") if a.profile else None
    with (
        torch.inference_mode(),
        set_current_vllm_config(VllmConfig()),
        torch.cuda.stream(torch.cuda.Stream()),
        a.out.open("x") as f,
    ):
        for size in a.ms:
            r = examine(size, lib, a.samples)
            print(json.dumps(r), file=f, flush=True)
            print(
                size,
                r.get("ordinary"),
                r.get("cancellation"),
                r["starts"][:8],
                flush=True,
            )
