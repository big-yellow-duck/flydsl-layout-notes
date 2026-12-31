"""Validate layout, tail masking, different storage offsets, graph reuse and streams."""

from dataclasses import replace
import argparse, json
from pathlib import Path
import torch
from .wmma import WmmaConfig, matmul


def error(actual, expected):
    err = (
        actual.float() - expected.float()
    ).norm() / expected.float().norm().clamp_min(1e-30)
    return float(err)


def reference(a, b, x):
    z = a.float() * 0.25
    act = (z * torch.sigmoid(z)).bfloat16()
    gate = (act.float() @ b.float().T).bfloat16()
    mix = gate.view(-1, 4, 2048).float().sigmoid() * x.view(-1, 4, 2048).float()
    return act, (mix.mean(dim=1)).bfloat16()


def inputs(m, pitch=272):
    raw = torch.empty((m + 2, pitch), device="cuda", dtype=torch.bfloat16).fill_(
        float("nan")
    )
    a = raw[1:-1, :256].normal_(std=4.0)
    b = torch.empty((8194, 256), device="cuda", dtype=torch.bfloat16)[1:-1].normal_(
        std=0.125
    )
    x = torch.empty((m + 2, 8192), device="cuda", dtype=torch.bfloat16)[1:-1].normal_()
    return a, b, x, raw


def presets():
    for m, b, n, k, r, h in [
        (8, 16, 32, 32, 1, 2),
        (16, 16, 32, 64, 1, 2),
        (24, 32, 32, 32, 2, 2),
        (40, 64, 16, 32, 4, 1),
        (64, 32, 32, 64, 2, 2),
        (128, 64, 32, 32, 2, 2),
        (512, 64, 16, 32, 2, 1),
        (2048, 128, 32, 64, 4, 2),
    ]:
        for act in (True, False):
            yield (
                m,
                WmmaConfig(
                    b, n, k, r, h, 2 if m >= 128 else 1, 0, int(act), act, not act
                ),
            )


def test(m, cfg, pitch, streams, fn=matmul):
    worst = 0.0
    for i, stream in enumerate(streams):
        with torch.cuda.stream(stream):
            a, b, x, raw = inputs(m, pitch)
            z, expect = reference(a, b, x)
            low = a if cfg.silu else z
            # Use two independent streams with different allocations and the same launch plan.
            actual = fn(low, b, x, cfg)
            assert (
                actual.is_contiguous()
                and actual.shape == expect.shape
                and actual.dtype == expect.dtype
            )
            v = error(actual, expect)
            assert v < 0.004, (m, cfg, pitch, v, actual[0, :8], expect[0, :8])
            worst = max(worst, v)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = fn(low, b, x, cfg)
            for scale in (0.0, 1.0, 10.0):
                a.normal_(std=4 * scale)
                b.normal_(std=0.125)
                x.normal_()
                z, expect = reference(a, b, x)
                if not cfg.silu:
                    low.copy_(z)
                y.fill_(float("nan"))
                graph.replay()
                v = error(y, expect)
                assert v < 0.004, (m, cfg, pitch, v)
                worst = max(worst, v)
            assert bool(raw[[0, -1]].isnan().all()) and bool(raw[:, 256:].isnan().all())
    return worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path)
    args = ap.parse_args()
    with torch.inference_mode():
        torch.manual_seed(32754)
        streams = [torch.cuda.Stream(), torch.cuda.Stream()]
        cases = list(presets())
        if args.plan:
            from .plans import resolve

            jobs = json.loads(args.plan.read_text())
            entries = [(int(k.split("/")[1]), *resolve(v)) for k, v in jobs.items()]
        else:
            entries = [(m, matmul, c) for m, c in cases]
        for i, (m, fn, c) in enumerate(entries):
            pitches = (272, 256) if c.silu else (272,)
            for p in pitches:
                err = test(m, c, p, streams, fn)
                print(i, m, c, p, err)
        print("checked", len(entries))
