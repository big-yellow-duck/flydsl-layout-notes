"""Calibrate the persistent layout from fused forwards on three rotating layers."""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from statistics import median

import flydsl
import torch
from adaptive import matmul_fp8, prepare
from policy import unique_layouts

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "format"))
from standalone import (
    REVISION,
    ROTATION,
    SNAPSHOT,
    activations,
    capture,
    measure,
    projection,
)

# Crop checkpoint tensors at their logical row and K boundaries.
CASES = {
    "edge": ("qkv", 5130, 5100),
    "compact": ("out", 2037, 4059),
    "narrow": ("qkv", 257, 1981),
    "out": ("out", 5120, 6144),
    "qkv": ("qkv", 14336, 5120),
}
SIZES = (1, 8, 32, 64, 256)
SEEDS = (619, 2501, 5393)


def write_profiles():
    profiles = {}
    for key in CASES:
        file = HERE / "results" / f"{key}.json"
        if file.exists():
            record = json.loads(file.read_text())
            n, k = record["shape"]
            arch = record["arch"].split(":")[0]
            profiles[f"{arch}/{n}/{k}"] = {
                "shape": [n, k],
                "arch": arch,
                "cases": {m: {"us": row["us"]} for m, row in record["cases"].items()},
            }
    (HERE / "profiles.json").write_text(json.dumps(profiles, indent=2) + "\n")


def weights_for(name):
    source, n, k = CASES[name]
    bs = []
    for i in range(ROTATION):
        b, s = projection(source, SNAPSHOT, i)
        bs.append((b[:n, :k].contiguous(), s))
    return bs


def calibrate(bs, sizes=SIZES, name="custom", *, layouts=None):
    """Use three (weight, scale) pairs with equal N and K for a custom profile."""
    if len(bs) != ROTATION:
        raise ValueError("expected three rotating projections")
    with torch.cuda.device(bs[0][0].device):
        current = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            return _calibrate(bs, sizes, name, layouts)


def _calibrate(bs, sizes, name, layouts):
    n, k = bs[0][0].shape
    if any(w.shape != (n, k) for w, _ in bs):
        raise ValueError("expected one logical shape")
    source = CASES[name][0] if name in CASES else name
    candidates = unique_layouts(n, k) if layouts is None else layouts
    storage = {v: [prepare(b, v) for b, _ in bs] for v in candidates}
    record = {
        "shape": [n, k],
        "arch": torch.cuda.get_device_properties().gcnArchName,
        "source": source,
        "layouts": {v: list(ws[0].padded) for v, ws in storage.items()},
        "cases": {},
    }
    for m in sizes:
        xs = [activations(m, k, 619 + i) for i in range(ROTATION)]
        guards = [
            torch.full((m * n + 32,), -99, dtype=torch.bfloat16, device="cuda")
            for _ in xs
        ]
        ys = [buf[16:-16].view(m, n) for buf in guards]
        graphs = {}
        for v, ws in storage.items():
            print("compile", name, m, v, ws[0].schedule(m).name, flush=True)
            graphs[v] = capture(
                [
                    partial(matmul_fp8, x, w, s, out=y)
                    for x, w, (_, s), y in zip(xs, ws, bs, ys, strict=True)
                ]
            )
        for seed in SEEDS:
            for j, x in enumerate(xs):
                x.copy_(activations(m, k, seed + j))
            refs = [
                (x.float() @ b.view(torch.float8_e4m3fn).float().T) * s.view(-1)
                for x, (b, s) in zip(xs, bs, strict=True)
            ]
            for v, graph in graphs.items():
                for y in ys:
                    y.fill_(float("nan"))
                graph.replay()
                for y, r, buf in zip(ys, refs, guards, strict=True):
                    torch.testing.assert_close(
                        y.float(),
                        r,
                        rtol=0.004,
                        atol=0.0001,
                        msg=lambda desc, v=v: f"{v} {desc}",
                    )
                    assert (buf[:16] == -99).all().item() and (
                        buf[-16:] == -99
                    ).all().item()
        samples = measure(graphs, replays=2, seeds=SEEDS)
        us = {v: median(t for seed in samples for t in seed[v]) for v in graphs}
        record["cases"][m] = {
            "us": us,
            "schedules": {v: ws[0].schedule(m).name for v, ws in storage.items()},
            "samples_us": samples,
        }
        print("timing", name, m, {v: round(x, 2) for v, x in us.items()}, flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    for key in args.cases:
        result = calibrate(weights_for(key), name=key)
        result.update(
            arch=torch.cuda.get_device_properties().gcnArchName,
            device=torch.cuda.get_device_name(),
            torch=torch.__version__,
            hip=torch.version.hip,
            flydsl=flydsl.__version__,
            revision=REVISION,
            seeds=SEEDS,
            replays=2,
            rotation=ROTATION,
        )
        directory = HERE / "results"
        directory.mkdir(exist_ok=True)
        (directory / f"{key}.json").write_text(json.dumps(result, indent=2) + "\n")
    write_profiles()
