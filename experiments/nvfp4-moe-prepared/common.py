"""Shared layout transformations and interleaved HIP graph timings."""

import hashlib
import json
import runpy
import statistics
from pathlib import Path

import flydsl
import torch

HERE = Path(__file__).resolve().parent
RDNA = HERE.parents[1] / "lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3"
FORMAT = RDNA / "format/06-route-palettes/solution.py"
MOE = RDNA / "w4a16/11-integrated-dispatch/solution.py"
SHAPES = runpy.run_path(str(HERE.parent / "nvfp4-moe-format/report.py"))["SHAPES"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata():
    gpu = torch.cuda.get_device_properties(0)
    return {
        "gpu": gpu.name,
        "arch": gpu.gcnArchName,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
    }


def write(path, report):
    path.write_text(json.dumps(report, indent=1) + "\n")


def module(path, code):
    # Real files keep source inspection available during FlyDSL tracing.
    path.write_text(code)
    return runpy.run_path(str(path))


def panel(tensor, tn, width):
    """Return storage, replayable converter and extra bytes vs the checkpoint."""
    e, n, size = tensor.shape
    assert n % tn == 0
    panels, tail = divmod(size, width)
    cols = panels + bool(tail)
    dest = tensor.new_empty(e, n // tn, cols, tn, width)
    src = tensor.view(e, n // tn, tn, size)
    full = src[..., : panels * width].unflatten(-1, (panels, width)).transpose(2, 3)

    def convert():
        dest[:, :, :panels].copy_(full)
        if tail:
            dest[:, :, -1, :, :tail].copy_(src[..., panels * width :])
            dest[:, :, -1, :, tail:].zero_()

    return dest.view(e, -1, width), convert, dest.nbytes - tensor.nbytes


def interleave(tensor):
    """Store the gate and up rows of each channel consecutively."""
    e, n, size = tensor.shape
    dest = torch.empty_like(tensor)
    src = tensor.view(e, 2, n // 2, size).transpose(1, 2)
    return dest, lambda: dest.view_as(src).copy_(src), 0


def capture(fn):
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def order(count):
    seq = [0] + [
        i // 2 + 1 if i % 2 == 0 else count - 1 - i // 2 for i in range(count - 1)
    ]
    for phase in range(count):
        yield [(i + phase) % count for i in seq]


def measure(variants, rounds, repeats=1, warm=False):
    """Each variant is an ordered tuple of graphs. Include every launch."""
    names = list(variants)
    times = {name: [] for name in names}
    for _ in range(3):
        for chain in variants.values():
            for g in chain:
                g.replay()
    torch.cuda.synchronize()
    orders = list(order(len(names)))
    for j in range(rounds):
        seq = orders[j % len(names)]
        if len(names) % 2 and j // len(names) % 2:
            seq = seq[::-1]
        for i in seq:
            name = names[i]
            chain = variants[name]
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            if warm:
                for g in chain:
                    g.replay()
            a.record()
            for _ in range(repeats):
                for g in chain:
                    g.replay()
            b.record()
            b.synchronize()
            times[name].append(a.elapsed_time(b) * 1000 / repeats)
    return times


def show(samples):
    return {name: round(statistics.median(ts), 2) for name, ts in samples.items()}
