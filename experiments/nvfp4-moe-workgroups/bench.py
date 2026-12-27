"""Fixtures and HIP graph timing shared by the workgroup checks and trials."""

import runpy

import flydsl
import numpy as np
import torch
from grid import HERE, TRACES
from variants import sha

# Match the earlier NVFP4 roofline study, including the model ordering in the seed.
SHAPES = runpy.run_path(str(HERE.parent / "nvfp4-moe-format/report.py"))["SHAPES"]


ACT = {"Inkling": ("situ", 7.0, 7.0), "Gemma4": "gelu_tanh"}


def data_for(label, model, t):
    h, i, e, top = SHAPES[model]
    seed = 3682 + list(SHAPES).index(model) * 10000 + t
    rng = torch.Generator(device="cuda").manual_seed(seed)
    kw = {"generator": rng, "device": "cuda"}

    def bank(n, k):
        return (
            torch.randint(256, (e, n, k // 2), dtype=torch.uint8, **kw),
            torch.randint(32, 57, (e, n, k // 16), dtype=torch.uint8, **kw),
            (0.27 + 0.17 * torch.rand(e, **kw)) / k**0.5,
        )

    w1, s1, g1 = bank(2 * i, h)
    w2, s2, g2 = bank(h, i)
    x = torch.randn(t, h, dtype=torch.bfloat16, **kw)
    trace = None
    if model == "Qwen4":
        path = TRACES / (label + ".npz")
        trace = sha(path.read_bytes())
        with np.load(path) as f:
            ids = torch.from_numpy(f["topk_ids"]).cuda().contiguous()
            wt = torch.from_numpy(f["topk_weights"]).cuda().contiguous()
    else:
        wt, ids = torch.rand(t, e, **kw).topk(top)
        wt, ids = wt.softmax(1), ids.int()
    assert ids.shape == (t, top)
    return (x, w1, w2, s1, s2, g1, g2, wt, ids), seed, trace


def metadata():
    gpu = torch.cuda.get_device_properties(0)
    return {
        "gpu": gpu.name,
        "arch": gpu.gcnArchName,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
    }


def module(path, code):
    # Real files keep source inspection available during FlyDSL tracing.
    path.write_text(code)
    return runpy.run_path(str(path))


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


def measure(variants, rounds):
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
            for g in chain:
                g.replay()
            a.record()
            for g in chain:
                g.replay()
            b.record()
            b.synchronize()
            times[name].append(a.elapsed_time(b) * 1000)
    return times
