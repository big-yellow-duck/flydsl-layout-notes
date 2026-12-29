"""Shared inputs and interleaved full-graph measurements for gfx1201."""

import hashlib
import json
import math
import os
import statistics
from pathlib import Path

import flydsl
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LESSONS = ROOT / "lessons/01-gpu-programming"
MOE = LESSONS / "17-quantized-moe/nvfp4/rdna4/w8a8"
RESULTS = HERE / "results"
SHAPES = {
    "Qwen4": (2048, 512, 256, 8),
    "Qwen3": (2048, 768, 128, 8),
    "Qwen3.8": (2560, 640, 512, 10),
    "Inkling": (2304, 1152, 128, 8),
    "Gemma4": (2816, 704, 128, 8),
}
ACT = {"Inkling": ("situ", 7.0, 7.0), "Gemma4": "gelu_tanh"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def device():
    gpu = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or not gpu.gcnArchName.startswith("gfx1201"):
        raise RuntimeError("Expose exactly one gfx1201 via ROCR_VISIBLE_DEVICES")
    return {
        "gpu": gpu.name,
        "arch": gpu.gcnArchName,
        "pci_bus": gpu.pci_bus_id,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
        "rocr": os.environ.get("ROCR_VISIBLE_DEVICES"),
    }


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        fn()
    g.replay()
    torch.cuda.synchronize()
    return g


def measure(graphs, rounds, *, target_us=3000, copies=1, warmup_us=20000):
    """Replay in balanced rotating order. Return positive per-layer µs."""
    names = list(graphs)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def sample(graph, n):
        start.record()
        for _ in range(n):
            graph.replay()
        end.record()
        end.synchronize()
        us = start.elapsed_time(end) * 1000
        if not us > 0:
            raise RuntimeError(f"Invalid HIP events: {us}")
        return us / n

    repeat = {}
    us = {name: [] for name in names}
    for name, graph in graphs.items():
        graph.replay()
        single = statistics.median(sample(graph, 2) for _ in range(3))
        repeat[name] = min(1024, max(1, round(target_us / single)))
        sample(graph, max(1, int(warmup_us / single)))
    # Rotate the first position and reverse every full rotation.
    n = len(names)
    for j in range(rounds):
        order = names[j % n :] + names[: j % n]
        if n > 2 and (j // n) % 2:
            order.reverse()
        for name in order:
            us[name].append(sample(graphs[name], repeat[name]) / copies)
    return us


def append(path, record):
    with Path(path).open("a") as f:
        print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=f)


def inputs(model, m, *, offset=0, routing=None, mib=64):
    """Match the RDNA 3 selector seed, draw order and weight-bank rotation."""
    h, i, e, k = SHAPES[model]
    seed = 3682 + list(SHAPES).index(model) * 10000 + m + offset
    kw = {
        "generator": torch.Generator(device="cuda").manual_seed(seed),
        "device": "cuda",
    }

    def projection(n, width):
        return (
            torch.randint(256, (e, n, width // 2), dtype=torch.uint8, **kw),
            torch.randint(32, 57, (e, n, width // 16), dtype=torch.uint8, **kw),
            (0.27 + 0.17 * torch.rand(e, **kw)) / width**0.5,
        )

    w1, s1, g1 = projection(2 * i, h)
    w2, s2, g2 = projection(h, i)
    x = torch.randn(m, h, dtype=torch.bfloat16, **kw)
    scores = torch.rand(m, e, **kw)
    ids = scores.argsort(dim=1, descending=True, stable=True)[:, :k].contiguous()
    wt, ids = scores.gather(1, ids).softmax(1), ids.int()
    if routing is not None:
        wt, ids = routing
        assert wt.shape == ids.shape == (m, k)
    counts = torch.bincount(ids.cpu().flatten(), minlength=e).tolist()
    active = sum(bool(n) for n in counts)
    copies = max(1, math.ceil((mib * 2**20) / (active * 3 * h * i * 9 // 16)))
    weights = (w1, w2, s1, s2, g1, g2)
    banks = [weights] + [tuple(w.clone() for w in weights) for _ in range(copies - 1)]
    return x, banks, wt, ids, ACT.get(model, "silu"), counts, seed


def load(path):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("m" + digest(path)[:12], path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def lesson(root, index):
    (path,) = root.glob(f"{index:02d}-*/solution.py")
    return load(path)


def error(actual, expected):
    """Check finite values and per-element and overall agreement."""
    diff = actual.float() - expected.float()
    l2 = (diff.norm() / expected.float().norm().clamp_min(1e-12)).item()
    maximum = diff.abs().max().item()
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.008, rtol=0.018)
    if not l2 < 0.002:
        raise AssertionError(f"relative L2 = {l2}")
    return {"relative_l2": l2, "max_abs": maximum}


def paired(before, after):
    gain = [100 * (1 - b / a) for a, b in zip(before, after, strict=True)]
    wins = sum(value > 0 for value in gain)
    old = statistics.median(before)
    new = statistics.median(after)
    saved = statistics.median(gain)
    return {
        "old_us": old,
        "new_us": new,
        "wins": wins,
        "rounds": len(gain),
        "saved_pct": saved,
        "pass": new < old and saved > 0 and wins * 2 > len(gain),
    }


def rdna3_draw(fn, size, generator):
    """Reproduce the 40,960-thread distribution grid used on the 8060S.

    PyTorch's DistributionTemplates.h assigns four consecutive generator
    results to each thread, then lays them out with a grid-sized stride.
    The R9700 has 65,536 threads in the corresponding saturated grid.
    Use bounded four-column chunks to avoid a second full expert bank.
    """
    small, large = 40960, 65536
    if size <= small:
        return fn(size, generator)
    result = None
    for first in range(0, size, 256 * small):
        count = min(size - first, 256 * small)
        groups = math.ceil(count / (small * 4))
        raw = fn(groups * 4 * large, generator)
        if result is None:
            result = raw.new_empty(size)
        result[first : first + count].copy_(
            raw.view(-1, large)[:, :small].reshape(-1)[:count]
        )
    return result


def matched_inputs(model, m, *, offset=0, routing=None, mib=64):
    """Use the recorded selector's RNG thread layout for the primary grid."""
    h, i, e, k = SHAPES[model]
    seed = 3682 + list(SHAPES).index(model) * 10000 + m + offset
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def uniform(n, generator):
        return torch.rand(n, device="cuda", generator=generator)

    def normal(n, generator):
        return torch.randn(n, device="cuda", dtype=torch.bfloat16, generator=generator)

    def projection(n, width):
        def draw(limit_low, limit_high, cols):
            def integer(count, generator):
                return torch.randint(
                    limit_low,
                    limit_high,
                    (count,),
                    device="cuda",
                    dtype=torch.uint8,
                    generator=generator,
                )

            return rdna3_draw(integer, e * n * cols, rng).view(e, n, cols)

        return (
            draw(0, 256, width // 2),
            draw(32, 57, width // 16),
            (0.27 + 0.17 * uniform(e, rng)) / width**0.5,
        )

    w1, s1, g1 = projection(2 * i, h)
    w2, s2, g2 = projection(h, i)
    x = rdna3_draw(normal, m * h, rng).view(m, h)
    scores = rdna3_draw(uniform, m * e, rng).view(m, e)
    ids = scores.argsort(dim=1, descending=True, stable=True)[:, :k].contiguous()
    wt, ids = scores.gather(1, ids).softmax(1), ids.int()
    if routing is not None:
        wt, ids = routing
        assert wt.shape == ids.shape == (m, k)
    counts = torch.bincount(ids.cpu().flatten(), minlength=e).tolist()
    active = sum(bool(n) for n in counts)
    copies = max(1, math.ceil((mib * 2**20) / (active * 3 * h * i * 9 // 16)))
    weights = (w1, w2, s1, s2, g1, g2)
    banks = [weights] + [tuple(w.clone() for w in weights) for _ in range(copies - 1)]
    return x, banks, wt, ids, ACT.get(model, "silu"), counts, seed
