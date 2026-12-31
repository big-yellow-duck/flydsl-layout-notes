"""Per-replay HIP event calibration for the AMD Radeon 8060S.

Graph timings have two independent seeds. The first pass nominates one read
configuration and one square size, the second rechecks both on fresh inputs.
Every unroll, wave count, right-cache modifier and square size from the
original APU roofline.py is retained. Read and copy use 1 GiB BF16 operands.
"""

import argparse
import hashlib
import itertools
import json
import random
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch

import graph_events
from probe import capture
from roofline import build

LAB = Path(__file__).resolve().parents[1]
READ = tuple(itertools.product((4, 8, 16), (1, 4, 8), (0, 3, 6)))
SQUARE = (2048, 3072, 4096, 6144, 8192)
SEEDS = (99711, 715331)
SHUFFLE = (12017, 304493)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata():
    props = torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(":")[0] == "gfx1151"
    return {
        "device": str(props),
        "clock": graph_events.CLOCK,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": version("flydsl"),
        "source_sha256": {
            name: digest(LAB / name)
            for name in (
                "graph_events.py",
                "probe.py",
                "roofline.py",
                "paired_study/calibrate.py",
            )
        },
    }


def square(n):
    x = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
    w = torch.randn_like(x)
    graph, y = capture(lambda: x @ w.T)
    indices = torch.linspace(0, n - 1, 96, device=x.device).long()
    exact = x.index_select(0, indices).float() @ w.index_select(0, indices).float().T
    y.fill_(float("nan"))
    graph.replay()
    assert torch.isfinite(y).all()
    sampled = y.index_select(0, indices).index_select(1, indices).float()
    gap = float((sampled - exact).norm() / exact.norm())
    assert gap < 0.003
    # Keep all operands alive for every replay.
    return graph, (x, w, y), gap


def streams(keys):
    x = torch.randn(2**26, 8, device="cuda", dtype=torch.bfloat16)
    assert x.nbytes == 2**30
    jobs = {key: build(x, *key) for key in keys}
    copy, y = capture(lambda: x.clone())
    y.fill_(float("nan"))
    copy.replay()
    assert torch.equal(y, x)
    jobs["copy"] = (copy, y)
    return x, jobs


def record(out, meta, run, job, kind, amount, reps, times, **verification):
    assert len(times) == 25
    bw = amount / median(times) / 1000 if kind != "square" else None
    tf = amount / median(times) / 1e6 if kind == "square" else None
    r = {
        **meta,
        "run": run,
        "seed": SEEDS[run],
        "shuffle": SHUFFLE[run],
        "key": job,
        "kind": kind,
        "bytes": amount if bw else None,
        "flops": amount if tf else None,
        "reps": reps,
        "times": times,
        "gbs": bw,
        "tflops": tf,
        **verification,
    }
    print(json.dumps(r, allow_nan=False), file=out, flush=True)
    print(run, job, round(median(times), 3), round(bw or tf, 3), flush=True)


@torch.inference_mode()
def run(path):
    meta = metadata()
    with path.open("x") as out:
        for i, seed in enumerate(SEEDS):
            torch.manual_seed(seed)
            rng = random.Random(SHUFFLE[i])
            order = list(reversed(READ)) if i else list(READ)
            x, jobs = streams(order)
            order.append("copy")
            samples = {k: [] for k in order}
            schedule = {k: [] for k in order}
            for step in range(-4, 25):
                rng.shuffle(order)
                for slot, job in enumerate(order):
                    us = graph_events.sample(jobs[job][0], 3)
                    if step >= 0:
                        samples[job].append(us)
                        schedule[job].append(slot)
            for job in (*READ, "copy"):
                copy = job == "copy"
                record(
                    out,
                    meta,
                    i,
                    job,
                    "copy" if copy else "read",
                    x.nbytes * (1 + int(copy)),
                    3,
                    samples[job],
                    order=schedule[job],
                    warmup=4,
                )
            del jobs, x
            for n in reversed(SQUARE) if i else SQUARE:
                graph, operands, gap = square(n)
                values = [graph_events.sample(graph, 2) for _ in range(28)][3:]
                record(
                    out,
                    meta,
                    i,
                    f"square{n}",
                    "square",
                    2 * n**3,
                    2,
                    values,
                    sampled_fp32_error=gap,
                    warmup=3,
                )
                del graph, operands


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--upper",
        type=Path,
        help="After the calibration, check WMMA K offsets at larger capture widths",
    )
    a = p.parse_args()
    run(a.out)
    if a.upper:
        from lab1151.paired_study.stock_tree import trial
        from vllm.config import VllmConfig, set_current_vllm_config

        from common import layer

        torch.manual_seed(918991)
        with (
            torch.inference_mode(),
            set_current_vllm_config(VllmConfig()),
            torch.cuda.stream(torch.cuda.Stream()),
            a.upper.open("x") as out,
        ):
            for sid in (109, 110, 119, 118, 115, 116, 114):
                w = layer(sid)
                for m in (24, 32, 40, 48, 56, 64, 128, 256, 512):
                    rec = trial(sid, m, w)
                    print(json.dumps(rec), file=out, flush=True)
                    print(sid, m, rec["starts"][:8], rec["rotated"], flush=True)
