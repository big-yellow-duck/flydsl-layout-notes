"""Replay one real step's 40 routed expert calls in a single graph.

Each layer has its own recorded choices and coefficients, input, scratch and
output. Use one shared pair of seeded BF16 matrices to fit on a single APU.
"""

import argparse
import csv
import gzip
import importlib.metadata
import io
import json
import zipfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
from compare import ROUTES, E, H, I, K, bench, digest, implementations, tensors
from sample import ROUTING, TAG

STEPS = Path(__file__).with_name("steps.npz")
LAYERS = 40


def extract(source, target):
    """Keep actual complete steps disjoint from the individual replay fixtures."""
    root = source / "results/queue1"
    with gzip.open(root / "steps.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    with zipfile.ZipFile(ROUTES) as z:
        used = {
            int(r["step"])
            for n in z.namelist()
            if n.endswith("/manifest.csv")
            if not n.startswith(("confirmation/", "audit/"))  # Selected later.
            for r in csv.DictReader(io.StringIO(z.read(n).decode()))
            if r["tag"] == TAG
        }
    with (source / "replays/queue1/manifest.csv").open() as f:
        used.update(int(r["step"]) for r in csv.DictReader(f))
    used.update([100, 614])
    with np.load(root / "counts.npz") as z:
        counts = z[TAG]
    with np.load(source / "runs/full" / (TAG + ".npz")) as z:
        offsets, ids, weights = (z[k] for k in ("offsets", "ids", "weights"))
    assert len(rows) == len(offsets) - 1 == len(counts)
    selected = {}

    def pick(label, candidates, q):
        # Rank eligible steps by total live batches across the 40 layers.
        def key(j):
            m = int(rows[j]["m"])
            block = 1 if m == 1 else 8 if m <= 16 else 16
            return int(((counts[j].astype(np.int64) + block - 1) // block).sum())

        order = sorted(candidates, key=key)
        step = order[round((len(order) - 1) * q)]
        assert step not in used
        assert step == int(rows[step]["step"])
        start, end = offsets[step : step + 2]
        route = ids[start:end].transpose(1, 0, 2).astype(np.int32)
        coeff = weights[start:end].transpose(1, 0, 2).astype(np.float32)
        assert route.shape == coeff.shape == (LAYERS, int(rows[step]["m"]), K)
        for layer, indices in enumerate(route):
            c = np.bincount(indices.ravel(), minlength=E)
            assert np.array_equal(c, counts[step, layer])
        selected[label + "_ids"] = route.copy()
        selected[label + "_weights"] = coeff.copy()
        selected[label + "_step"] = np.array(step, dtype=np.int32)
        print(label, step, end - start, key(step), "batches")

    def eligible(phase, m=None, stage=None):
        return [
            j
            for j, r in enumerate(rows)
            if j not in used
            and r["phase"] == phase
            and int(r["m"]) <= 128
            and (m is None or int(r["m"]) == m)
            and (stage is None or r["queue_stage"] == stage)
        ]

    for m in (1, 8, 16, 32):
        pick(f"m{m}", eligible("decode", m), 0.5)
    pick("initial", eligible("decode", 64, "initial"), 0)
    for p in (5, 50, 95):
        pick(f"rolling{p}", eligible("decode", 64, "rolling"), p / 100)
    pick("mixed", eligible("mixed"), 0.5)
    np.savez_compressed(target, **selected)


def make_call(name, module, settings, gpu, shape):
    if name == "triton":
        return bench.triton_experts_call(shape, gpu)
    workspace = {
        k: torch.empty(dims, device="cuda", dtype=dtype)
        for k, dims, dtype in module["_workspace_spec"](shape)
    }
    return partial(
        module["moe_bf16"],
        *gpu,
        out=torch.empty_like(gpu[0]),
        workspace=workspace,
        **settings,
    )


def replay(data, key, kernels, matrices, gen, stream, rounds, seed):
    ids = torch.from_numpy(data[key + "_ids"]).cuda()
    coeff = torch.from_numpy(data[key + "_weights"]).cuda()
    step = int(data[key + "_step"])
    assert ids.dtype == torch.int32 and coeff.dtype == torch.float32
    assert torch.allclose(coeff.sum(-1), torch.ones_like(coeff[:, :, 0]))
    assert ids.min() >= 0 and ids.max() < E and (ids.sort().values.diff() > 0).all()
    m = ids.size(1)
    assert ids.shape == coeff.shape == (LAYERS, m, K)
    x = torch.randn(LAYERS, m, H, generator=gen, device="cuda").bfloat16()
    layers = [(x[j], *matrices, coeff[j], ids[j]) for j in range(LAYERS)]
    shape = (m, H, E, I, K)
    expected = [bench.BENCH["fixed_route_reference"](*gpu) for gpu in layers]
    calls, outputs, graphs = {}, {}, {}
    for name, (module, settings) in kernels.items():
        calls[name] = [make_call(name, module, settings, gpu, shape) for gpu in layers]
        for launch, ref in zip(calls[name], expected, strict=True):
            bench.check(launch(), ref)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs[name] = [launch() for launch in calls[name]]
        for out in outputs[name]:
            out.fill_(float("nan"))
        graph.replay()
        for out, ref in zip(outputs[name], expected, strict=True):
            bench.check(out, ref)
        graphs[name] = graph
    for _ in range(2):
        for g in graphs.values():
            g.replay()
    stream.synchronize()
    timing = bench.measure(
        {n: g.replay for n, g in graphs.items()}, stream, rounds, 1, seed + step
    )
    errors, equal = {}, {}
    for name, results in outputs.items():
        errors[name] = max(
            bench.check(y, ref) for y, ref in zip(results, expected, strict=True)
        )
        equal[name] = sum(
            torch.equal(y, base) for y, base in zip(results, outputs["07"], strict=True)
        )
    assert equal["solution"] == LAYERS
    return dict(
        m=m,
        step=step,
        layers=LAYERS,
        max_abs_error=errors,
        exact_layers=equal,
        comparisons=[
            bench.compare(timing, n, "solution") for n in kernels if n != "solution"
        ],
        **timing,
    )


@torch.inference_mode()
def run(args):
    names = ["07", "solution"] + (["triton"] if args.triton else [])
    kernels, sources = implementations(names)
    assert args.rounds >= 9
    report = {
        "sources": sources,
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": importlib.metadata.version("flydsl"),
        "routes": digest(args.steps),
        "rounds": args.rounds,
        "seed": args.seed,
        "cases": {},
    }
    stream = torch.cuda.Stream()
    with np.load(args.steps) as data, torch.cuda.stream(stream):
        matrices = tensors(args.seed)[1:]
        gen = torch.Generator(device="cuda").manual_seed(args.seed + 1)
        for key in [k.removesuffix("_ids") for k in data.files if k.endswith("_ids")]:
            result = replay(
                data, key, kernels, matrices, gen, stream, args.rounds, args.seed
            )
            report["cases"][key] = result
            print(key, result["median_us"], result["exact_layers"], flush=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=Path, default=STEPS)
    p.add_argument("--rounds", type=int, default=21)
    p.add_argument("--seed", type=int, default=319)
    p.add_argument("--triton", action="store_true")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--extract", type=Path, nargs="?", const=ROUTING)
    mode.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.extract:
        extract(args.extract, args.steps)
    else:
        run(args)
