"""Replay recorded Qwen4 routes on the retained and experimental BF16 kernels."""

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import os
import runpy
import sys
import zipfile
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from controls import CONTROLS, control

HERE = Path(__file__).resolve().parent
NOTES = HERE.parents[2]
sys.path.insert(0, str(NOTES / "tools"))
import compare_expert_ownership as bench

RANKS = bench.OWNERSHIP / "07-route-ranks" / "solution.py"
COUNTED = bench.OWNERSHIP / "08-counted-decode" / "solution.py"
STRIDE = HERE.parent / "08-fused-grid-stride" / "solution.py"
ROUTES = HERE / "fixtures.zip"
H, E, I, K = 2048, 256, 512, 8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementations(names, temp=None):
    modules, kernels, sources = {}, {}, {}
    for name in names:
        if name == "triton":
            from vllm.model_executor.layers.fused_moe.experts import triton_moe

            kernels[name] = None, {}
            sources[name] = {
                "path": triton_moe.__name__,
                "sha256": digest(Path(triton_moe.__file__)),
                "vllm": importlib.metadata.version("vllm"),
                "triton": importlib.metadata.version("triton"),
            }
            continue
        tag, *settings = name.split(":")
        if tag == "07":
            path = RANKS
        elif tag == "grid":
            path = STRIDE
        elif tag == "solution":
            path = COUNTED
        elif tag in CONTROLS:
            path = temp / (tag + ".py")
            path.write_text(control(tag, COUNTED, RANKS))
        else:
            path = HERE / (tag + ".py")
        if path not in modules:
            modules[path] = runpy.run_path(str(path))
        kwargs = dict(setting.split("=") for setting in settings)
        kernels[name] = (modules[path], {k: int(v) for k, v in kwargs.items()})
        origin = (
            f"controls.py/{tag}" if tag in CONTROLS else str(path.relative_to(NOTES))
        )
        sources[name] = {"path": origin, "sha256": digest(path)}
    return kernels, sources


def cases(root, names):
    with (root / "manifest.csv").open() as stream:
        rows = {r["case"]: r for r in csv.DictReader(stream) if int(r["m"]) <= 128}
    want = set(names)
    if "all" in want:
        want = set(rows)
    elif "m64" in want:
        want.remove("m64")
        want.update(k for k, r in rows.items() if int(r["m"]) == 64)
    if missing := want - set(rows):
        raise ValueError(f"Unknown cases {missing}")
    return {k: r for k, r in rows.items() if k in want}


def get_routes(root, label, row):
    path = root / (label + ".npz")
    with np.load(io.BytesIO(path.read_bytes())) as data:
        weights = torch.from_numpy(data["topk_weights"])
        ids = torch.from_numpy(data["topk_ids"])
    assert weights.dtype == torch.float32 and ids.dtype == torch.int32
    assert ids.shape == weights.shape == (int(row["m"]), K)
    assert (ids >= 0).all() and (ids < E).all()
    assert (ids.sort().values.diff(dim=-1) > 0).all()
    assert torch.allclose(weights.sum(-1), torch.ones(len(ids)))
    counts = ids.flatten().bincount(minlength=E)
    rows = 1 if len(ids) == 1 else 8 if len(ids) <= 16 else 16
    summary = {
        "tag": row["tag"],
        "step": int(row["step"]),
        "layer": int(row["layer"]),
        "m": len(ids),
        "active": counts.count_nonzero().item(),
        "peak": counts.max().item(),
        "batches": int(((counts + rows - 1) // rows).sum()),
        "rows": rows,
        "route_sha256": digest(path),
    }
    assert summary["active"] == int(row["active"]) and summary["peak"] == int(
        row["peak"]
    )
    return weights.cuda(), ids.cuda(), summary


def tensors(seed):
    # The saved trace contains real routing coefficients and IDs only. The
    # BF16 hidden states and expert matrices are identical across competitors.
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def sample(*dims):
        return (
            torch.randn(*dims, generator=gen, device="cuda")
            .div_(dims[-1] ** 0.5)
            .bfloat16()
        )

    x = torch.randn(128, H, generator=gen, device="cuda").bfloat16()
    return x, sample(E, 2 * I, H), sample(E, H, I)


def run_case(label, kernels, root, row, inputs, stream, options):
    weights, ids, report = get_routes(root, label, row)
    m = len(ids)
    shape = (m, H, E, I, K)
    gpu = (inputs[0][:m], *inputs[1:], weights, ids)
    # Every replay must read current IDs, even when the number of live tiles
    # changes and an expert receives many more rows than the original capture.
    changed = (torch.arange(K, dtype=torch.int32, device="cuda") + 201).repeat(m, 1)
    expected = bench.BENCH["fixed_route_reference"](*gpu)
    other = bench.BENCH["fixed_route_reference"](*gpu[:-1], changed)
    captures, owners, launchers, errors = {}, {}, {}, {}
    for name, (module, kwargs) in kernels.items():
        if name == "triton":
            from vllm.model_executor.layers.fused_moe import fused_moe

            launch = bench.triton_experts_call(shape, gpu)
            report["vllm_entrypoint"] = "TritonExperts.apply"
            report["vllm_config"] = fused_moe.try_get_optimal_moe_config(
                gpu[1].shape, gpu[2].shape, K, None, m
            )
            report["vllm_tuned_or_override"] = fused_moe.has_configured_moe_config(
                gpu[2].shape, None, m
            )
            workspace = {}
        else:
            workspace = {
                key: torch.empty(dims, device="cuda", dtype=dtype)
                for key, dims, dtype in module["_workspace_spec"](shape)
            }
            out = torch.empty_like(gpu[0])
            launch = partial(
                module["moe_bf16"], *gpu, out=out, workspace=workspace, **kwargs
            )
        launchers[name] = launch
        graph, result, error = bench.capture(
            launch, stream, expected, gpu, changed, other
        )
        if name != "triton":
            assert result is out
        owners[name] = workspace, result
        captures[name] = graph
        errors[name] = error
    report["max_abs_error"] = errors
    report["order"] = list(kernels)
    if options.profile:
        for launch in launchers.values():
            stream.synchronize()
            bench.profiler_control(True)
            try:
                for _ in range(options.profile):
                    launch()
                    stream.synchronize()
            finally:
                bench.profiler_control(False)
    else:
        for _ in range(3):
            for graph in captures.values():
                graph.replay()
        stream.synchronize()
        repeats = options.repeats or max(2, min(25, 3800 // (report["active"] * 33)))
        timings = bench.measure(
            {k: g.replay for k, g in captures.items()},
            stream,
            options.rounds,
            repeats,
            options.seed + int(row["layer"]),
        )
        report.update(timings)
        report["comparison"] = [
            bench.compare(timings, options.variants[0], k) for k in options.variants[1:]
        ]
        if "triton" in kernels and "solution" in kernels:
            report["vs_triton"] = bench.compare(timings, "triton", "solution")
        for _, out in owners.values():
            bench.check(out, expected)
        baseline = owners[options.variants[0]][1]
        report["bitwise_equal_to_first"] = {
            name: torch.equal(output, baseline) for name, (_, output) in owners.items()
        }
        if options.variants[0] != "triton":
            assert all(
                v for k, v in report["bitwise_equal_to_first"].items() if k != "triton"
            )
    return report


@torch.inference_mode()
def run(options):
    if options.profile:
        bench.profiler_control(False)
    if options.root.is_file():
        with zipfile.ZipFile(options.root) as archive:
            return compare(options, zipfile.Path(archive) / options.cohort)
    return compare(options, options.root / options.cohort)


def compare(options, root):
    rows = cases(root, options.cases)
    assert rows and len(set(options.variants)) == len(options.variants)
    assert options.rounds >= 9 and options.repeats >= 0
    with TemporaryDirectory() as folder:
        kernels, sources = implementations(options.variants, Path(folder))
        return measure(options, root, rows, kernels, sources)


def measure(options, root, rows, kernels, sources):
    report = {
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "flydsl": importlib.metadata.version("flydsl"),
        "driver_arch_override": os.getenv("HSA_OVERRIDE_GFX_VERSION"),
        "sources": sources,
        "options": {
            k: v for k, v in vars(options).items() if k not in ("output", "root")
        },
        "order": options.variants,
        "cases": {},
    }
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        inputs = tensors(options.seed)
        for label, row in rows.items():
            result = run_case(label, kernels, root, row, inputs, stream, options)
            report["cases"][label] = result
            print(label, result.get("median_us", "profiled"), flush=True)
            temp = options.output.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2) + "\n")
            temp.replace(options.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROUTES)
    p.add_argument("--cohort", default="queue1")
    p.add_argument("--cases", nargs="+", default=["m64"])
    p.add_argument("--variants", nargs="+", default=["07", "solution"])
    p.add_argument("--rounds", type=int, default=11)
    p.add_argument("--repeats", type=int, default=0)
    p.add_argument("--profile", type=int, default=0)
    p.add_argument("--seed", type=int, default=15)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
