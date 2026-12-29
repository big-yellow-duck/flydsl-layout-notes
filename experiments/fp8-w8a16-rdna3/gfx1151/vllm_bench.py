"""Compare vLLM's ROCm W8A16 kernels on pinned dense projections."""

import argparse
import json
import math
import random
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import vllm
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import (
    Rdna3FlydslW8A16Fp8LinearKernel,
    TorchW8A16Fp8LinearKernel,
    init_wfp8_a16_linear_kernel,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTensorSym,
    kFp8StaticChannelSym,
)

import bench as b
from vllm_shapes import integration_sources
from workload import rows_for


def implementation():
    """Fingerprint the code that actually ran, even if the wheel is installed."""
    package = "vllm.model_executor.kernels.linear.fp8.rdna3"
    if package + ".runtime" in sys.modules:
        return {
            key: b.digest(Path(sys.modules[f"{package}.{name}"].__file__))
            for key, name in (
                ("selector", "config_selector"),
                ("kernel", "kernel"),
                ("runtime", "runtime"),
            )
        }
    tuned = sys.modules["flydsl_w8a16"]
    return {
        "selector": b.digest(Path(tuned.__file__)),
        "kernel": b.digest(Path(tuned.kernel.__file__)),
    }


def parameters(raw, scales):
    layer = torch.nn.Module()
    layer.processed_weight_dims = (0, 1)
    layer.weight = torch.nn.Parameter(
        raw.clone().view(torch.float8_e4m3fn).T, requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        scales.expand(raw.shape[0]).clone(), requires_grad=False
    )
    return layer


def loading(kernels, raw, scales, count, rounds, seed):
    """Time only the one-time weight processing, including host-side checks."""
    samples = {name: [] for name in kernels}
    rng = random.Random(seed)
    order = list(kernels)
    for i in range(rounds + 1):
        if i % 2:
            rng.shuffle(order)
        else:
            order.reverse()
        layers = {}
        for name in order:
            layers[name] = [parameters(raw, scales) for _ in range(count)]
            b.cool()
            torch.cuda.synchronize()
            start = perf_counter()
            for layer in layers[name]:
                kernels[name].process_weights_after_loading(layer)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if i:
                samples[name].append(elapsed * 1e6 / count)
    for layer in layers["flydsl"]:
        restored = layer.weight.transpose(1, 2).reshape_as(raw)
        assert torch.equal(restored, raw)
        assert torch.equal(
            layer.weight_scale.expand(raw.shape[0]), scales.expand(raw.shape[0])
        )
    return layers, samples


def capture(kernel, layers, xs):
    def launch():
        return [
            kernel.apply_weights(layer, x) for layer, x in zip(layers, xs, strict=True)
        ]

    launch()
    g = torch.cuda.CUDAGraph()
    g.capture_begin()
    outputs = launch()
    g.capture_end()
    return g, outputs


def check_large_prefill(kernel, layer, raw, s, m):
    """Exceed one signed 32-bit buffer limit and check every output row."""
    n, k = raw.shape
    x = torch.zeros((m, k), dtype=torch.bfloat16, device=raw.device)
    rows = torch.arange(m, device=x.device)
    # Vary the offset between chunks, even when 8192 is a multiple of K.
    cols = (rows + rows // k) % k
    x[rows, cols] = 1
    y = kernel.apply_weights(layer, x)
    assert y.shape == (m, n) and y.dtype == torch.bfloat16
    assert max(x.nbytes, y.nbytes) >= 2**31
    errors = []
    for selected, part in zip(cols.split(256), y.split(256), strict=True):
        ref = raw.T[selected].view(torch.float8_e4m3fn).float() * s
        err = (part.float() - ref).abs()
        errors.append((err / (ref.abs() * 0.004 + 0.0001)).amax())
    ratio = torch.stack(errors).max().item()
    assert ratio <= 1
    return {"m": m, "input_bytes": x.nbytes, "output_bytes": y.nbytes, "ratio": ratio}


def run(key, args, preparation, large_prefills):
    raw, s = b.inputs(key)
    n, k = raw.shape
    fly = init_wfp8_a16_linear_kernel(
        kFp8StaticChannelSym,
        kFp8DynamicTensorSym,
        (n, k),
        torch.bfloat16,
        torch.bfloat16,
    )
    assert isinstance(fly, Rdna3FlydslW8A16Fp8LinearKernel)
    baseline = TorchW8A16Fp8LinearKernel(fly.config, fly.layer_param_names)
    kernels = {"torch": baseline, "flydsl": fly}
    count = max(2, math.ceil(96 * 2**20 / raw.numel()))
    layers, preparation[key] = loading(
        kernels, raw, s, count, args.rounds, f"{args.seed}/{key}/load"
    )
    assert layers["flydsl"][0].weight.nbytes == raw.numel()
    assert layers["torch"][0].weight.nbytes == 2 * raw.numel()
    wt = raw.view(torch.float8_e4m3fn).float()
    sizes = list(args.ms or rows_for(key))
    random.Random(f"{args.seed}/{key}").shuffle(sizes)
    for m in sizes:
        torch.manual_seed(args.seed + m)
        xs = [
            torch.randn(m, k, device="cuda", dtype=torch.bfloat16) for _ in range(count)
        ]
        graphs = {}
        outputs = {}
        for tag, kernel in kernels.items():
            graphs[tag], outputs[tag] = capture(kernel, layers[tag], xs)
        norms = {tag: [] for tag in kernels}
        denominators = []
        metrics = []
        for graph in graphs.values():
            graph.replay()
        for start in range(0, m, 512):
            part = slice(start, start + 512)
            ref = (xs[0][part].float() @ wt.T) * s
            denominators.append(ref.square().sum())
            for tag in kernels:
                err = (outputs[tag][0][part].float() - ref).abs()
                norms[tag].append(err.square().sum())
                if tag == "flydsl":
                    metrics.append((err / (ref.abs() * 0.004 + 0.0001)).amax())
        rel_error = {
            tag: (sum(values) / sum(denominators)).sqrt().item()
            for tag, values in norms.items()
        }
        worst = torch.stack(metrics).amax().item()
        assert all(x < 0.01 for x in rel_error.values()), rel_error
        assert worst <= 1, (key, m, worst)
        roof = b.roof(m, n, k, s.numel())
        repeats = max(1, math.ceil(1250 / (count * roof)))
        telemetry = []
        samples = b.measure(
            graphs, args.rounds, repeats, count, args.seed + m, telemetry
        )
        print(
            key,
            m,
            *(f"{tag} {median(ts):.2f}us" for tag, ts in samples.items()),
            flush=True,
        )
        yield {
            "key": key,
            "m": m,
            "n": n,
            "k": k,
            "count": count,
            "repeats": repeats,
            "roof_us": roof,
            "samples_us": samples,
            "relative_l2": rel_error,
            "worst_normalized_error": worst,
            "telemetry": telemetry,
        }
        del outputs, graphs, graph, ref, err, xs
    # Exercise both buffer limits after all latency samples for this shape.
    limit = {"gran.gate_up": 16385, "gran.down": 32769}.get(key)
    if limit:
        b.cool()
        large_prefills[key] = check_large_prefill(
            fly, layers["flydsl"][0], raw, s, limit
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--rounds", type=int, default=13)
    p.add_argument("--seed", type=int, default=3819)
    p.add_argument("--ms", type=int, nargs="+")
    p.add_argument("--cases", nargs="+", choices=list(b.CASES), default=list(b.CASES))
    args = p.parse_args()
    device = b.setup()
    random.Random(args.seed).shuffle(args.cases)
    preparation = {}
    large_prefills = {}
    with set_current_vllm_config(VllmConfig()), torch.inference_mode():
        data = [
            r for key in args.cases for r in run(key, args, preparation, large_prefills)
        ]
    args.output.write_text(
        json.dumps(
            {
                "device": device,
                "python": sys.version.split()[0],
                "vllm": vllm.__version__,
                "harness": b.digest(Path(__file__)),
                "timing": b.digest(Path(b.__file__)),
                "calibration": b.digest(b.RESULTS / "calibration.json"),
                "weights": b.digest(b.HERE / "hashes.json"),
                "sources": integration_sources(),
                **implementation(),
                "seed": args.seed,
                "rounds": args.rounds,
                "preparation_us": preparation,
                "large_prefills": large_prefills,
                "rows": data,
            }
        )
        + "\n"
    )
