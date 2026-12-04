"""Compare the lesson 05 schedule with the same schedule reading repacked words."""

import argparse
import hashlib
import json
import runpy
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_qwen38_vllm import (
    PROJECTIONS,
    QUANTIZED,
    activation,
    inputs,
    reference_for,
)

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    group = QUANTIZED / "mxfp4/rdna3/w4a16"
    native = runpy.run_path(str(group / "05-lds-bank-conflicts/solution.py"))
    repacked = runpy.run_path(str(group / "06-repacked-weights/solution.py"))
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    prior = json.loads(
        (RESULTS / "lesson05-vs-aiter-full-graph-gfx1151.json").read_text()
    )
    report = {
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "checkpoint": prior["revision"],
        "activation_seed": 606,
        "cases": [],
    }
    for projection in ("mlp_down", "mlp_gate_up"):
        n, k = PROJECTIONS[projection]
        for kind, digest in prior["weight_sha256"][projection].items():
            assert (
                hashlib.sha256(
                    (args.weights / f"{projection}.{kind}.u8").read_bytes()
                ).hexdigest()
                == digest
            )
        packed, scales, dense = inputs(args.weights, projection, n, k)
        reference = reference_for(dense.float())
        del dense
        prepare = partial(repacked["repack_mxfp4_weights"], packed, scales)
        prepared = prepare()
        for m in (1, 512):
            shape = [m, n, k]
            case = next(c for c in prior["cases"] if c["shape"] == shape)
            knobs = case["trials"][case["winner"]]["config"]
            a = activation(m, k, 606).cuda()
            expected = reference(a)
            storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
            out = storage[:-16].view(m, n)
            direct = partial(
                native["matmul_mxfp4_padded_lds"],
                a,
                packed,
                scales,
                config=native["Config"](**knobs),
                out=out,
            )
            forward = partial(
                repacked["matmul_mxfp4_repacked"],
                a,
                config=repacked["Config"](**knobs),
                out=out,
            )
            graphs, events = {}, {}
            for name, launch, weights, exponents in (
                ("lesson05", direct, packed, scales),
                (
                    "lesson06_full",
                    lambda forward=forward, prepare=prepare: forward(prepare()),
                    packed,
                    scales,
                ),
                (
                    "lesson06_reuse",
                    partial(forward, prepared),
                    prepared.words,
                    prepared.scales,
                ),
            ):
                events[name] = bench["graph_timing_events"]()
                graphs[name] = bench["capture"](
                    launch,
                    partial(weights.bitwise_xor_, 0x88),
                    out,
                    storage[-16:],
                    expected,
                    1,
                    events=events[name],
                    input_checks=(
                        (
                            partial(exponents.add_, 1),
                            partial(exponents.sub_, 1),
                            expected * 2,
                        ),
                    ),
                )
                assert (
                    (out.float() - expected.float()).norm() / expected.float().norm()
                ).item() < 0.005
            for _ in range(3):
                for graph in graphs.values():
                    graph.replay()
            medians, samples, order = bench["measure"](
                graphs, 1, 15, 3, 630, events=events
            )
            report["cases"].append(
                {
                    "shape": shape,
                    "config": knobs,
                    "median_ms": medians,
                    "samples_ms": samples,
                    "order": order,
                }
            )
            print(shape, medians, flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
