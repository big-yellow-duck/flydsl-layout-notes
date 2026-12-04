"""Compare warm W4A16 forward graphs and measure load-time repacks separately."""

import argparse
import hashlib
import json
import random
import runpy
import subprocess
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
from aiter.ops.flydsl import gemm_mxfp4_w4a16 as pr
from benchmark_lesson05_aiter import graphs_for
from benchmark_qwen38_vllm import QUANTIZED, activation, inputs, reference_for

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = (6201, 6202, 6203)


def measure_preparation(repack, packed, scales):
    # Keep one actual prepared result for all shapes/seeds of this projection.
    makers = {
        "lesson06": partial(repack, packed, scales),
        "aiter": partial(pr.prepare_gemm_mxfp4_w4a16_weight, packed, scales),
    }
    prepared = {name: make() for name, make in makers.items()}
    torch.cuda.synchronize()
    samples = {name: [] for name in makers}
    rng = random.Random(6200)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(15):
        order = list(makers)
        rng.shuffle(order)
        for name in order:
            start.record()
            copy = makers[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
            del copy
    return prepared, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    prior = json.loads(
        (RESULTS / "lesson05-vs-aiter-full-graph-gfx1151.json").read_bytes()
    )
    group = QUANTIZED / "mxfp4/rdna3/w4a16"
    native = runpy.run_path(str(group / "05-lds-bank-conflicts/solution.py"))
    repacked = runpy.run_path(str(group / "06-repacked-weights/solution.py"))
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    gpu = torch.cuda.get_device_properties(0)
    arch = gpu.gcnArchName.split(":")[0]
    cus = pr.get_cu_num_device(0)
    assert arch == "gfx1151" and cus == 40
    report = {
        "device": gpu.name,
        "arch": arch,
        "cus": cus,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "aiter_commit": subprocess.check_output(
            ["git", "-C", str(Path(pr.__file__).parent), "rev-parse", "HEAD"], text=True
        ).strip(),
        "checkpoint_revision": prior["revision"],
        "preparation_samples_ms": {},
        "cases": [],
    }
    assert report["aiter_commit"] == prior["aiter_commit"]
    for projection in ("mlp_down", "mlp_gate_up"):
        cases = [case for case in prior["cases"] if case["projection"] == projection]
        _, n, k = cases[0]["shape"]
        for name, digest in prior["weight_sha256"][projection].items():
            assert (
                hashlib.sha256(
                    (args.weights / f"{projection}.{name}.u8").read_bytes()
                ).hexdigest()
                == digest
            )
        packed, scales, dense = inputs(args.weights, projection, n, k)
        reference = reference_for(dense.float())
        del dense
        prepared, prep_samples = measure_preparation(
            repacked["repack_mxfp4_weights"], packed, scales
        )
        report["preparation_samples_ms"][projection] = prep_samples
        words, pr_weights = prepared["lesson06"], prepared["aiter"]
        for case in cases:
            shape = tuple(case["shape"])
            m = shape[0]
            cfg05 = native["Config"](**case["trials"][case["winner"]]["config"])
            cfg06 = repacked["_tuned_configs"]()[shape]
            assert (
                repacked["_default_config"](shape, arch, gpu.multi_processor_count)
                == cfg06
            )
            pr_cfg = pr.select_mxfp4_w4a16_config(arch, *shape, cus)
            assert asdict(pr_cfg) == case["pr_config"]
            rounds = []
            for seed in SEEDS:
                a = activation(m, k, seed).cuda()
                expected = reference(a)
                routes = {
                    "lesson05": (
                        partial(
                            native["matmul_mxfp4_padded_lds"],
                            a,
                            packed,
                            scales,
                            config=cfg05,
                        ),
                        packed,
                        scales,
                    ),
                    "lesson06": (
                        partial(repacked["matmul_mxfp4_repacked"], a, words),
                        words.words,
                        words.scales,
                    ),
                    "aiter": (
                        partial(pr.flydsl_gemm_mxfp4_w4a16, a, pr_weights),
                        pr_weights.packed,
                        pr_weights.scales,
                    ),
                }
                graphs, events, outputs = {}, {}, {}
                for name, (launch, data, exponents) in routes.items():
                    gs, es, outputs[name] = graphs_for(
                        bench, {name: launch}, a, data, exponents, expected, n
                    )
                    graphs.update(gs)
                    events.update(es)
                _, samples, orders = bench["measure"](
                    graphs, 1, 9, 3, seed, events=events
                )
                rounds.append({"seed": seed, "samples_ms": samples, "order": orders})
            ms = {
                name: median(median(r["samples_ms"][name]) for r in rounds)
                for name in routes
            }
            print(projection, m, ms, flush=True)
            report["cases"].append(
                {
                    "projection": projection,
                    "shape": shape,
                    "configs": {
                        "lesson05": asdict(cfg05),
                        "lesson06": asdict(cfg06),
                        "aiter": asdict(pr_cfg),
                    },
                    "rounds": rounds,
                    "median_ms": ms,
                }
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            native["_workspace_for"].cache_clear()
            repacked["_workspace_for"].cache_clear()


if __name__ == "__main__":
    main()
