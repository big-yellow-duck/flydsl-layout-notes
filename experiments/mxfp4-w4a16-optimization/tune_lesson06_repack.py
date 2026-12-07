"""Select lesson 06 schedules on prepared weights and validate both timing boundaries."""

import argparse
import hashlib
import json
import runpy
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark_qwen38_vllm import QUANTIZED, activation, inputs, reference_for

RESULTS = Path(__file__).resolve().parent / "results"
LESSON = QUANTIZED / "mxfp4/rdna3/w4a16/06-repacked-weights"
MODES = ("baseline", "padding", "padding_swizzle")


def candidates(lesson, case):
    configs = {
        name: lesson["Config"](**row["config"]) for name, row in case["trials"].items()
    }
    inherited = configs[case["winner"]]
    for stage_k in (32, 64, 128):
        placements = [(False, mode) for mode in MODES]
        placements.append((True, inherited.b_lds_mode))
        for registers, mode in placements:
            candidate = replace(
                inherited,
                stage_k=stage_k,
                b_lds_mode=mode,
                right_in_registers=registers,
            )
            try:
                lesson["validate_config"](candidate, case["shape"])
            except ValueError:
                continue
            configs[candidate.name] = candidate
    return configs


def measure(bench, routes, expected, seed, batches):
    # Keep the output storage live until all captured graphs have finished.
    m, n = expected.shape
    storage = expected.new_full((m * n + 16,), -99)
    out = storage[:-16].view(m, n)
    graphs, events = {}, {}
    for name, (launch, data, scales) in routes.items():
        events[name] = bench["graph_timing_events"]()
        graphs[name] = bench["capture"](
            partial(launch, out=out),
            partial(data.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            1,
            events=events[name],
            input_checks=(
                (partial(scales.add_, 1), partial(scales.sub_, 1), 2 * expected),
            ),
        )
        assert (
            out.float() - expected.float()
        ).norm().item() < 0.005 * expected.float().norm().item()
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    medians, samples, _ = bench["measure"](graphs, 1, batches, 2, seed, events=events)
    return medians, samples


def run_case(lesson, bench, case, packed, scales, prepared, reference):
    m, _, k = case["shape"]
    configs = candidates(lesson, case)
    inherited = case["winner"]
    launch = lesson["matmul_mxfp4_repacked"]
    prepare = partial(lesson["repack_mxfp4_weights"], packed, scales)

    def prepared_routes(a, names):
        return {
            name: (
                partial(launch, a, prepared, config=configs[name]),
                prepared.words,
                prepared.scales,
            )
            for name in names
        }

    a = activation(m, k, 6101).cuda()
    medians, screen = measure(bench, prepared_routes(a, configs), reference(a), 6101, 5)
    finalists = list(dict.fromkeys([*sorted(medians, key=medians.get)[:3], inherited]))
    a = activation(m, k, 6102).cuda()
    medians, final = measure(
        bench, prepared_routes(a, finalists), reference(a), 6102, 9
    )
    winner = min(medians, key=medians.get)
    # Preserve the inherited schedule when the recheck advantage is below 1%.
    if medians[winner] >= 0.99 * medians[inherited]:
        winner = inherited
    held_out = []
    for seed in (6111, 6112, 6113):
        a = activation(m, k, seed).cuda()
        routes = {}
        for label, name in (("selected", winner), ("inherited", inherited)):
            forward = partial(launch, a, config=configs[name])
            routes[label] = (
                partial(forward, prepared),
                prepared.words,
                prepared.scales,
            )

            def full(*, out, forward=forward):
                return forward(prepare(), out=out)

            routes[label + "_full"] = (full, packed, scales)
        _, samples = measure(bench, routes, reference(a), seed, 7)
        held_out.append({"seed": seed, "samples_ms": samples})
    return {
        "projection": case["projection"],
        "shape": case["shape"],
        "inherited": inherited,
        "winner": winner,
        "config": asdict(configs[winner]),
        "screen_ms": screen,
        "finalists_ms": final,
        "held_out": held_out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--dispatch-output",
        type=Path,
        help="Write selected shape/config pairs for the lesson",
    )
    args = parser.parse_args()
    prior = json.loads(
        (RESULTS / "lesson05-vs-aiter-full-graph-gfx1151.json").read_bytes()
    )
    torch.set_num_threads(8)
    lesson = runpy.run_path(str(LESSON / "solution.py"))
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    gpu = torch.cuda.get_device_properties(0)
    report = {
        "device": gpu.name,
        "arch": gpu.gcnArchName,
        "multiprocessors": gpu.multi_processor_count,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "checkpoint_revision": prior["revision"],
        "screen_seed": 6101,
        "finalist_seed": 6102,
        "cases": [],
    }
    for projection in ("mlp_down", "mlp_gate_up"):
        for name, digest in prior["weight_sha256"][projection].items():
            assert (
                hashlib.sha256(
                    (args.weights / f"{projection}.{name}.u8").read_bytes()
                ).hexdigest()
                == digest
            )
        cases = [c for c in prior["cases"] if c["projection"] == projection]
        _, n, k = cases[0]["shape"]
        packed, scales, dense = inputs(args.weights, projection, n, k)
        assert scales.max().item() < 254
        reference = reference_for(dense.float())
        del dense
        prepared = lesson["repack_mxfp4_weights"](packed, scales)
        for case in cases:
            print("Tuning", projection, case["shape"][0], flush=True)
            row = run_case(lesson, bench, case, packed, scales, prepared, reference)
            report["cases"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            lesson["_workspace_for"].cache_clear()
            print("Selected", row["winner"], flush=True)

    if args.dispatch_output:
        if (
            gpu.gcnArchName.split(":")[0] != "gfx1151"
            or gpu.multi_processor_count != 20
        ):
            raise ValueError(
                "The lesson dispatch table targets the 20-multiprocessor gfx1151 device"
            )
        table = [
            {"shape": row["shape"], "config": row["config"]} for row in report["cases"]
        ]
        args.dispatch_output.write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()
