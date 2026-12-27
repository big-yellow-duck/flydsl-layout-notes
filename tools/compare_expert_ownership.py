"""Compare complete BF16 expert calls on the course and Qwen4 routing fixtures.

Use --vllm for fused_experts or --triton-experts for TritonExperts.apply.
Both use a ROCm environment with vLLM installed. No model download is needed.
The optional --profile mode is a worker for rocprofv3 --selected-regions.
"""

import argparse
import contextlib
import ctypes
import dataclasses
import hashlib
import importlib.metadata
import itertools
import json
import os
import random
import runpy
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import torch
from bench_expert_ownership import ROOT, SHAPES, faster

BENCH = runpy.run_path(str(ROOT / "benchmark.py"))
NAIVE = runpy.run_path(str(ROOT / "00-naive/solution.py"))
QWEN = SHAPES[0][1:]
VLLM = "vllm-triton"
CASES = ("q1", "q16", "q16s", "q64", "c16", "c16s", "c337", "c337s")


PREFILL_CASES = tuple(
    f"q{t}{suffix}" for t in (1024, 2048, 4096, 8192) for suffix in ("", "s")
)
MEDIUM_TOKENS = (129, 160, 192, 224, 256, 257, 320, 384, 448, 512)
MEDIUM_CASES = tuple(
    f"q{t}{suffix}" for t in MEDIUM_TOKENS for suffix in ("", "s", "r")
)
DISPATCH_TOKENS = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    *MEDIUM_TOKENS,
    513,
    768,
    1023,
    1024,
    2048,
    2049,
    3072,
    4096,
    6144,
    8192,
)
DISPATCH_CASES = tuple(
    f"q{t}{suffix}"
    for t in DISPATCH_TOKENS
    for suffix in ("", "s", "r")
    if not (t == 1 and suffix == "s")  # The balanced and skewed IDs coincide.
)
GROUPED = "05-expert-scheduling"
SINGLE = "01-one-row-wave"
OWNERSHIP = ROOT / "expert-ownership"
BRANCH_BASELINE = OWNERSHIP / "07-route-ranks" / "solution.py"
PREFILL = ROOT / "prefil"
MEDIUM = PREFILL / "medium"
EARLY_PREFILL = PREFILL / "04-sorted-weights" / "solution.py"


def lesson_paths(args):
    small = sorted(OWNERSHIP.glob("*/solution.py"))
    middle = sorted(MEDIUM.glob("*/solution.py"))
    large = sorted(PREFILL.glob("*/solution.py"))
    if args.candidate:
        # Test a file outside the course before deciding whether to promote it.
        stages = {"ownership": small, "medium": middle, "prefil": large}[args.track]
        base = [p for p in stages if int(p.parent.name[:2]) == args.start]
        if not base:
            raise ValueError("Use --start to select one existing baseline lesson")
        candidate = Path(args.candidate)
        if base[0].parent.name == candidate.parent.name:
            raise ValueError("Give the candidate its own directory name")
        return [base[0], candidate]
    if args.track == "dispatch":
        return [small[-1], middle[-1], EARLY_PREFILL, large[-1]]
    if args.track == "controls":
        return [ROOT / GROUPED / "solution.py", large[0]]
    stages = {"ownership": small, "medium": middle, "prefil": large}[args.track]
    if args.through is not None:
        stages = [p for p in stages if int(p.parent.name[:2]) <= args.through]
    if args.track != "ownership" and not args.start:
        # Both longer-prompt progressions branched from 07. New decode
        # lessons apply below their M range and do not replace that control.
        return [BRANCH_BASELINE, *stages]
    return [p for p in stages if int(p.parent.name[:2]) >= args.start]


def select(variants, shape, track):
    """Choose a graph by shape. Its GPU workgroups can use live routing counts."""
    if track != "dispatch":
        return variants
    small, medium, early, large = (name for name in variants if name != VLLM)
    tokens = shape[0]
    if tuple(shape[1:]) != QWEN or tokens < MEDIUM_TOKENS[0]:
        name = small
    elif tokens <= MEDIUM_TOKENS[-1]:
        name = medium
    elif tokens < 1024:
        # Checking the valid-route count did not win throughout this interval.
        name = early
    else:
        name = large
    return {k: v for k, v in variants.items() if k in (name, VLLM)}


def inputs(label, *, routing_seed=29):
    """q = Qwen4, c = course, s = skewed, r = random top-k, h = same experts."""
    skewed = label.endswith("s")
    random_ids = label.endswith("r")
    hot = label.endswith("h")
    tokens = int(label[1:-1] if random_ids or skewed or hot else label[1:])
    if label.startswith("q") and tokens > 0:
        shape = (tokens, *QWEN)
        cpu = BENCH["make_fixed_route_inputs"](
            *shape, routing="skewed" if skewed else "balanced", seed=15
        )
        if random_ids:
            generator = torch.Generator().manual_seed(routing_seed)
            scores = torch.rand(tokens, shape[2], generator=generator)
            cpu[-1].copy_(scores.topk(shape[-1], dim=1).indices)
        if hot:
            # Every token uses the same distinct experts, in slot order.
            cpu[-1].copy_(torch.arange(shape[-1]).expand_as(cpu[-1]))
        perm = torch.randperm(shape[2], generator=torch.Generator().manual_seed(15))
        cpu[-1].copy_(perm[cpu[-1].long()])
    elif label in CASES and label.startswith("c"):
        shape = next(s for s in SHAPES if s[0] == tokens)
        cpu = NAIVE["make_inputs"](*shape)
        k = shape[-1]
        ids = torch.arange(tokens * k).reshape(tokens, k) % shape[2]
        if skewed:
            ids[: 4 * tokens // 5] = torch.arange(k)
        cpu[-1].copy_(ids)
    else:
        raise ValueError(f"Unknown case {label}")
    return shape, cpu


def triton_experts_call(shape, gpu):
    """Build vLLM's modular Triton expert with its public workspace contract."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts

    t, h, e, i, k = shape
    activation = MoEActivation.SILU
    config = FusedMoEConfig(
        num_experts=e,
        experts_per_token=k,
        hidden_dim=h,
        intermediate_size=i,
        num_local_experts=e,
        num_logical_experts=e,
        activation=activation,
        device=gpu[0].device,
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=gpu[0].dtype,
        max_num_tokens=t,
    )
    experts = TritonExperts(config, FUSED_MOE_UNQUANTIZED_CONFIG)
    shapes = experts.workspace_shapes(t, 2 * i, h, k, e, e, None, activation)
    workspace13, workspace2, output = (gpu[0].new_empty(s) for s in shapes)

    def launch():
        experts.apply(
            output,
            *gpu,
            activation=activation,
            global_num_experts=e,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
        return output

    return launch


def calls(variants, shape, gpu, schedules, *, modular=False):
    for name, module in variants.items():
        if name == VLLM:
            launch = (
                triton_experts_call(shape, gpu)
                if modular
                else partial(module.fused_experts, *gpu)
            )
            yield name, launch
            continue
        kwargs = {}
        if name == GROUPED:
            # An allowed, wider preset of the earlier grouped kernel.
            config = module["Config"](32, 64, 64, group_m=4)
            kwargs["config"] = config
            spec = module["_workspace_spec"](shape, config.block_m)
            schedules[name] = dataclasses.asdict(config)
        else:
            spec = module["_workspace_spec"](shape)
            if "_default_config" in module:
                config = module["_default_config"](shape)
                if name == SINGLE:
                    config = dataclasses.replace(config, row_waves=1)
                    kwargs["config"] = config
                schedules[name] = dataclasses.asdict(config)
                if "_fused_workers" in module:
                    capacity = next(dims[0] for key, dims, _ in spec if key == "tiles")
                    schedules[name].update(
                        fuse_rows=module["FUSE_ROWS"],
                        spacing=module["SPACING"],
                        workers=module["_fused_workers"](shape[2], capacity),
                    )
        workspace = {
            key: torch.empty(dims, dtype=dtype, device=gpu[0].device)
            for key, dims, dtype in spec
        }
        yield (
            name,
            partial(
                module["moe_bf16"],
                *gpu,
                out=torch.empty_like(gpu[0]),
                workspace=workspace,
                **kwargs,
            ),
        )


def check(output, expected):
    torch.testing.assert_close(output, expected, atol=0.008, rtol=0.018)
    return (output.float() - expected.float()).abs().max().item()


def capture(launch, stream, expected, gpu, changed, changed_expected):
    # Keep the original return tensor alive, including vLLM's graph allocation.
    check(launch(), expected)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = launch()
    ids = gpu[-1]
    original = ids.clone()
    ids.copy_(changed)
    output.fill_(float("nan"))
    graph.replay()
    check(output, changed_expected)
    ids.copy_(original)
    output.fill_(float("nan"))
    graph.replay()
    error = check(output, expected)
    return graph, output, error


def measure(launches, stream, rounds, repeats, seed):
    # Alternate each seeded permutation and its reverse. Include submission
    # and completion, even on hosts whose GPU event timestamps are all zero.
    rng = random.Random(seed)
    samples = {name: [] for name in launches}
    order = list(launches)
    for index in range(rounds):
        if index % 2:
            order.reverse()
        else:
            rng.shuffle(order)
        for name in order:
            launch = launches[name]
            stream.synchronize()
            start = time.perf_counter_ns()
            for _ in range(repeats):
                launch()
            stream.synchronize()
            samples[name].append(
                round((time.perf_counter_ns() - start) / (1000 * repeats), 3)
            )
    return {
        "repeats": repeats,
        "median_us": {name: statistics.median(x) for name, x in samples.items()},
        "samples_us": samples,
    }


def compare(result, previous, current):
    a, b = (result["samples_us"][n] for n in (previous, current))
    return {
        "baseline": previous,
        "candidate": current,
        "wins": sum(y < x for x, y in zip(a, b, strict=True)),
        "speedup": round(statistics.median(a) / statistics.median(b), 4),
        "passed": faster(b, a),
    }


def profiler_control(active):
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    function = lib.roctxProfilerResume if active else lib.roctxProfilerPause
    if function(ctypes.c_uint64(0)):
        raise RuntimeError("ROCTx profiler control failed")


def run_case(label, variants, args, *, fixture=None, repeats=None):
    if fixture is None:
        shape, cpu = inputs(label, routing_seed=getattr(args, "routing_seed", 29))
    else:
        shape, cpu = fixture
    variants = select(variants, shape, args.track)
    gpu = tuple(t.cuda() for t in cpu)
    expected = BENCH["fixed_route_reference"](*cpu).cuda()
    # A different valid routing on exactly the same storage. vLLM and FlyDSL
    # must both read these IDs during replay, even for one-token decode.
    changed = (cpu[-1] + 1) % shape[2]
    if shape[0] >= 512:
        # Move one token off the balanced tile boundary as well.
        changed[0] = (cpu[-1][0] + 7) % shape[2]
    changed_expected = BENCH["fixed_route_reference"](*cpu[:-1], changed).cuda()
    changed = changed.cuda()
    stream = torch.cuda.current_stream()
    schedules = {}
    modular = getattr(args, "triton_experts", False)
    launchers = dict(calls(variants, shape, gpu, schedules, modular=modular))
    row = {"shape": shape, "active_experts": cpu[-1].unique().numel()}
    row["order"] = list(variants)
    if schedules:
        row["schedules"] = schedules
    if VLLM in variants:
        module = variants[VLLM]
        row["vllm_entrypoint"] = "TritonExperts.apply" if modular else "fused_experts"
        row["vllm_config"] = module.try_get_optimal_moe_config(
            gpu[1].shape, gpu[2].shape, shape[-1], None, shape[0]
        )
        row["vllm_tuned_or_override"] = module.has_configured_moe_config(
            gpu[2].shape, None, shape[0]
        )
    if args.profile:
        row["max_abs_error"] = {}
        for name, launch in launchers.items():
            check(launch(), expected)
            stream.synchronize()
            profiler_control(True)
            try:
                for _ in range(args.profile):
                    output = launch()
                    stream.synchronize()
            finally:
                profiler_control(False)
            row["max_abs_error"][name] = check(output, expected)
        return row

    graphs = {
        name: capture(launch, stream, expected, gpu, changed, changed_expected)
        for name, launch in launchers.items()
    }
    row["max_abs_error"] = {name: entry[2] for name, entry in graphs.items()}
    replays = {name: entry[0].replay for name, entry in graphs.items()}
    for _ in range(3):
        for launch in replays.values():
            launch()
    if repeats is None:
        repeats = 40 if shape[1] == 128 else (8 if shape[0] < 16 else 3)
    result = measure(replays, stream, args.rounds, repeats, args.order_seed)
    lessons = [name for name in variants if name != VLLM]
    comparisons = list(itertools.pairwise(lessons))
    if args.track == "controls":
        comparisons = [(name, lessons[-1]) for name in lessons[:-1]]
    if VLLM in variants:
        comparisons.append((VLLM, lessons[-1]))
    result["comparisons"] = [compare(result, a, b) for a, b in comparisons]
    row["graph"] = result
    for _, output, _ in graphs.values():
        check(output, expected)
    print(label, result["median_us"], file=sys.stderr, flush=True)
    return row


def main(args):
    if args.profile:
        profiler_control(False)
    torch.set_num_threads(4)
    paths = lesson_paths(args)
    if not paths:
        raise ValueError("No lessons selected")
    variants = {p.parent.name: runpy.run_path(str(p)) for p in paths}
    if args.track == "controls":
        # Use the *same* kernel at exactly the same M/N/K tile and group sizes.
        name = paths[-1].parent.name
        module = variants.pop(name)
        variants[SINGLE] = module
        variants[name] = module
    versions = ["flydsl"]
    if args.vllm:
        from vllm.model_executor.layers.fused_moe import fused_moe

        variants[VLLM] = fused_moe
        versions.extend(["vllm", "triton"])
    report = {
        "device": torch.cuda.get_device_name(0),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "hsa_override": os.getenv("HSA_OVERRIDE_GFX_VERSION"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        **{package: importlib.metadata.version(package) for package in versions},
        "source_sha256": {
            p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        "order": list(variants),
        "options": vars(args),
        "cases": {},
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for label in args.cases:
            report["cases"][label] = run_case(label, variants, args)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm", action="store_true", help="Include vLLM Triton")
    parser.add_argument(
        "--triton-experts",
        action="store_true",
        help="Use vLLM's modular TritonExperts.apply with its own workspace sizes",
    )
    parser.add_argument(
        "--track",
        choices=("ownership", "medium", "prefil", "controls", "dispatch"),
        default="ownership",
    )
    parser.add_argument(
        "--start", type=int, help="First numbered lesson in the selected track"
    )
    parser.add_argument(
        "--through", type=int, help="Last retained lesson for a progression replay"
    )
    parser.add_argument(
        "--candidate",
        help="Compare an experimental solution.py with the lesson named by --start",
    )
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--order-seed", type=int, default=15)
    parser.add_argument(
        "--routing-seed",
        type=int,
        default=29,
        help="Random top-k score seed for qTr cases, independent of measurement order",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        help="For example, q512, q512s (skewed), q512r (random) or q512h (same eight experts)",
    )
    parser.add_argument("--profile", type=int, default=0, metavar="CALLS")
    args = parser.parse_args()
    args.vllm = args.vllm or args.triton_experts
    if args.cases is None:
        args.cases = {
            "ownership": CASES,
            "medium": MEDIUM_CASES,
            "prefil": PREFILL_CASES,
            "controls": PREFILL_CASES,
            "dispatch": DISPATCH_CASES,
        }[args.track]
    if args.candidate and args.start is None:
        parser.error("Use --start to name the baseline for --candidate")
    if args.start is not None and (
        args.start < 0 or args.track in ("controls", "dispatch")
    ):
        parser.error(
            "--start requires a nonnegative number and the ownership, medium or prefil track"
        )
    if args.start is None:
        args.start = 4 if args.track == "ownership" else 0
    if args.through is not None and (
        args.through < max(1, args.start)
        or args.candidate
        or args.track in ("controls", "dispatch")
    ):
        parser.error("--through selects an end lesson in the retained progression")
    if args.rounds < 9 or args.profile < 0 or len(set(args.cases)) != len(args.cases):
        parser.error(
            "Use at least nine rounds, nonnegative profile calls and unique cases"
        )
    with contextlib.redirect_stdout(sys.stderr):
        report = main(args)
    print(json.dumps(report, indent=2, allow_nan=False))
    failures = [
        f"{case}: {pair['candidate']} failed to beat {pair['baseline']}"
        for case, result in report["cases"].items()
        for pair in result.get("graph", {}).get("comparisons", [])
        if not pair["passed"]
    ]
    if failures:
        raise SystemExit("\n".join(failures))
