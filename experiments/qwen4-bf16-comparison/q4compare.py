"""Compare BF16 MoE with fixed inputs, preallocated FlyDSL scratch, and paired timings."""

import argparse
import contextlib
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2] / "lessons/01-gpu-programming/15-bf16-moe"
STAGES = {
    "gather": "expert-ownership/04-register-gather",
    "naive": "00-naive",
    "grouped": "01-grouped-wmma",
    "fused": "02-fused",
    "decode": "03-decode",
    "prefill": "04-prefill",
    "schedule": "05-expert-scheduling",
    "adaptive": "06-adaptive-dispatch",
}
DEFAULT_CASES = [
    (1, 512, 32, 384, 2, "balanced"),
    (8, 512, 32, 384, 2, "balanced"),
    (64, 512, 32, 384, 2, "balanced"),
    (256, 512, 32, 384, 2, "balanced"),
    (256, 512, 32, 384, 2, "skewed"),
]


def load_solution(name, stage):
    path = ROOT / stage / "solution.py"
    spec = importlib.util.spec_from_file_location(f"_bf16_moe_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import the MoE solution at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    return module


def parse_case(spec):
    fields = spec.split(",")
    if len(fields) != 6 or fields[-1] not in ("balanced", "skewed"):
        raise argparse.ArgumentTypeError("case must be T,H,E,I,top_k,balanced|skewed")
    try:
        shape = tuple(map(int, fields[:5]))
    except ValueError as error:
        raise argparse.ArgumentTypeError("case dimensions must be integers") from error
    if min(shape) <= 0 or shape[-1] > shape[2]:
        raise argparse.ArgumentTypeError("dimensions must be positive and top_k <= E")
    return (*shape, fields[-1])


def make_fixed_route_inputs(
    tokens, hidden, experts, intermediate, top_k, *, routing="balanced", seed=15
):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=gen).bfloat16()
    gate_up = (
        torch.randn(experts, 2 * intermediate, hidden, generator=gen) / hidden**0.5
    ).bfloat16()
    down = (
        torch.randn(experts, hidden, intermediate, generator=gen) / intermediate**0.5
    ).bfloat16()
    row = torch.arange(tokens)[:, None]
    slot = torch.arange(top_k)[None, :]
    if routing == "balanced":
        ids = (row * top_k + slot) % experts
    elif routing == "skewed":
        ids = (row * (row % 5 == 0) + slot) % experts
    else:
        raise ValueError(f"Unknown routing distribution {routing}")
    weights = torch.softmax(torch.randn(tokens, top_k, generator=gen), dim=1)
    return x, gate_up, down, weights, ids.int()


def fixed_route_reference(x, w_gate_up, w_down, topk_weights, topk_ids):
    """Independent per-expert Torch reference using the actual BF16 inputs."""
    tokens, hidden = x.shape
    experts = w_down.shape[0]
    routes = torch.zeros(
        (*topk_ids.shape, hidden), dtype=torch.float32, device=x.device
    )
    for expert in range(experts):
        token, slot = torch.where(topk_ids == expert)
        gate, up = (
            torch.nn.functional.linear(x[token].float(), w_gate_up[expert].float())
            .bfloat16()
            .float()
            .chunk(2, dim=-1)
        )
        silu = torch.nn.functional.silu(gate).bfloat16().float()
        activated = (silu * up).bfloat16()
        down = torch.nn.functional.linear(activated.float(), w_down[expert].float())
        routes[token, slot] = (
            (down * topk_weights[token, slot, None]).bfloat16().float()
        )
    return routes.sum(dim=1).bfloat16().view(tokens, hidden)


def torch_control(cpu_ids, gpu, out):
    """Use BF16 GEMMs with FP32 output and fixed expert assignments."""
    x, gate_up, down, weights, _ = gpu
    route_count = cpu_ids.numel()
    top_k = cpu_ids.shape[1]
    h = x.shape[1]
    plan = []
    for expert in range(down.shape[0]):
        slots = torch.where(cpu_ids.view(-1) == expert)[0]
        if slots.numel():
            plan.append((expert, slots.cuda(), (slots // top_k).cuda()))
    contributions = torch.empty((route_count, h), dtype=torch.float32, device=x.device)

    def launch():
        for expert, slots, tokens in plan:
            pair = torch.mm(
                x.index_select(0, tokens), gate_up[expert].T, out_dtype=torch.float32
            )
            gate, up = pair.bfloat16().float().chunk(2, dim=1)
            silu = torch.nn.functional.silu(gate).bfloat16().float()
            activated = (silu * up).bfloat16()
            value = torch.mm(activated, down[expert].T, out_dtype=torch.float32)
            contributions.index_copy_(0, slots, value)
        out.copy_(
            (contributions.view(*weights.shape, h) * weights[..., None])
            .bfloat16()
            .float()
            .sum(dim=1)
        )
        return out

    return launch


def configs(module, name):
    config = module.Config
    candidates = {
        "wide": (config(16, 64, 32), config(16, 64, 32)),
        "prefetch": (config(16, 64, 32, True), config(16, 64, 32, True)),
        "narrow": (config(16, 16, 32, True), config(16, 32, 32, True)),
        "m32": (config(32, 64, 32, True), config(32, 64, 32, True)),
        "k64": (config(16, 64, 64, True), config(16, 64, 64, True)),
        "mixed": (config(16, 64, 32, True), config(16, 64, 64, True)),
        "group-m": (config(16, 32, 32, group_m=4), config(16, 32, 32, group_m=4)),
    }
    return candidates[name]


def callbacks(lessons, shape, gpu, cpu_ids, out, tune, vllm):
    naive = lessons["naive"]
    grouped = lessons["grouped"]
    fused = lessons["fused"]
    result = {"torch-expert": (torch_control(cpu_ids, gpu, out), False)}

    def add(name, module, *, options=None):
        options = {} if options is None else options
        config = options.get("config")
        bm = config.block_m if config else 16
        if (
            module is not lessons["gather"]
            and module is not naive
            and module is not grouped
        ):
            spec = module._workspace_spec(
                shape,
                bm,
                dispatch=options.get("dispatch", "auto"),
                atomic=options.get("atomic", False),
            )
        elif module is grouped:
            spec = module._workspace_spec(shape, bm)
        else:
            spec = module._workspace_spec(shape)
        workspace = {
            key: torch.empty(dims, dtype=dtype, device=out.device)
            for key, dims, dtype in spec
        }

        def launch():
            return module.moe_bf16(*gpu, out=out, workspace=workspace, **options)

        result[name] = (launch, True)

    add("naive", naive)
    add("grouped", grouped)
    add("fused-grouped", fused, options={"dispatch": "grouped"})
    add("fused-atomic", fused, options={"dispatch": "grouped", "atomic": True})
    add("fused-auto", fused)
    add("direct-wmma", fused, options={"dispatch": "direct-wmma"})
    add("gemv-4", fused, options={"dispatch": "gemv", "k_lanes": 4})
    add("decode", lessons["decode"], options={"dispatch": "gemv"})
    add("prefill", lessons["prefill"], options={"dispatch": "grouped"})
    add("schedule", lessons["schedule"], options={"dispatch": "grouped"})
    add("adaptive", lessons["adaptive"])
    add("gather", lessons["gather"])
    if tune:
        for name in ("wide", "prefetch", "narrow", "m32", "k64", "mixed", "group-m"):
            gate, down = configs(fused, name)
            add(
                f"fused-{name}",
                fused,
                options={
                    "dispatch": "grouped",
                    "config": gate,
                    "down_config": down,
                },
            )
        for k_lanes in (2, 8):
            add(
                f"gemv-{k_lanes}",
                fused,
                options={"dispatch": "gemv", "k_lanes": k_lanes},
            )
    if vllm:
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        def launch_vllm():
            return fused_experts(*gpu)

        result["vllm-triton"] = (launch_vllm, False)
    return result


def check(output, expected, name):
    # Allow different accumulation orders and activation approximations.
    rtol, atol = (0.025, 0.025) if name == "vllm-triton" else (0.018, 0.008)
    torch.testing.assert_close(output, expected, rtol=rtol, atol=atol)


def prepare_graphs(
    launches, output, expected, ids, changed_ids, changed_expected, nodes
):
    graphs = {}
    errors = {}
    for name, (launch, dynamic) in launches.items():
        output.fill_(float("nan"))
        result = launch()
        torch.cuda.synchronize()
        check(result, expected, name)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(nodes):
                result = launch()
        if dynamic:
            backup = ids.clone()
            try:
                ids.copy_(changed_ids)
                result.fill_(float("nan"))
                graph.replay()
                check(result, changed_expected, name)
            finally:
                ids.copy_(backup)
        result.fill_(float("nan"))
        graph.replay()
        check(result, expected, name)
        if name in ("adaptive", "vllm-triton"):
            # Both methods see the same reference. Record the stricter lesson
            # tolerance separately from the existing per-backend pass checks.
            delta = (result.float() - expected.float()).abs()
            errors[name] = {
                "max_abs": delta.max().item(),
                "mean_abs": delta.mean().item(),
                "outside_lesson_tolerance": int(
                    (delta > 0.008 + 0.018 * expected.float().abs()).sum().item()
                ),
            }
        graphs[name] = (graph, result)
    return graphs, errors


def timings(launches, iterations, work_per_call, rounds, seed):
    rng = random.Random(seed)
    samples = {name: [] for name in launches}
    host = {name: [] for name in launches}
    for _ in range(rounds):
        order = list(launches)
        rng.shuffle(order)
        for name in order:
            launch = launches[name]
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            before = time.perf_counter_ns()
            start.record()
            for _ in range(iterations):
                launch()
            stop.record()
            stop.synchronize()
            denominator = iterations * work_per_call
            host[name].append((time.perf_counter_ns() - before) / 1000 / denominator)
            samples[name].append(start.elapsed_time(stop) * 1000 / denominator)
    if any(value <= 0 for values in samples.values() for value in values):
        return "synchronized-host", host
    return "gpu-event", samples


def route_stats(ids, experts, block_m):
    counts = torch.bincount(ids.long().view(-1), minlength=experts)
    active = counts[counts > 0]
    tiles = sum(math.ceil(count / block_m) for count in active.tolist())
    padded = tiles * block_m
    return {
        "active_experts": active.numel(),
        "mean_rows_per_active_expert": ids.numel() / active.numel(),
        "max_rows_per_expert": active.max().item(),
        "padding_fraction": (padded - ids.numel()) / padded,
    }


def run_case(lessons, case, args):
    shape, routing = case[:-1], case[-1]
    inputs = make_fixed_route_inputs(*shape, routing=routing, seed=args.seed)
    experts = torch.randperm(
        shape[2], generator=torch.Generator().manual_seed(args.seed)
    )
    inputs[4].copy_(experts[inputs[4].long()])
    gpu = tuple(value.cuda() for value in inputs)
    # Exercise both worklist and clear/reset logic with substantially different loads.
    changed = gpu[4].clone()
    changed[::2] = -1
    changed[1::2] = torch.arange(shape[-1], dtype=changed.dtype, device=changed.device)
    changed_expected = fixed_route_reference(*inputs[:4], changed.cpu()).cuda()
    expected = fixed_route_reference(*inputs).cuda()
    output = torch.empty_like(gpu[0])
    launches = callbacks(lessons, shape, gpu, inputs[4], output, args.tune, args.vllm)
    if args.only:
        launches = {name: launches[name] for name in args.only}
    graphs, errors = prepare_graphs(
        launches, output, expected, gpu[4], changed, changed_expected, args.nodes
    )
    metadata = {}
    if "adaptive" in launches:
        metadata["adaptive_path"] = lessons["adaptive"]._dispatch(shape, "auto")
    if "vllm-triton" in launches:
        from vllm.model_executor.layers.fused_moe import fused_moe

        # BF16 unquantized experts use a None configuration dtype.
        if hasattr(fused_moe, "has_configured_moe_config"):
            metadata["vllm_tuned_or_override"] = fused_moe.has_configured_moe_config(
                gpu[2].shape, None, shape[0]
            )
            metadata["vllm_config"] = fused_moe.try_get_optimal_moe_config(
                gpu[1].shape, gpu[2].shape, shape[-1], None, shape[0]
            )
    methods = {}
    all_samples = {}
    for mode, launchers, work_per_call in (
        (
            "graph",
            {name: graph.replay for name, (graph, _) in graphs.items()},
            args.nodes,
        ),
        ("direct", {name: pair[0] for name, pair in launches.items()}, 1),
    ):
        method, samples = timings(
            launchers, args.iterations, work_per_call, args.rounds, 15
        )
        methods[mode] = method
        all_samples[mode] = samples
    medians = {
        mode: {
            name: round(statistics.median(times), 3) for name, times in samples.items()
        }
        for mode, samples in all_samples.items()
    }
    print(case, medians, file=sys.stderr, flush=True)
    if args.trace:
        trace = Path(args.trace)
        trace.mkdir(parents=True, exist_ok=True)
        for name in launches:
            if name == "torch-expert":
                continue
            # Repeated direct launches provide one kernel sample per phase per invocation.
            activities = [
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
            with torch.profiler.profile(activities=activities) as profiler:
                for _ in range(args.iterations):
                    launches[name][0]()
                torch.cuda.synchronize()
            label = "-".join(map(str, case))
            profiler.export_chrome_trace(str(trace / f"{label}-{name}.json"))
    return {
        "shape": list(shape),
        "routing": routing,
        "route_stats": route_stats(inputs[4], shape[2], 16),
        **metadata,
        "graph_error": errors,
        "timing_method": methods,
        "median_us": medians,
        "samples_us": all_samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=parse_case, action="append", dest="cases")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument(
        "--vllm", action="store_true", help="Include installed vLLM Triton BF16 experts"
    )
    parser.add_argument("--seed", type=int, default=15)
    parser.add_argument("--only", nargs="+", help="Select named implementations")
    parser.add_argument("--nodes", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument(
        "--trace", type=Path, help="Write per-kernel Chrome traces for direct launches"
    )
    args = parser.parse_args()
    if min(args.nodes, args.rounds, args.iterations) < 1:
        parser.error("nodes, rounds, and iterations must be positive")
    lessons = {name: load_solution(name, stage) for name, stage in STAGES.items()}
    torch.set_num_threads(4)
    torch.cuda.init()
    details = {
        "device": torch.cuda.get_device_name(0),
        "gpu": torch.cuda.get_device_properties(0).gcnArchName,
        "hsa_override_gfx_version": os.getenv("HSA_OVERRIDE_GFX_VERSION"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": importlib.metadata.version("flydsl"),
        "vllm": importlib.metadata.version("vllm") if args.vllm else None,
        "seed": args.seed,
        "graph_invocations_per_capture": args.nodes,
        "iterations": args.iterations,
        "rounds": args.rounds,
        "cases": [
            run_case(lessons, case, args) for case in (args.cases or DEFAULT_CASES)
        ],
    }
    if args.vllm:
        import triton

        details["triton"] = triton.__version__
    return details


if __name__ == "__main__":
    # Imported backends can emit messages during initialization. Preserve
    # stdout for the machine-readable report.
    with contextlib.redirect_stdout(sys.stderr):
        report = main()
    print(json.dumps(report, indent=2))
