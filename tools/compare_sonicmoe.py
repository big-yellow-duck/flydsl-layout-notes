"""Graph-only BF16 comparison against AITER SonicMoE on fixed top-k inputs.

Start after the router and top-k selection in moe_TC_softmax_topk_layer.
Run AITER's metadata builder, both projections and weighted sum inside replay.
See experiments/bf16-expert-ownership/sonicmoe for the pinned AITER source.
"""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import compare_expert_ownership as bench
import torch

SONIC = "aiter-sonicmoe"
ROUNDING = (
    Path(__file__).resolve().parents[1]
    / "experiments/bf16-expert-ownership/sonicmoe/rounding.patch"
)


def match_rounding(paths, folder):
    """Apply the rounding control to scratch copies. Lesson files stay intact."""
    copies = []
    for path in paths:
        target = folder / path.parent.name / path.name
        target.parent.mkdir()
        copies.append(shutil.copyfile(path, target))
    subprocess.run(
        ["git", "apply", "--unidiff-zero", str(ROUNDING)], cwd=folder, check=True
    )
    return copies


def sonic_inputs(gpu, layout):
    """Optionally repack constant weights once, never in the timed region."""
    x, w1, w2, scores, ids = gpu

    def pack(weight):
        if layout == "expert-kn":
            return weight.transpose(1, 2).contiguous().transpose(1, 2)
        if layout == "legacy":
            return weight.permute(1, 2, 0).contiguous().permute(2, 0, 1)
        if layout != "vllm":
            raise ValueError(layout)
        return weight

    return x, pack(w1), pack(w2), scores, ids


def sonic_call(sm, gpu):
    """The fixed-K suffix of AITER's BF16 layer, including the routing work."""
    x, w_gate_up, w_down, scores, ids = gpu
    t, k = ids.shape
    e = w_down.shape[0]
    # AITER's legacy public layouts are views. No hidden weight copies.
    w1 = w_gate_up.permute(1, 2, 0)
    w2 = w_down.permute(1, 2, 0)
    counts, offsets, gather, scatter, reverse = (
        torch.empty(n, device=x.device, dtype=torch.int32)
        for n in (e, e + 1, t * k, t * k, t * k)
    )
    activation = sm.ActivationType.SWIGLU

    def launch():
        sm.TC_topk_router_metadata_triton(
            ids, e, counts, offsets, gather, scatter, reverse
        )
        a, h = sm._UpProjection.apply(
            x,
            w1,
            None,
            offsets,
            t * k,
            k,
            gather,
            scatter,
            reverse,
            None,
            False,
            activation,
            True,
            True,
            False,
            False,
        )
        return sm._DownProjection.apply(
            a,
            h,
            w2,
            None,
            scores,
            offsets,
            t,
            k,
            gather,
            scatter,
            reverse,
            None,
            False,
            activation,
            False,
            True,
        )

    return launch, counts


def public_layer(sm, gpu):
    """Produce a reference output and recover its routing from the public API."""
    x, w1, w2, _, ids = gpu
    e, k = w2.shape[0], ids.shape[1]
    router_w = w1[:, 0, :].contiguous()
    output, logits, counts = sm.moe_TC_softmax_topk_layer(
        x,
        router_w,
        w1.permute(1, 2, 0),
        None,
        w2.permute(1, 2, 0),
        None,
        k,
        0,
        is_inference_mode_enabled=True,
        concat_layout=True,
    )
    scores, indices = sm.TC_Softmax_Topk_Router_Function.apply(
        logits, e, k, True, False
    )
    return output, counts, scores, indices


def check_adapter(sm, gpu):
    """Check the suffix against a complete real call, outside of timing."""
    x, w1, w2, _, _ = gpu
    x = x[:32]
    output, counts, scores, indices = public_layer(sm, (x, *gpu[1:]))
    launch, observed = sonic_call(sm, (x, w1, w2, scores, indices))
    torch.testing.assert_close(launch(), output, atol=0, rtol=0)
    torch.testing.assert_close(observed, counts, atol=0, rtol=0)
    return {"tokens": x.shape[0], "equal_outputs": True, "equal_counts": True}


def sonic_reference(x, w1, w2, scores, ids):
    """Independent Torch math with AITER's two different rounding points."""
    routes = torch.empty((*ids.shape, x.shape[1]), dtype=torch.float32)
    for e in ids.unique().tolist():
        token, slot = torch.where(ids == e)
        pair = torch.nn.functional.linear(x[token].float(), w1[e].float())
        gate, up = pair.bfloat16().float().chunk(2, dim=-1)
        activated = (torch.nn.functional.silu(gate) * up).bfloat16().float()
        down = torch.nn.functional.linear(activated, w2[e].float())
        routes[token, slot] = down.bfloat16().float() * scores[token, slot, None]
    return routes.sum(dim=1).bfloat16()


def run_case(sm, variants, label, args, *, validate=False):
    shape, cpu = bench.inputs(label, routing_seed=args.routing_seed)
    variants = bench.select(variants, shape, "dispatch")
    name = next(iter(variants))
    gpu = tuple(value.cuda() for value in cpu)
    row = {
        "shape": shape,
        "active_experts": cpu[-1].unique().numel(),
        "order": [name, SONIC],
        "schedules": {},
    }
    sonic_gpu = sonic_inputs(gpu, args.weight_layout)
    if validate:
        row["adapter"] = check_adapter(sm, sonic_gpu)
    fly = dict(bench.calls(variants, shape, gpu, row["schedules"]))[name]
    sonic, counts = sonic_call(sm, sonic_gpu)
    launches = {name: fly, SONIC: sonic}

    def references(values):
        expected = sonic_reference(*values).cuda()
        fly_expected = (
            expected
            if args.match_rounding
            else bench.BENCH["fixed_route_reference"](*values).cuda()
        )
        return {name: fly_expected, SONIC: expected}

    expected = references(cpu)
    stream = torch.cuda.current_stream()
    if args.profile:
        row["max_abs_error"] = {}
        for n, launch in launches.items():
            bench.check(launch(), expected[n])
            stream.synchronize()
            bench.profiler_control(True)
            try:
                for _ in range(args.profile):
                    output = launch()
                    stream.synchronize()
            finally:
                bench.profiler_control(False)
            row["max_abs_error"][n] = bench.check(output, expected[n])
        return row
    changed = (cpu[-1] + 1) % shape[2]
    if shape[0] >= 512:
        changed[0] = (cpu[-1][0] + 7) % shape[2]
    changed_gpu = changed.cuda()
    graphs = {}
    other = references((*cpu[:-1], changed))
    for n, launch in launches.items():
        graphs[n] = bench.capture(
            launch, stream, expected[n], gpu, changed_gpu, other[n]
        )
    row["max_abs_error"] = {n: g[2] for n, g in graphs.items()}
    replays = {n: g[0].replay for n, g in graphs.items()}
    for _ in range(3):
        for replay in replays.values():
            replay()
    result = bench.measure(
        replays, stream, args.rounds, 8 if shape[0] < 16 else 3, args.order_seed
    )
    result["comparisons"] = [bench.compare(result, SONIC, name)]
    row["graph"] = result
    for n, (_, output, _) in graphs.items():
        bench.check(output, expected[n])
    torch.testing.assert_close(
        counts.cpu(), cpu[-1].flatten().bincount(minlength=shape[2]).int()
    )
    diff = graphs[name][1].float() - graphs[SONIC][1].float()
    row["between"] = {
        "max_abs": diff.abs().max().item(),
        "rmse": diff.square().mean().sqrt().item(),
        "outside_tolerance": int(
            (
                ~torch.isclose(
                    graphs[name][1].float(),
                    graphs[SONIC][1].float(),
                    atol=0.008,
                    rtol=0.018,
                )
            )
            .sum()
            .item()
        ),
    }
    print(label, result["median_us"], row["between"], file=sys.stderr, flush=True)
    return row


def main(args, folder):
    if args.profile:
        bench.profiler_control(False)
    from aiter.ops.triton.moe import sonicmoe as sm

    torch.set_num_threads(4)
    paths = bench.lesson_paths(argparse.Namespace(track="dispatch", candidate=None))
    selected = match_rounding(paths, folder) if args.match_rounding else paths
    variants = {p.parent.name: runpy.run_path(str(p)) for p in selected}
    source = Path(sm.__file__).resolve()
    root = source.parents[4]
    arch = torch.cuda.get_device_properties(0).gcnArchName
    config = (
        source.parents[1]
        / "configs"
        / arch.split(":")[0]
        / "triton/moe/sonicmoe_bf16/DEFAULT.json"
    )
    h, e, i, _ = bench.QWEN
    if sm._use_qwen3_tuned_configs():
        raise ValueError(
            "Unset SONIC_MOE_USE_QWEN3_TUNED_GEMM for the target-specific baseline"
        )
    kernels = source.parents[1] / "_triton_kernels/moe"
    sources = (
        source,
        config,
        kernels / "activations.py",
        kernels / "moe_routing/bitmatrix_sonicmoe.py",
        kernels / "moe_routing/routing_sonicmoe.py",
        kernels / "sonicmoe/grouped_gemm.py",
        kernels / "sonicmoe/token_gather.py",
    )
    report = {
        "device": torch.cuda.get_device_name(0),
        "arch": arch,
        "hsa_override": os.getenv("HSA_OVERRIDE_GFX_VERSION"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        **{
            package: importlib.metadata.version(package)
            for package in ("flydsl", "triton")
        },
        "source_sha256": {
            p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
        },
        "sonicmoe": {
            "commit": subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
            ).strip(),
            "sha256": {
                str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sources
            },
            "gate_up": sm.get_grouped_gemm_fwd_config(
                2 * i, h, e, True, sm._use_qwen3_tuned_configs()
            ),
            "down": sm.get_grouped_gemm_fwd_config(
                h, i, e, False, sm._use_qwen3_tuned_configs()
            ),
        },
        "order": [*variants, SONIC],
        "options": vars(args),
        "cases": {},
    }
    if args.match_rounding:
        report["rounding_sha256"] = {
            "patch": hashlib.sha256(ROUNDING.read_bytes()).hexdigest(),
            **{
                p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in selected
            },
        }
    with torch.cuda.stream(torch.cuda.Stream()):
        for index, label in enumerate(args.cases):
            print(f"Checking {label}", file=sys.stderr, flush=True)
            report["cases"][label] = run_case(
                sm, variants, label, args, validate=index == 0
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=bench.DISPATCH_CASES)
    parser.add_argument(
        "--weight-layout", choices=("vllm", "expert-kn", "legacy"), default="vllm"
    )
    parser.add_argument(
        "--match-rounding",
        action="store_true",
        help="Apply the SonicMoE BF16 rounding control to temporary copies of FlyDSL",
    )
    parser.add_argument("--order-seed", type=int, default=97)
    parser.add_argument("--routing-seed", type=int, default=29)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--profile", type=int, default=0)
    options = parser.parse_args()
    if options.profile < 0 or len(options.cases) != len(set(options.cases)):
        parser.error("Use a nonnegative profile count and unique case names")
    if not all(case.startswith("q") for case in options.cases):
        parser.error("This comparison uses the Qwen4 dimensions")
    if options.rounds < 3 or options.rounds % 2 == 0:
        parser.error("--rounds must be odd and at least three")
    with contextlib.redirect_stdout(sys.stderr), tempfile.TemporaryDirectory() as tmp:
        data = main(options, Path(tmp))
    print(json.dumps(data, indent=2, allow_nan=False))
    if not options.profile and not all(
        row["graph"]["comparisons"][0]["passed"] for row in data["cases"].values()
    ):
        raise SystemExit(1)
