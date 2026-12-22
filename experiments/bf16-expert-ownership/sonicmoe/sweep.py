"""Measure alternative tiles for AITER's two grouped GEMMs on complete graphs.

The stock config and FlyDSL with matching rounding are controls in every case.
Temporarily supply launch settings to the unmodified AITER Triton kernels while
capturing each candidate. Never write to the AITER installation.
"""

import argparse
import contextlib
import csv
import importlib.metadata
import runpy
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import compare_expert_ownership as bench
import compare_sonicmoe as sonic

DEFAULT = "stock"
FLY = "flydsl-matched"
SETTINGS = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "GROUP_SIZE_M", "num_stages")
TILES = (
    "16,64,64,2,8,2",
    "16,128,64,4,8,2",
    "16,128,32,4,8,2",
    "16,256,64,8,8,2",
    "32,64,64,4,8,2",
    "32,128,64,4,8,2",
    "64,64,64,4,8,2",
    "64,128,64,4,8,2",
    "128,64,64,4,8,2",
    "128,128,64,8,8,2",
    "128,128,64,4,8,2",
)
CASES = ("q8", "q64r", "q256s", "q512r", "q1024", "q2048s", "q4096r", "q8192", "q8192s")


def parse_tile(spec):
    values = list(map(int, spec.split(",")))
    if len(values) != len(SETTINGS):
        raise ValueError("Specify M,N,K,warps,group,stages")
    m, n, k, warps, group, stages = values
    if not (
        m in (16, 32, 64, 128, 256)
        and n in (16, 32, 64, 128, 256)
        and k in (16, 32, 64, 128)
        and warps in (1, 2, 4, 8, 16)
        and group in (1, 2, 4, 8, 16)
        and stages in (1, 2, 3)
    ):
        raise ValueError(f"Unsupported setting {spec}")
    return dict(zip(SETTINGS, values, strict=True))


def settings(spec):
    if spec in (DEFAULT, FLY):
        return contextlib.nullcontext()
    from aiter.ops.triton.utils import sonicmoe_config_utils as configs

    up, _, down = spec.partition("/")
    # Patch only config lookup in this process. Keep the stock call path and
    # record the same six settings for both projections unless a pair is given.
    table = {
        (1024, 2048, 256, True): parse_tile(up),
        (2048, 512, 256, False): parse_tile(down or up),
    }

    def lookup(n, k, e, gather=False, specialized=False):
        if specialized:
            raise ValueError("Disable Qwen3 specialization for this Qwen4 sweep")
        return table[n, k, e, gather].copy()

    from aiter.ops.triton.moe import sonicmoe as sm

    if sm.get_grouped_gemm_fwd_config is not configs.get_grouped_gemm_fwd_config:
        raise ValueError("Unexpected AITER config selector")
    return patch.object(sm, "get_grouped_gemm_fwd_config", lookup)


def run_case(args, sm, label, modules):
    shape, cpu = bench.inputs(label, routing_seed=args.routing_seed)
    selected = bench.select(modules, shape, "dispatch")
    (lesson,) = selected
    gpu = tuple(t.cuda() for t in cpu)
    weights = sonic.sonic_inputs(gpu, args.weight_layout)
    expected = sonic.sonic_reference(*cpu).cuda()
    shifted = (cpu[-1] + 1) % shape[2]
    shifted[0] = (cpu[-1][0] + 7) % shape[2]
    other = sonic.sonic_reference(*cpu[:-1], shifted).cuda()
    shifted_gpu = shifted.cuda()
    launches = {FLY: dict(bench.calls(selected, shape, gpu, {}))[lesson]}
    for spec in [DEFAULT, *args.variant]:
        launches[spec] = sonic.sonic_call(sm, weights)[0]
    stream = torch.cuda.current_stream()
    graphs = {}
    for spec, launch in launches.items():
        with settings(spec):
            graphs[spec] = bench.capture(
                launch, stream, expected, gpu, shifted_gpu, other
            )
    replays = {k: g[0].replay for k, g in graphs.items()}
    for _ in range(3):
        for replay in replays.values():
            replay()
    result = bench.measure(replays, stream, args.rounds, args.replays, args.order_seed)
    rows = []
    for spec, (_, output, _) in graphs.items():
        error = bench.check(output, expected)
        comparison = bench.compare(result, spec, FLY)
        rows.append(
            {
                "case": label,
                "layout": args.weight_layout,
                "flydsl": importlib.metadata.version("flydsl"),
                "lesson": lesson,
                "tile": spec,
                "max_abs_error": error,
                "replays": args.replays,
                "rounds": args.rounds,
                "order_seed": args.order_seed,
                "routing_seed": args.routing_seed,
                "median_us": result["median_us"][spec],
                "samples_us": " ".join(map(str, result["samples_us"][spec])),
                "flydsl_paired_wins": comparison["wins"] if spec != FLY else "",
                "flydsl_speedup": comparison["speedup"] if spec != FLY else "",
            }
        )
    return rows


def main(args):
    from aiter.ops.triton.moe import sonicmoe as sm

    torch.set_num_threads(4)
    paths = bench.lesson_paths(argparse.Namespace(track="dispatch", candidate=None))
    with tempfile.TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        copies = sonic.match_rounding(paths, Path(tmp))
        modules = {p.parent.name: runpy.run_path(str(p)) for p in copies}
        for i, label in enumerate(args.cases):
            with contextlib.redirect_stdout(sys.stderr):
                rows = run_case(args, sm, label, modules)
            if not i:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(rows[0]), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerows(rows)
            sys.stdout.flush()
            best = min(rows[1:], key=lambda r: r["median_us"])
            print(
                label,
                rows[0]["median_us"],
                rows[1]["median_us"],
                best["tile"],
                best["median_us"],
                best["flydsl_speedup"],
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", action="append", help="M,N,K,warps,group,stages[/down]"
    )
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument(
        "--weight-layout", choices=("vllm", "expert-kn"), default="vllm"
    )
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--replays", type=int, default=2)
    parser.add_argument("--order-seed", type=int, default=71)
    parser.add_argument("--routing-seed", type=int, default=29)
    options = parser.parse_args()
    options.variant = options.variant or list(TILES)
    if options.replays < 1 or options.rounds < 3 or options.rounds % 2 == 0:
        parser.error(
            "Use positive replays and an odd number of rounds of at least three"
        )
    if len(options.variant) != len(set(options.variant)) or set(options.variant) & {
        DEFAULT,
        FLY,
    }:
        parser.error(
            "Each --variant must be distinct from the controls and other variants"
        )
    if len(set(options.cases)) != len(options.cases) or not all(
        x.startswith("q") for x in options.cases
    ):
        parser.error("Use distinct Qwen4 cases")
    main(options)
