"""Tune the word-major lesson and compare against the PR's normal dispatch."""

import argparse
import hashlib
import json
import math
import random
import runpy
import statistics
import subprocess
import sys
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
LESSON = runpy.run_path(str(ROOT / "solution.py"))
PR_HEAD = "0556505ab5877ba66b794f73bf1a8cbd4f36a1a3"
PROJECTIONS = {"mlp_down": (5120, 17408), "mlp_gate_up": (34816, 5120)}


def schedules(m):
    base = LESSON["Config"](right_cache_modifier=0, k_unroll=2)
    if m <= 16:
        seeds = [
            base,
            replace(base, group_tile_n=32, waves_per_group_n=1),
            replace(base, group_tile_n=128, waves_per_group_n=4),
        ]
    else:
        seeds = [
            replace(base, group_tile_m=rows, waves_per_group_m=waves, split_k=1)
            for rows, waves in ((32, 1), (64, 2), (128, 4))
        ]
    choices = [LESSON["_TRACE_CONFIG"], *seeds]
    for cfg in seeds:
        choices.extend(
            (
                cfg,
                replace(cfg, stage_k=128, b_lds_layout="padding_swizzle"),
                replace(
                    cfg,
                    stage_k=32,
                    b_lds_layout="baseline",
                    split_k=2 if m <= 64 else 1,
                ),
            )
        )
    direct = replace(base, left_in_registers=True, right_in_registers=True)
    if m <= 16:
        for width, waves in ((16, 1), (32, 2), (64, 4), (128, 4)):
            for stage, splits, unroll in (
                (32, 1, 4),
                (32, 4, 2),
                (64, 2, 4),
                (128, 4, 2),
            ):
                choices.append(
                    replace(
                        direct,
                        group_tile_n=width,
                        waves_per_group_n=waves,
                        stage_k=stage,
                        split_k=splits,
                        k_unroll=unroll,
                    )
                )
    else:
        for rows, wm, width, wn in (
            (32, 1, 64, 2),
            (64, 2, 64, 2),
            (64, 4, 64, 1),
            (128, 4, 64, 2),
            (128, 4, 128, 2),
            (256, 8, 64, 1),
        ):
            for stage, splits in ((32, 1), (64, 1), (64, 2), (128, 1)):
                choices.append(
                    replace(
                        direct,
                        group_tile_m=rows,
                        waves_per_group_m=wm,
                        group_tile_n=width,
                        waves_per_group_n=wn,
                        stage_k=stage,
                        split_k=splits,
                    )
                )
    return list(dict.fromkeys(choices))


def load_weights(directory, name):
    n, k = PROJECTIONS[name]
    tensors, hashes = [], {}
    for kind, width in (("weight", k // 2), ("weight_scale", k // 32)):
        path = directory / f"{name}.{kind}.u8"
        if path.stat().st_size != n * width:
            raise ValueError(f"Unexpected size for {path}")
        with path.open("rb") as source:
            hashes[kind] = hashlib.file_digest(source, "sha256").hexdigest()
        tensors.append(
            torch.from_file(str(path), size=n * width, dtype=torch.uint8)
            .view(n, width)
            .cuda()
        )
    return *tensors, hashes


def decode_rows(data, scales):
    codes = torch.stack((data & 15, data >> 4), -1).flatten(1)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=data.device)
    values = torch.where(codes < 8, 1, -1) * lut[(codes & 7).long()]
    factors = (scales.float() - 127).exp2().masked_fill(scales == 255, torch.nan)
    return values * factors.repeat_interleave(32, dim=1)


def full_output_errors(x, packed, scales, lesson_out, pr_out):
    # Accumulate squared errors in channel blocks so the complete dense weight
    # matrix never needs to coexist with the two prepared representations.
    totals = torch.zeros(3, dtype=torch.float64, device=x.device)
    a = x.float()
    for start in range(0, len(packed), 256):
        rows = slice(start, start + 256)
        w = decode_rows(packed[rows], scales[rows])
        exact = a @ w.T
        lesson = lesson_out[:, rows].float()
        upstream = pr_out[:, rows].float()
        totals += torch.stack(
            [
                value.square().sum(dtype=torch.float64)
                for value in (exact, lesson - exact, upstream - exact)
            ]
        )
    denominator, lesson_error, pr_error = totals.tolist()
    errors = {
        label: math.sqrt(value / denominator)
        for label, value in (
            ("lesson_vs_checkpoint", lesson_error),
            ("pr_vs_checkpoint", pr_error),
        )
    }
    if (
        not all(math.isfinite(value) for value in errors.values())
        or max(errors.values()) > 0.005
    ):
        raise AssertionError(errors)
    return errors


def paired(launches, expected, x, cols, out, flush, xs, perf, rounds, seed):
    """Use upstream graph boundaries, eviction reads and changed-input checks."""
    stream = torch.cuda.Stream()
    conditioning = torch.cuda.CUDAGraph()
    with torch.cuda.graph(conditioning, stream=stream):
        flush.sum(dtype=torch.int32)
        x.view(torch.uint8).sum(dtype=torch.int32)
        xs.sum()
    graphs, samples = {}, {}
    for label, launch in launches.items():
        launch()
        torch.cuda.synchronize()
        for regime, calls in (("hot", 8 if len(x) < 128 else 2), ("evicted", 1)):
            graph, events, count = perf["capture"](launch, calls, stream)
            x.view(torch.uint8).bitwise_xor_(128)
            out.fill_(float("nan"))
            graph.replay()
            perf["check"](out[:, cols], -expected[label])
            x.view(torch.uint8).bitwise_xor_(128)
            out.fill_(float("nan"))
            graph.replay()
            perf["check"](out[:, cols], expected[label])
            graphs[label, regime] = graph, events, count
            samples.setdefault(label, {})[regime] = []
    rng = random.Random(seed)
    for _ in range(rounds):
        order = list(graphs)
        rng.shuffle(order)
        for label, regime in order:
            graph, events, count = graphs[label, regime]
            (graph if regime == "hot" else conditioning).replay()
            graph.replay()
            torch.cuda.synchronize()
            samples[label][regime].append(
                1000 * events[0].elapsed_time(events[1]) / count
            )
    return samples


def score(samples):
    return math.sqrt(
        statistics.median(samples["hot"]) * statistics.median(samples["evicted"])
    )


def run_case(
    m,
    packed,
    scales,
    weights,
    pr_weights,
    refs,
    pr,
    perf,
    flush,
    prior,
    final_seed,
    rounds,
    grouped_weights,
):
    cols, dense = refs
    n, k = packed.shape[0], packed.shape[1] * 2
    xs = torch.ones(m, device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    configs = schedules(m)
    options = {c.name: c for c in configs}
    launch = LESSON["matmul_mxfp4_repacked"]

    def fixture(seed):
        rng = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn((m, k), device="cuda", generator=rng).to(torch.float8_e4m3fn)
        exact = x.float() @ dense.T
        return x, exact.bfloat16().float()

    screen = (
        {}
        if prior is None
        else {name: v for name, v in prior["screen_us"].items() if name in options}
    )
    remaining = [cfg for cfg in configs if cfg.name not in screen]
    if remaining:
        x, exact = fixture(42)
        # Screen in small groups to bound graph-private split-K scratch.
        for start in range(0, len(remaining), 3):
            launches = {
                c.name: partial(launch, x, weights, config=c, out=out)
                for c in remaining[start : start + 3]
            }
            screen.update(
                paired(
                    launches,
                    dict.fromkeys(launches, exact),
                    x,
                    cols,
                    out,
                    flush,
                    xs,
                    perf,
                    5,
                    42,
                )
            )
            LESSON["_workspace_for"].cache_clear()

    # Keep both staging families in the held-out measurement even when the
    # fastest two candidates overall come from the same family.
    def best_family(direct):
        names = [c.name for c in configs if c.right_in_registers == direct]
        return sorted(names, key=lambda name: score(screen[name]))[:2]

    direct = best_family(True)
    staged = best_family(False)
    # A matched pair changes only the B placement flag, while the independent
    # LDS screen can choose different tiles and splits.
    matched = {}
    for name in direct:
        cfg = replace(options[name], right_in_registers=False)
        options[cfg.name] = cfg
        matched[name] = cfg.name
    best = direct + staged + list(matched.values())
    original = LESSON["_TRACE_CONFIG"].name
    finalists = list(dict.fromkeys([*best, original]))
    x, exact = fixture(final_seed)
    launches = {
        name: partial(launch, x, weights, config=options[name], out=out)
        for name in finalists
    }
    launches["pr"] = partial(pr.gemm, x, pr_weights, xs, out=out)
    if grouped_weights is not None:
        launches["pr_grouped"] = partial(pr.gemm, x, grouped_weights, xs, out=out)
    expected = dict.fromkeys(launches, exact)
    final = paired(
        launches, expected, x, cols, out, flush, xs, perf, rounds, final_seed
    )
    winner = min(finalists, key=lambda name: score(final[name]))
    direct_winner = min(direct, key=lambda name: score(final[name]))
    staged_winner = min(
        [*staged, *matched.values(), original], key=lambda name: score(final[name])
    )
    upstream = pr.gemm(x, pr_weights, xs)

    def errors_for(name):
        return full_output_errors(
            x, packed, scales, launch(x, weights, config=options[name]), upstream
        )

    LESSON["_workspace_for"].cache_clear()

    family_errors = {name: errors_for(name) for name in (direct_winner, staged_winner)}
    print(
        [m, n, k],
        "lesson / PR hot us",
        *(round(statistics.median(final[key]["hot"]), 1) for key in (winner, "pr")),
        flush=True,
    )
    return {
        "shape": [m, n, k],
        "config": asdict(options[winner]),
        "winner": winner,
        "original": original,
        "direct_winner": direct_winner,
        "staged_winner": staged_winner,
        "matched_lds": matched[direct_winner],
        "family_configs": {
            name: asdict(options[name]) for name in (direct_winner, staged_winner)
        },
        "family_errors": family_errors,
        "pr_mode": pr_weights.mode,
        "pr_config": pr.choose_config(
            m, n, k, pr_weights.mode, **pr.get_device_capabilities(x.device.index)
        ),
        "screen_us": screen,
        "final_us": final,
        "full_output_relative_rms": family_errors[winner]
        if winner in family_errors
        else errors_for(winner),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flydsl-src", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--exact-control",
        action="store_true",
        help="Shift the checkpoint exponents up by five to test identical operand values",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--shortlist",
        type=Path,
        help="Reuse the screen from a prior run and repeat the paired finals",
    )
    parser.add_argument("--m", nargs="+", type=int, default=[1, 16, 64, 256, 1024])
    parser.add_argument(
        "--projection", choices=PROJECTIONS, nargs="+", default=list(PROJECTIONS)
    )
    parser.add_argument("--final-seed", type=int, default=1374)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument(
        "--pr-grouped",
        action="store_true",
        help="Also time upstream with K32 grouped scaling",
    )
    args = parser.parse_args()
    src = args.flydsl_src.resolve()
    head = subprocess.check_output(
        ["git", "-C", str(src), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != PR_HEAD:
        parser.error(f"Expected PR 1374 at {PR_HEAD}")
    sys.path.insert(0, str(src))
    from kernels.gemm import rdna4_mxfp4 as pr

    perf = runpy.run_path(str(src / "tests/perf/bench_rdna4_mxfp4.py"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    flush = torch.ones(256 * 1024**2, dtype=torch.uint8, device="cuda")
    report = {
        "pr_head": head,
        "final_seed": args.final_seed,
        "rounds": args.rounds,
        "lesson_scaling": "FP32 group partial",
        "timing_scope": "prepared forward",
        "gpu": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties().gcnArchName,
        "capacities": pr.get_device_capabilities(0),
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "checkpoint_scale_shift": 5 if args.exact_control else 0,
        "weights": {},
        "cases": [],
    }
    prior = {}
    if args.shortlist:
        archived = json.loads(args.shortlist.read_text())
        prior = {tuple(case["shape"]): case for case in archived["cases"]}
    for name in args.projection:
        dimensions = PROJECTIONS[name]
        packed, scales, hashes = load_weights(args.weights, name)
        report["weights"][name] = hashes
        if args.exact_control:
            shifted = scales.int() + 5
            if shifted.min().item() < 122 or shifted.max().item() > 133:
                raise ValueError(
                    "The shifted scales must encode every E2M1 value exactly in normal E4M3FN"
                )
            scales = shifted.byte()
        weights = LESSON["repack_mxfp4_weights"](packed, scales)
        pr_weights = pr.prepare_weights(packed, scales)
        grouped_weights = (
            pr.prepare_weights(packed, scales, mode="grouped")
            if args.pr_grouped
            else None
        )
        cols = torch.linspace(0, len(packed) - 1, 64, device=packed.device).long()
        refs = cols, decode_rows(packed[cols], scales[cols])
        for m in args.m:
            report["cases"].append(
                run_case(
                    m,
                    packed,
                    scales,
                    weights,
                    pr_weights,
                    refs,
                    pr,
                    perf,
                    flush,
                    prior.get((m, *dimensions)),
                    args.final_seed,
                    args.rounds,
                    grouped_weights,
                )
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            LESSON["_workspace_for"].cache_clear()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
