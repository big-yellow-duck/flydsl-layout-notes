"""Screen schedules, then compare prepared forwards on fresh activations."""

import argparse
import json
import runpy
import statistics
import subprocess
import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import torch
from solution import default_config, matmul_mxfp4_lanes, prepare_lane_weights

ROOT = Path(__file__).resolve().parent
bench = runpy.run_path(str(ROOT.parent / "06-repacked-weights/compare_pr1374.py"))


def candidates(config):
    """Screen both B placements and the staging layouts at the saved geometry."""
    choices = [config, replace(config, right_in_registers=True)]
    for layout in ("padding", "fragment"):
        for panel_waves in (False, True):
            choices.append(
                replace(
                    config,
                    right_in_registers=False,
                    b_lds_layout=layout,
                    panel_waves=panel_waves,
                )
            )
    return list(dict.fromkeys(choices))


def fixture(seed, m, k, dense):
    x = torch.randn(
        (m, k),
        device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).to(torch.float8_e4m3fn)
    return x, (x.float() @ dense.T).bfloat16().float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flydsl-src", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--m", nargs="+", type=int, default=[1, 16, 64, 256, 1024])
    parser.add_argument(
        "--projection",
        choices=bench["PROJECTIONS"],
        nargs="+",
        default=list(bench["PROJECTIONS"]),
    )
    parser.add_argument(
        "--verify-defaults",
        action="store_true",
        help="Measure both lessons and the PR with saved schedules on a fresh activation seed",
    )
    parser.add_argument(
        "--pr-ablation",
        action="store_true",
        help="Compare upstream nibble layouts and scale modes at the same launch geometry",
    )
    args = parser.parse_args()
    src = args.flydsl_src.resolve()
    head = subprocess.check_output(
        ["git", "-C", str(src), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != bench["PR_HEAD"]:
        parser.error("use the pinned FlyDSL PR 1374 checkout")
    sys.path.insert(0, str(src))
    from kernels.gemm import rdna4_mxfp4 as pr

    perf = runpy.run_path(str(src / "tests/perf/bench_rdna4_mxfp4.py"))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    flush = torch.ones(256 * 1024**2, device="cuda", dtype=torch.uint8)
    caps = pr.get_device_capabilities(0)
    report = {
        "pr_head": head,
        "gpu": torch.cuda.get_device_name(),
        "timing_scope": "prepared forward",
        "torch": str(torch.__version__),
        "flydsl": bench["version"]("flydsl"),
        "weights": {},
        "cases": [],
    }
    if args.verify_defaults and not args.pr_ablation:
        report.update(seed=2026, rounds=31)
    for name in args.projection:
        n, k = bench["PROJECTIONS"][name]
        packed, scales, hashes = bench["load_weights"](args.weights, name)
        report["weights"][name] = hashes
        weights = prepare_lane_weights(packed, scales)
        pr_weights = pr.prepare_weights(packed, scales)
        if args.pr_ablation:
            linear = pr.prepare_weights(
                packed, scales, mode="e5m2", nibble_layout="linear"
            )
            group_scales = pr.prepare_weights(packed, scales, mode="grouped")
        if args.verify_defaults:
            grouped = bench["LESSON"]["repack_mxfp4_weights"](packed, scales)
        cols = torch.linspace(0, n - 1, 64, device="cuda").long()
        dense = bench["decode_rows"](packed[cols], scales[cols])
        for m in args.m:
            seed = pr.choose_config(m, n, k, pr_weights.mode, **caps)
            xs = torch.ones(m, device="cuda")
            out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")

            if args.pr_ablation:
                x, expected = fixture(1374, m, k, dense)
                modes = {"fold_split": pr_weights, "fold_linear": linear}
                if seed["engine"] == "register":
                    modes["group_split"] = group_scales
                launches = {
                    label: partial(pr.gemm, x, w, xs, config=seed, out=out)
                    for label, w in modes.items()
                }
                samples = bench["paired"](
                    launches,
                    dict.fromkeys(launches, expected),
                    x,
                    cols,
                    out,
                    flush,
                    xs,
                    perf,
                    31,
                    1374,
                )
                report["cases"].append(
                    {"shape": [m, n, k], "pr_config": seed, "final_us": samples}
                )
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                continue
            if args.verify_defaults:
                x, expected = fixture(2026, m, k, dense)
                launches = {
                    "word_major": partial(
                        bench["LESSON"]["matmul_mxfp4_repacked"], x, grouped, out=out
                    ),
                    "lane": partial(matmul_mxfp4_lanes, x, weights, out=out),
                    "pr": partial(pr.gemm, x, pr_weights, xs, out=out),
                }
                final = bench["paired"](
                    launches,
                    dict.fromkeys(launches, expected),
                    x,
                    cols,
                    out,
                    flush,
                    xs,
                    perf,
                    31,
                    2026,
                )
                outputs = {name: fn().clone() for name, fn in launches.items()}
                errors = {}
                for label in ("word_major", "lane"):
                    pair_errors = bench["full_output_errors"](
                        x, packed, scales, outputs[label], outputs["pr"]
                    )
                    errors[label] = pair_errors["lesson_vs_checkpoint"]
                    errors["pr"] = pair_errors["pr_vs_checkpoint"]
                report["cases"].append(
                    {
                        "shape": [m, n, k],
                        "config": asdict(
                            default_config(m, n, k, weights.folded, x.device)
                        ),
                        "final_us": final,
                        "full_output_relative_rms": errors,
                        "lane_equals_pr": torch.equal(outputs["lane"], outputs["pr"]),
                    }
                )
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    (m, n, k),
                    {
                        label: round(statistics.median(v["hot"]), 1)
                        for label, v in final.items()
                    },
                    errors,
                    flush=True,
                )
                continue
            configs = candidates(default_config(m, n, k, weights.folded, packed.device))
            x, expected = fixture(42, m, k, dense)
            launches = {
                str(i): partial(matmul_mxfp4_lanes, x, weights, config=c, out=out)
                for i, c in enumerate(configs)
            }
            samples = bench["paired"](
                launches,
                dict.fromkeys(launches, expected),
                x,
                cols,
                out,
                flush,
                xs,
                perf,
                7,
                42,
            )
            winner = min(samples, key=lambda i: bench["score"](samples[i]))
            config = configs[int(winner)]
            x, expected = fixture(1374, m, k, dense)
            launches = {
                "lesson": partial(
                    matmul_mxfp4_lanes, x, weights, config=config, out=out
                ),
                "pr": partial(pr.gemm, x, pr_weights, xs, out=out),
            }
            final = bench["paired"](
                launches,
                dict.fromkeys(launches, expected),
                x,
                cols,
                out,
                flush,
                xs,
                perf,
                31,
                1374,
            )
            errors = bench["full_output_errors"](
                x,
                packed,
                scales,
                matmul_mxfp4_lanes(x, weights, config=config),
                pr.gemm(x, pr_weights, xs),
            )
            report["cases"].append(
                {
                    "shape": [m, n, k],
                    "config": asdict(config),
                    "pr_config": seed,
                    "configs": [asdict(c) for c in configs],
                    "screen_us": samples,
                    "final_us": final,
                    "full_output_relative_rms": errors,
                }
            )
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(
                (m, n, k),
                [
                    (
                        key,
                        round(statistics.median(v["hot"]), 1),
                        round(statistics.median(v["evicted"]), 1),
                    )
                    for key, v in final.items()
                ],
                errors,
                flush=True,
            )


if __name__ == "__main__":
    main()
