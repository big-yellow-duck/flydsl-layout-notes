"""Compare both public W4A8 dispatchers with prepared checkpoint weights on one R9700."""

import argparse
import json
import os
import runpy
import subprocess
import sys
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from tune_pr_shapes import HERE, LESSON, PROJECTIONS, SHARDS, atomic_json, sha256
from verify_pr_deployment import check_full_output, checkpoint_tensor


def upstream_benchmark(src):
    bench = runpy.run_path(
        str(LESSON.parents[1] / "06-repacked-weights/compare_pr1374.py")
    )
    head = subprocess.check_output(
        ["git", "-C", str(src), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != bench["PR_HEAD"]:
        raise ValueError("Use FlyDSL PR 1374 at " + bench["PR_HEAD"])
    sys.path.insert(0, str(src.resolve()))
    from kernels.gemm import rdna4_mxfp4 as pr

    perf = runpy.run_path(str(src / "tests/perf/bench_rdna4_mxfp4.py"))
    return bench, head, pr, perf


def map_pr_config(lesson, upstream, shape):
    """Use the PR's selected geometry, operand placement and stage count."""
    config = lesson["_from_mapping"](upstream)
    if upstream["engine"] == "hybrid":
        # Upstream's fragment LDS pads both half-waves and its two-slot
        # steady-state loop advances two K tiles per iteration.
        stages = upstream["stages"]
        config = replace(
            config, b_lds_layout="fragment", lds_buffers=stages, k_unroll=stages
        )
    else:
        groups = shape[2] // 32
        unroll = max(d for d in range(1, config.k_unroll + 1) if groups % d == 0)
        config = replace(config, k_unroll=unroll)
    return lesson["validate_config"](config, shape)


@torch.inference_mode()
def compare(args):
    bench, head, pr, perf = upstream_benchmark(args.flydsl_src)
    lesson = runpy.run_path(str(args.lesson))
    baseline = (
        runpy.run_path(str(args.baseline_lesson)) if args.baseline_lesson else None
    )
    prior = runpy.run_path(str(args.prior_lesson)) if args.prior_lesson else None
    winners = json.loads(args.winners.read_text())
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", 0)
    if torch.cuda.device_count() != 1 or "R9700" not in torch.cuda.get_device_name(
        device
    ):
        raise ValueError("Select one R9700 with HIP_VISIBLE_DEVICES")
    caps = pr.get_device_capabilities(0)
    flush = torch.ones(256 * 1024**2, dtype=torch.uint8, device=device)
    report = {
        "pr_head": head,
        "gpu": torch.cuda.get_device_name(device),
        "physical_gpu": os.environ["HIP_VISIBLE_DEVICES"],
        "rounds": args.rounds,
        "lesson_sha256": sha256(args.lesson),
        "prior_sha256": sha256(args.prior_lesson) if prior else None,
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "weights": {},
        "cases": [],
    }
    for name in SHARDS[args.shard]:
        n, k = PROJECTIONS[name]
        rows = [r for r in winners if r["projection"] == name]
        if not rows:
            continue
        digests = rows[0]["identity"]["weights"]
        packed = checkpoint_tensor(
            args.weights, name, "weight", n, k // 2, device, digests
        )
        scales = checkpoint_tensor(
            args.weights, name, "weight_scale", n, k // 32, device, digests
        )
        folded = lesson["prepare_lane_weights"](packed, scales)
        baseline_weights = (
            baseline["prepare_lane_weights"](packed, scales) if baseline else None
        )
        prior_weights = prior["prepare_lane_weights"](packed, scales) if prior else None
        upstream = pr.prepare_weights(packed, scales)
        report["weights"][name] = digests
        cols = torch.linspace(0, n - 1, 64, device=device).long()
        dense = bench["decode_rows"](packed[cols], scales[cols])
        for row in rows:
            m = row["shape"][0]
            seed = args.seed + m
            x = torch.randn(
                (m, k),
                device=device,
                generator=torch.Generator(device=device).manual_seed(seed),
            ).to(torch.float8_e4m3fn)
            xs = torch.ones(m, device=device)
            out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
            expected = (x.float() @ dense.T).bfloat16().float()
            launches = {
                "lesson": partial(lesson["matmul_mxfp4_lanes"], x, folded, out=out),
                "pr": partial(pr.gemm, x, upstream, xs, out=out),
            }
            if baseline:
                launches["scalar"] = partial(
                    baseline["matmul_mxfp4_lanes"], x, baseline_weights, out=out
                )
            if prior:
                launches["prior"] = partial(
                    prior["matmul_mxfp4_lanes"], x, prior_weights, out=out
                )
            config = asdict(lesson["default_config"](m, n, k, folded.folded, device))
            if baseline and config != asdict(
                baseline["default_config"](m, n, k, baseline_weights.folded, device)
            ):
                raise ValueError(
                    "The scalar baseline must use the same tile configuration"
                )
            if config != row["config"]:
                raise ValueError(f"Deployed schedule differs at {row['shape']}")
            pr_config = pr.choose_config(m, n, k, upstream.mode, **caps)
            mapped_result = {}
            if args.pr_config:
                mapped = map_pr_config(lesson, pr_config, row["shape"])
                launches["lesson_pr_config"] = partial(
                    lesson["matmul_mxfp4_lanes"], x, folded, out=out, config=mapped
                )
                out.fill_(float("nan"))
                mapped_result = {
                    "mapped_config": asdict(mapped),
                    "mapped_accuracy": check_full_output(
                        x, packed, scales, launches["lesson_pr_config"]()
                    ),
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
                report["rounds"],
                seed,
            )
            out.fill_(float("nan"))
            first = launches["lesson"]().clone()
            out.fill_(float("nan"))
            second = launches["pr"]()
            errors = bench["full_output_errors"](x, packed, scales, first, second)
            if baseline:
                out.fill_(float("nan"))
                if not torch.equal(first, launches["scalar"]()):
                    raise AssertionError(
                        f"Vector and scalar BF16 outputs differ at {row['shape']}"
                    )
                baseline["_workspace_for"].cache_clear()
            if prior:
                prior["_workspace_for"].cache_clear()
            report["cases"].append(
                {
                    "projection": name,
                    "shape": row["shape"],
                    "seed": seed,
                    "mode": upstream.mode,
                    "pr_config": pr_config,
                    "lesson_config": config,
                    **mapped_result,
                    "us": samples,
                    "relative_rms": errors,
                }
            )
            atomic_json(args.output, report)
            print(name, m, pr_config["engine"], flush=True)
            lesson["_workspace_for"].cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flydsl-src", required=True, type=Path)
    parser.add_argument(
        "--baseline-lesson",
        type=Path,
        help="Also compare the earlier scalar-load lesson at identical configs and check the full BF16 outputs for equality.",
    )
    parser.add_argument("--lesson", type=Path, default=LESSON)
    parser.add_argument(
        "--winners", type=Path, default=HERE / "aiter8835-gfx1201/winners.json"
    )
    parser.add_argument(
        "--prior-lesson",
        type=Path,
        help="Compare the previous public selector on the same rounds.",
    )
    parser.add_argument(
        "--pr-config",
        action="store_true",
        help="Also run the lesson kernel at the upstream dispatcher's mapped configuration.",
    )
    parser.add_argument("--seed", type=int, default=73691)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output", type=Path, required=True)
    compare(parser.parse_args())
