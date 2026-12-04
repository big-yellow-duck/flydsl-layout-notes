"""Refine K-stage depth for the small-M projections with 5120 output channels."""

import argparse
import json
import math
import runpy
import statistics
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from challenge_pr_geometry import verify_config
from compare_deployed_pr1374 import upstream_benchmark
from tune_candidates import _eligible
from tune_pr_shapes import LESSON, PROJECTIONS, atomic_json, sha256
from verify_pr_deployment import checkpoint_tensor


def schedules(lesson, shape):
    for stage in (96, 192, 256, 384):
        # Keep N16/N32 narrow while increasing K per prefetch. The wider stage
        # amortizes the loop and publication barrier on the one-wave LDS path.
        for width, groups in ((16, 1), (16, 2), (16, 4), (32, 1), (32, 2)):
            cfg = lesson.Config(
                group_tile_n=width,
                waves_per_group_n=1,
                wave_groups_n=groups,
                stage_k=stage,
                k_unroll=2,
                split_k=1,
                b_lds_layout="fragment",
            )
            for c in (
                cfg,
                replace(cfg, lds_buffers=2),
                replace(cfg, right_in_registers=True),
                replace(cfg, b_lds_layout="padding", right_cache_modifier=4),
                replace(cfg, k_unroll=4, split_k=2),
            ):
                if _eligible(lesson, shape, c):
                    yield c


def refine_depth(lesson, shape, previous):
    candidates = []
    for stage in (160, 256, 320, 384, 512, 640):
        for groups in (1, 2, 4, 8):
            c = replace(
                previous,
                stage_k=stage,
                group_tile_n=16,
                waves_per_group_n=1,
                wave_groups_n=groups,
                split_k=1,
                right_in_registers=False,
                b_lds_layout="fragment",
                lds_buffers=1,
            )
            candidates.extend(
                (
                    c,
                    replace(c, k_unroll=1, right_cache_modifier=4),
                    replace(c, k_unroll=4, left_cache_modifier=2),
                    replace(
                        c,
                        b_lds_layout="padding",
                        right_cache_modifier=4,
                        left_cache_modifier=4,
                    ),
                )
            )
    return [c for c in dict.fromkeys(candidates) if _eligible(lesson, shape, c)]


def measure_shape(
    lesson,
    bench,
    perf,
    shape,
    packed,
    scales,
    weights,
    cols,
    dense,
    flush,
    original,
    alternatives,
    seed_offset=0,
):
    m, n, k = shape
    device = packed.device
    configs = list(dict.fromkeys([original, *alternatives]))
    ids = {c: str(i) for i, c in enumerate(configs)}
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    xs = torch.ones(m, device=device)
    report = {
        "shape": shape,
        "prior": "0",
        "candidates": {i: asdict(c) for c, i in ids.items()},
        "screen": [],
        "confirm": [],
        "rejected": {},
    }

    def measure(group, seed, rounds):
        x = torch.randn(
            (m, k),
            device=device,
            generator=torch.Generator(device=device).manual_seed(seed),
        ).to(torch.float8_e4m3fn)
        ref = (x.float() @ dense.T).bfloat16().float()
        calls = {
            ids[c]: partial(lesson.matmul_mxfp4_lanes, x, weights, out=out, config=c)
            for c in group
        }
        try:
            us = bench["paired"](
                calls,
                dict.fromkeys(calls, ref),
                x,
                cols,
                out,
                flush,
                xs,
                perf,
                rounds,
                seed,
            )
            return {"seed": seed, "us": us}
        finally:
            lesson._workspace_for.cache_clear()

    ratios = {original: 1.0}

    def screen(group, seed):
        sample = measure(group, seed, 7)
        report["screen"].append(sample)
        base = bench["score"](sample["us"]["0"])
        ratios.update({c: bench["score"](sample["us"][ids[c]]) / base for c in group})

    for start in range(1, len(configs), 5):
        group = [original, *configs[start : start + 5]]
        try:
            screen(group, 185119 + seed_offset + m + start)
        except AssertionError:
            for c in group[1:]:
                try:
                    screen([original, c], 185119 + seed_offset + m + start)
                except AssertionError as e:
                    measure([original], 185119 + seed_offset + m + start, 1)
                    report["rejected"][ids[c]] = str(e)
    top = sorted(ratios, key=ratios.__getitem__)[:3]
    finalists = list(dict.fromkeys([original, *top]))
    for seed in (231031 + seed_offset + m, 245057 + seed_offset + m):
        report["confirm"].append(measure(finalists, seed, 21))

    def ratio(c):
        return [
            bench["score"](s["us"][ids[c]]) / bench["score"](s["us"]["0"])
            for s in report["confirm"]
        ]

    acceptable = [
        c
        for c in finalists
        if max(ratio(c)) < 1 and statistics.geometric_mean(ratio(c)) < 0.99
    ]
    for best in [*sorted(acceptable, key=lambda c: math.prod(ratio(c))), original]:
        try:
            report["verification"] = verify_config(
                lesson, shape, weights, packed, scales, best, 263077 + seed_offset + m
            )
        except AssertionError as e:
            if best == original:
                raise
            report["rejected"][ids[best]] = str(e)
        else:
            break
    report["selected"] = ids[best]
    report["shortlist"] = [ids[c] for c in top if ids[c] not in report["rejected"]]
    return report


@torch.inference_mode()
def main(args):
    bench, head, _, perf = upstream_benchmark(args.flydsl_src)
    lesson = SimpleNamespace(**runpy.run_path(str(args.lesson)))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", 0)
    if torch.cuda.device_count() != 1 or "R9700" not in torch.cuda.get_device_name(
        device
    ):
        raise ValueError("Select one R9700")
    name = args.projection
    n, k = PROJECTIONS[name]
    meta = json.loads((args.run_dir / name / "1/identity.json").read_text())
    if meta["source_sha256"] != sha256(args.lesson):
        raise ValueError("Use the pre-tuning kernel source")
    packed, scales = [
        checkpoint_tensor(args.weights, name, kind, n, k // d, device, meta["weights"])
        for kind, d in (("weight", 2), ("weight_scale", 32))
    ]
    weights = lesson.prepare_lane_weights(packed, scales)
    cols = torch.linspace(0, n - 1, 64, device=device).long()
    dense = bench["decode_rows"](packed[cols], scales[cols])
    flush = torch.ones(256 * 1024**2, device=device, dtype=torch.uint8)
    leaders = []
    source_path = args.run_dir / "narrow/attention_out/1.json"
    if n != 5120 and not args.refine_small_m:
        source = json.loads(source_path.read_text())
        leaders = [
            lesson.Config(**source["candidates"][i]) for i in source["shortlist"]
        ]
    batches = (1, 2, 4, 8, 16)
    if args.refine_small_m:
        if n != 5120:
            raise ValueError(
                "The depth refinement targets the two 5120-channel projections"
            )
        representative = 8 if name == "mlp_down" else 16
        batches = (representative, *(m for m in batches if m != representative))
    for m in batches:
        source_dir = "narrow" if args.refine_small_m else "pr-geometry"
        path = args.run_dir / source_dir / name / f"{m}.json"
        initial = json.loads(path.read_text())
        previous = lesson.Config(**initial["candidates"][initial["selected"]])
        shape = (m, n, k)
        candidates = (
            list(schedules(lesson, shape))
            if n == 5120 and m == 1
            else [c for c in leaders if _eligible(lesson, shape, c)]
        )
        if args.refine_small_m:
            candidates = (
                refine_depth(lesson, shape, previous) if m == batches[0] else leaders
            )
        result = measure_shape(
            lesson,
            bench,
            perf,
            shape,
            packed,
            scales,
            weights,
            cols,
            dense,
            flush,
            previous,
            candidates,
            seed_offset=410000 if args.refine_small_m else 0,
        )
        result.update(projection=name, base_report_sha256=sha256(path), pr=head)
        if n != 5120:
            result["transfer_source_sha256"] = sha256(source_path)
        dest = (
            args.run_dir
            / ("depth" if args.refine_small_m else "narrow")
            / name
            / f"{m}.json"
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(dest, result)
        if n == 5120 and m == batches[0]:
            leaders = [
                lesson.Config(**result["candidates"][i]) for i in result["shortlist"]
            ]
        print(name, m, result["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--refine-small-m",
        action="store_true",
        help="Challenge the narrow pass at its worst small-M shape before transferring finalists.",
    )
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--flydsl-src", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument(
        "--projection",
        choices=(
            "mlp_down",
            "attention_out",
            "attention_qkv",
            "gdn_qkvz",
            "mlp_gate_up",
        ),
        required=True,
    )
    p.add_argument(
        "--lesson",
        type=Path,
        default=LESSON.parents[1] / "13-double-buffered-lds/solution.py",
    )
    main(p.parse_args())
