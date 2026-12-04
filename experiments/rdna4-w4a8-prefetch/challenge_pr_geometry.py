"""Challenge lesson 13's search winners using the dispatch geometry of FlyDSL PR 1374."""

import argparse
import gzip
import json
import math
import os
import runpy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import torch
from compare_deployed_pr1374 import upstream_benchmark
from prebuild_pr_tuning import Trial, compile_trial, initialize_worker
from tune_candidates import _eligible
from tune_pr_shapes import HERE, LESSON, SHARDS, atomic_json, key, sha256
from verify_pr_deployment import check_full_output, checkpoint_tensor


def geometry(lesson, shape, upstream):
    base = lesson._from_mapping(upstream)
    if upstream["engine"] == "register":
        candidates = [base]
        for stage, unroll in ((16, 8), (32, 4), (64, 4), (128, 2)):
            cfg = replace(base, stage_k=stage, k_unroll=unroll)
            candidates.append(cfg)
            # Independent wave groups retain the PR's block dimensions.
            candidates.append(
                replace(
                    cfg,
                    group_tile_m=cfg.group_tile_m // cfg.waves_per_group_m,
                    group_tile_n=cfg.group_tile_n // cfg.waves_per_group_n,
                    wave_groups_m=cfg.waves_per_group_m,
                    wave_groups_n=cfg.waves_per_group_n,
                    waves_per_group_m=1,
                    waves_per_group_n=1,
                    panel_waves=False,
                )
            )
    else:
        candidates = [
            replace(
                base,
                b_lds_layout="fragment",
                k_unroll=unroll,
                lds_buffers=buffers,
                panel_waves=panels,
            )
            for buffers in (1, 2)
            for unroll in (2, 4)
            for panels in (False, True)
        ]
        candidates += [
            replace(
                base,
                b_lds_layout="fragment",
                k_unroll=2,
                lds_buffers=buffers,
                left_in_registers=False,
            )
            for buffers in (1, 2)
        ]
        if shape[0] >= 128:
            candidates.extend(
                replace(base, b_lds_layout=layout, k_unroll=2, lds_buffers=buffers)
                for layout in ("padding", "padding_swizzle")
                for buffers in (1, 2)
            )
            candidates.extend(
                replace(base, b_lds_layout="fragment", k_unroll=6, lds_buffers=buffers)
                for buffers in (1, 2)
            )
    if shape[1] == 96:
        # Few N blocks are available on GDN B/A. Also test split-K direct
        # schedules and the wide K stage that won at M=1024 and 4096.
        direct = lesson.Config(
            group_tile_m=16,
            group_tile_n=16,
            waves_per_group_n=1,
            right_in_registers=True,
        )
        candidates.extend(
            replace(direct, stage_k=k, split_k=split, k_unroll=2)
            for k in (64, 128, 256)
            for split in (1, 2, 4)
        )
        if shape[0] >= 128:
            candidates.extend(
                lesson.Config(
                    group_tile_m=64,
                    group_tile_n=32,
                    stage_k=256,
                    waves_per_group_m=4,
                    waves_per_group_n=1,
                    split_k=1,
                    b_lds_layout="fragment",
                    traversal_group_m=4,
                    lds_buffers=buffers,
                    k_unroll=u,
                    panel_waves=True,
                )
                for buffers in (1, 2)
                for u in (2, 4)
            )
    m, n, _ = shape
    if m == 1 and n == 5120:
        # Both narrow attention output and MLP down have a single padded M16
        # panel through M=16. Probe launch geometry once, then retest the
        # best schedules on each neighboring shape with its own M-tail mask.
        for width, wn in (
            (16, 1),
            (32, 1),
            (32, 2),
            (48, 1),
            (64, 2),
            (64, 4),
            (96, 2),
            (128, 4),
        ):
            for stage in (32, 64, 128):
                cfg = lesson.Config(
                    group_tile_n=width,
                    stage_k=stage,
                    waves_per_group_n=wn,
                    split_k=1,
                    k_unroll=4,
                    right_in_registers=True,
                )
                candidates.extend(
                    (
                        cfg,
                        replace(cfg, split_k=2),
                        replace(
                            cfg,
                            right_in_registers=False,
                            b_lds_layout="fragment",
                            lds_buffers=2,
                        ),
                    )
                )
    if m == 513:
        # M=513 needs 33 WMMA rows. Non-power-of-two tiles can fit the
        # partial final workgroup with fewer idle rows.
        for tm, wm in ((48, 1), (96, 2), (160, 2), (176, 1), (192, 4), (224, 2)):
            for tn, wn in ((64, 2), (128, 4)):
                for stage in (64, 128):
                    cfg = lesson.Config(
                        group_tile_m=tm,
                        group_tile_n=tn,
                        waves_per_group_m=wm,
                        waves_per_group_n=wn,
                        stage_k=stage,
                        k_unroll=2,
                        split_k=1,
                        b_lds_layout="fragment",
                        panel_waves=True,
                    )
                    candidates.extend((cfg, replace(cfg, lds_buffers=2)))
    return [c for c in dict.fromkeys(candidates) if _eligible(lesson, shape, c)]


def verify_config(lesson, shape, weights, packed, scales, config, seed):
    m, _, k = shape
    device = packed.device
    x = torch.randn(
        m, k, device=device, generator=torch.Generator(device=device).manual_seed(seed)
    ).to(torch.float8_e4m3fn)
    output = lesson.matmul_mxfp4_lanes(x, weights, config=config)
    return {
        "seed": seed,
        "checked_values": output.numel(),
        **check_full_output(x, packed, scales, output),
    }


def historical_pr_rows():
    with gzip.open(HERE / "aiter8835-gfx1201/vector-b-loads.json.gz", "rt") as f:
        report = json.load(f)
    return [row for shard in report["sweeps"]["layout_aware"] for row in shard["cases"]]


def prebuild(args):
    # Use same source file as the live tuner for the compiler's disk cache.
    lesson = SimpleNamespace(**runpy.run_path(str(args.lesson)))
    winners = json.loads((HERE / "aiter8835-gfx1201/winners.json").read_text())
    hashes = {
        w["projection"]: w["identity"]["weights"]["weight_scale"] for w in winners
    }
    work = []
    for row in historical_pr_rows():
        name, shape = row["projection"], tuple(row["shape"])
        for cfg in geometry(lesson, shape, row["pr_config"]):
            work.append(
                Trial(
                    name,
                    shape,
                    key(cfg),
                    args.weights / f"{name}.weight_scale.u8",
                    hashes[name],
                )
            )
    with ProcessPoolExecutor(
        args.prebuild,
        mp_context=get_context("spawn"),
        initializer=initialize_worker,
        initargs=(args.lesson,),
    ) as pool:
        for trial, error in zip(work, pool.map(compile_trial, work)):
            if error:
                print(trial, error, flush=True)
    print(f"Precompiled {len(work)} candidate attempts", flush=True)


def select_shape(
    lesson,
    bench,
    perf,
    shape,
    pr_cfg,
    winner,
    weights,
    packed,
    scales,
    dense,
    cols,
    flush,
    neighbors,
):
    m, n, k = shape
    device = packed.device
    previous = lesson.default_config(*shape, weights.folded, device)
    stock = lesson.Config(**winner["config"])
    finalists = [lesson.Config(**r["config"]) for r in winner["finalists"][:3]]
    leaders = list(dict.fromkeys([previous, stock, *finalists]))
    opposite_depth = [replace(c, lds_buffers=3 - c.lds_buffers) for c in leaders]
    candidates = list(
        dict.fromkeys(
            [
                *leaders,
                *neighbors,
                *(c for c in opposite_depth if _eligible(lesson, shape, c)),
                *geometry(lesson, shape, pr_cfg),
            ]
        )
    )
    ids = {c: str(i) for i, c in enumerate(candidates)}
    report = {
        "shape": shape,
        "pr_config": pr_cfg,
        "candidates": {i: asdict(c) for c, i in ids.items()},
        "previous": ids[previous],
        "stock": ids[stock],
        "rejected": {},
        "screen": [],
        "confirm": [],
    }
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    xs = torch.ones(m, device=device)

    def measure(group, rounds, seed):
        x = torch.randn(
            m,
            k,
            device=device,
            generator=torch.Generator(device=device).manual_seed(seed),
        ).to(torch.float8_e4m3fn)
        expected = (x.float() @ dense.T).bfloat16().float()
        launches = {
            ids[c]: partial(lesson.matmul_mxfp4_lanes, x, weights, out=out, config=c)
            for c in group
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
            rounds,
            seed,
        )
        lesson._workspace_for.cache_clear()
        return {"seed": seed, "us": samples}

    # The stock winner anchors every screen batch to account for drift.
    other = [c for c in candidates if c != stock]
    relative = {stock: 1.0}

    def screen(group, seed):
        sample = measure(group, 7, seed)
        report["screen"].append(sample)
        scores = {c: bench["score"](sample["us"][ids[c]]) for c in group}
        relative.update({c: s / scores[stock] for c, s in scores.items()})

    for start in range(0, len(other), 3):
        group = [stock, *other[start : start + 3]]
        seed = 84119 + m + start
        try:
            screen(group, seed)
        except AssertionError:
            lesson._workspace_for.cache_clear()
            for challenger in group[1:]:
                try:
                    screen([stock, challenger], seed)
                except AssertionError as error:
                    lesson._workspace_for.cache_clear()
                    measure([stock], 1, seed)
                    if challenger == previous:
                        raise
                    report["rejected"][ids[challenger]] = str(error)
    top = sorted(relative, key=relative.__getitem__)[:2]
    group = list(dict.fromkeys([previous, stock, *top]))
    for seed in (64109 + m, 95947 + m):
        report["confirm"].append(measure(group, 17, seed))
    by_seed = [
        {c: bench["score"](s["us"][ids[c]]) for c in group} for s in report["confirm"]
    ]

    def ratio(c):
        return math.prod(row[c] / row[previous] for row in by_seed) ** 0.5

    # Preserve the previous dispatcher inside a 1% band or on a seed reversal.
    eligible = [
        c
        for c in group
        if all(row[c] < row[previous] for row in by_seed) and ratio(c) < 0.99
    ]
    for chosen in [*sorted(eligible, key=ratio), previous]:
        try:
            report["verification"] = verify_config(
                lesson, shape, weights, packed, scales, chosen, 40111 + m
            )
            break
        except AssertionError as error:
            if chosen == previous:
                raise
            report["rejected"][ids[chosen]] = str(error)
        finally:
            lesson._workspace_for.cache_clear()
    report["selected"] = ids[chosen]
    return report


@torch.inference_mode()
def select(args):
    bench, head, pr, perf = upstream_benchmark(args.flydsl_src)
    lesson = SimpleNamespace(**runpy.run_path(str(args.lesson)))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", 0)
    if torch.cuda.device_count() != 1 or "R9700" not in torch.cuda.get_device_name(
        device
    ):
        raise ValueError("Select one R9700 through HIP_VISIBLE_DEVICES")
    caps = pr.get_device_capabilities(0)
    flush = torch.ones(256 * 1024**2, device=device, dtype=torch.uint8)
    reference_sha = sha256(args.lesson)
    for name in SHARDS[args.shard]:
        dirs = sorted(
            (args.run_dir / name).glob("*/winner.json"),
            key=lambda p: int(p.parent.name),
        )
        expected_count = 16 if name.startswith("mlp_") else 14
        if len(dirs) != expected_count:
            raise ValueError(f"Incomplete search for {name}")
        identity = json.loads(dirs[0].with_name("identity.json").read_text())
        _, n, k = identity["shape"]
        digests = identity["weights"]
        packed, scales = [
            checkpoint_tensor(
                args.weights, name, kind, n, k // divisor, device, digests
            )
            for kind, divisor in (("weight", 2), ("weight_scale", 32))
        ]
        weights = lesson.prepare_lane_weights(packed, scales)
        upstream = pr.prepare_weights(packed, scales)
        cols = torch.linspace(0, n - 1, 64, device=device).long()
        dense = bench["decode_rows"](packed[cols], scales[cols])
        small_m_leaders = []
        for path in dirs:
            winner = json.loads(path.read_text())
            shape = tuple(winner["shape"])
            m = shape[0]
            dest = args.run_dir / "pr-geometry" / name / f"{m}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            identity = json.loads(path.with_name("identity.json").read_text())
            if (
                winner.get("confirmation_phase") != "challenge-confirm"
                or identity["source_sha256"] != reference_sha
            ):
                raise ValueError(f"Search or source mismatch at {path}")
            stamp = {
                "pr": head,
                "winner": sha256(path),
                "lesson": reference_sha,
                "script": sha256(Path(__file__)),
                "weights": digests,
            }
            if dest.exists() and json.loads(dest.read_text())["stamp"] == stamp:
                saved = json.loads(dest.read_text())
                if m <= 16:
                    small_m_leaders.append(
                        lesson.Config(**saved["candidates"][saved["selected"]])
                    )
                continue
            pr_cfg = pr.choose_config(*shape, upstream.mode, **caps)
            report = select_shape(
                lesson,
                bench,
                perf,
                shape,
                pr_cfg,
                winner,
                weights,
                packed,
                scales,
                dense,
                cols,
                flush,
                small_m_leaders if m <= 16 else [],
            )
            if m <= 16:
                small_m_leaders.append(
                    lesson.Config(**report["candidates"][report["selected"]])
                )
            report.update(
                projection=name,
                stamp=stamp,
                physical_gpu=os.environ["HIP_VISIBLE_DEVICES"],
            )
            atomic_json(dest, report)
            print(name, m, "selected", report["selected"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lesson",
        type=Path,
        default=LESSON.parents[1] / "13-double-buffered-lds/solution.py",
    )
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument(
        "--prebuild",
        type=int,
        help="Only compile the W4A8 geometric seeds on this many CPU workers.",
    )
    parser.add_argument("--shard", type=int, choices=(0, 1))
    parser.add_argument("--flydsl-src", type=Path)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.prebuild:
        prebuild(args)
    elif args.run_dir and args.flydsl_src and args.shard is not None:
        select(args)
    else:
        parser.error("Selection requires --run-dir, --flydsl-src and --shard.")
