"""Tune the checkpoint-native NVFP4 lesson 05 on the fused lesson 04 buckets."""

import argparse
import ctypes
import gzip
import hashlib
import json
import random
import runpy
import statistics
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
from benchmark import NV, decoder, fmt, graph, profiler_control, tuned

LESSON = NV / "05-lds-bank-conflicts"
module = runpy.run_path(str(LESSON / "solution.py"))
Config = module["Config"]
MODES = ("baseline", "padding", "padding_swizzle")
TABLE = LESSON / "tuned-gfx1151.json"
HERE = Path(__file__).resolve().parent
SEEDS = {
    "screen": [853],
    "refine": [857],
    "select": [859, 863],
    "verify": [877, 881],
    "match": [887, 907],
}


def key(shape):
    return ",".join(map(str, shape))


def geometries(m, old):
    # (tile M, tile N, stage K, waves M, waves N, K splits, A in registers)
    if m <= 16:
        rows = [
            (16, 64, 64, 1, 2, 4, True),
            (16, 128, 32, 1, 4, 4, True),
            (16, 128, 64, 1, 2, 2, True),
            (16, 128, 64, 1, 4, 4, True),
            (16, 128, 128, 1, 4, 2, True),
            (16, 256, 32, 1, 4, 4, True),
            (16, 256, 64, 1, 4, 2, True),
            (16, 128, 32, 1, 2, 2, True),
        ]
    elif m <= 64:
        rows = [
            (m, 64, 32, 2, 1, 2, True),
            (m, 64, 32, 2, 1, 4, True),
            (m, 128, 32, 1, 4, 2, True),
            (m, 128, 64, 1, 4, 2, True),
            (m, 128, 64, 1, 4, 2, False),
            (m, 128, 64, 2, 2, 2, False),
            (m, 128, 32, 2, 2, 4, False),
            (m, 128, 64, 1, 4, 1, False),
            (m, 64, 64, 1, 2, 2, False),
            (m, 128, 128, 1, 4, 2, False),
            (32, 128, 64, 1, 4, 4, True),
            (64, 128, 32, 2, 4, 2, True),
        ]
    else:
        bm = min(m, 256)
        rows = [
            (128, 128, 64, 1, 4, 1, False),
            (128, 128, 32, 2, 4, 1, False),
            (128, 128, 64, 2, 2, 1, False),
            (128, 128, 64, 2, 4, 2, False),
            (bm, 128, 32, 2, 4, 1, False),
            (bm, 128, 64, 2, 4, 1, False),
            (bm, 64, 64, 4, 2, 1, False),
            (bm, 64, 64, 2, 2, 1, False),
            (128, 256, 32, 2, 4, 1, False),
            (64, 128, 64, 1, 4, 2, True),
            (128, 64, 64, 2, 2, 1, True),
        ]
    yield old
    for bm, bn, bk, wm, wn, split, areg in rows:
        yield replace(
            old,
            group_tile_m=bm,
            group_tile_n=bn,
            stage_k=bk,
            waves_per_group_m=wm,
            waves_per_group_n=wn,
            split_k=split,
            left_in_registers=areg,
            k_unroll=2 if m <= 64 else 1,
        )


def ranked(result):
    return sorted(result, key=lambda name: result[name]["ratio"])


def choices(phase, case, shape, old):
    m, _, _ = shape
    if phase == "screen":
        return {
            replace(cfg, b_lds_mode=mode)
            for cfg in geometries(m, old)
            for mode in MODES
        }
    coarse = case["screen"]
    if phase == "refine":
        # Refine two distinct geometries, even if their layouts are near-tied.
        best, seen = [], set()
        for name in ranked(coarse):
            cfg = Config(**coarse[name]["config"])
            geometry = replace(cfg, b_lds_mode="baseline")
            if geometry not in seen:
                best.append(cfg)
                seen.add(geometry)
            if len(best) == 2:
                break
        result = {old}
        for cfg in best:
            result.update(replace(cfg, split_k=s) for s in (1, 2, 4))
            result.update(replace(cfg, k_unroll=u) for u in (1, 2, 4))
            result.update(replace(cfg, b_lds_mode=mode) for mode in MODES)
            result.update(replace(cfg, stage_k=depth) for depth in (16, 32, 64, 128))
            result.update(replace(cfg, group_tile_n=width) for width in (64, 128, 256))
            result.add(
                replace(
                    cfg,
                    waves_per_group_m=cfg.waves_per_group_n,
                    waves_per_group_n=cfg.waves_per_group_m,
                )
            )
            result.add(replace(cfg, left_in_registers=not cfg.left_in_registers))
            result.add(replace(cfg, right_cache_modifier=0))
            if m > cfg.group_tile_m:
                result.add(replace(cfg, traversal_group_m=4))
        return result
    result = {old, replace(old, b_lds_mode="baseline")}
    for phase_name in ("screen", "refine"):
        phase_results = case[phase_name]
        result.update(
            Config(**phase_results[name]["config"])
            for name in ranked(phase_results)[:4]
        )
    return result


def write_report(path, report):
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump(report, stream, separators=(",", ":"))
    tmp.replace(path)


def profile(checkpoint, report, projection_filter, row_filter):
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    profiler_control(roctx, False)
    for projection in ("down", "gate"):
        if projection_filter and projection != projection_filter:
            continue
        w, scales, divisor = fmt["checkpoint_inputs"](
            checkpoint, f"model.language_model.layers.0.mlp.{projection}_proj"
        )
        n, half_k = w.shape
        k = 2 * half_k
        for m in row_filter or (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
            if tuned["select_config"]((m, n, k)) is None:
                continue
            torch.manual_seed(877 + m)
            a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            out = torch.empty((m, n), device="cuda", dtype=a.dtype)
            args = (a, w, scales, divisor)
            kwargs = {"out": out, "scale_is_divisor": True}
            previous = Config(
                **report["previous"][key((16 if 1 < m < 16 else m, n, k))]
            )
            forward = partial(module["matmul_nvfp4_padded_lds"], *args, **kwargs)
            launches = {
                "04": partial(tuned["matmul_nvfp4_tiled"], *args, **kwargs),
                "previous": partial(forward, config=previous),
                "installed": forward,
            }
            for name, launch in launches.items():
                print("profile", projection, m, name, flush=True)
                launch()
                torch.cuda.synchronize()
                profiler_control(roctx, True)
                try:
                    for repeat in range(3):
                        roctx.roctxRangePushA(
                            f"{projection}_m{m}_{name}_r{repeat}".encode()
                        )
                        try:
                            launch()
                            torch.cuda.synchronize()
                        finally:
                            roctx.roctxRangePop()
                finally:
                    profiler_control(roctx, False)


def run(args):
    path = args.results
    if path.exists():
        with gzip.open(path, "rt") as stream:
            report = json.load(stream)
    else:
        report = {
            "previous": json.loads(args.initial_configs.read_text()),
            "cases": {},
            "gpu": torch.cuda.get_device_properties(0).gcnArchName,
        }
    if report["gpu"] != torch.cuda.get_device_properties(0).gcnArchName:
        raise ValueError("The current GPU architecture differs from the search archive")
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if report.setdefault("checkpoint_sha256", digest) != digest:
        raise ValueError("The checkpoint differs from the search archive")
    report["seeds"] = SEEDS
    report["versions"] = {
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
    }
    if args.phase == "install":
        entries = {}
        for shape_key in report["previous"]:
            options = report["cases"][shape_key]["select"]
            incumbent = Config(**report["previous"][shape_key]).name
            winner = incumbent
            for candidate in ranked(options):
                paired = [
                    statistics.median(
                        a / b for a, b in zip(test[0], old[0], strict=True)
                    )
                    for test, old in zip(
                        options[candidate]["rounds"],
                        options[incumbent]["rounds"],
                        strict=True,
                    )
                ]
                if max(paired) < 1 and statistics.geometric_mean(paired) < 0.99:
                    winner = candidate
                    break
            entries[shape_key] = options[winner]["config"]
        tmp = TABLE.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, indent=2) + "\n")
        tmp.replace(TABLE)
        if report.get("selected") != entries:
            for case in report["cases"].values():
                case.pop("verify", None)
                case.pop("match", None)
        report["selected"] = entries
        write_report(path, report)
        return
    if args.phase in ("verify", "match", "profile") and report.get(
        "selected"
    ) != json.loads(TABLE.read_text()):
        raise ValueError("Verify the installed selection from this search archive")
    if args.phase == "profile":
        profile(args.checkpoint, report, args.projection, args.rows)
        return
    for projection in ("down", "gate"):
        w, s, divisor = fmt["checkpoint_inputs"](
            args.checkpoint, f"model.language_model.layers.0.mlp.{projection}_proj"
        )
        n, half = w.shape
        k = 2 * half
        dense = fmt["reference"](vars(decoder), w, s, divisor, k, True)
        batch_rows = (
            (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
            if args.phase == "verify"
            else (32, 64, 1, 16, 128, 256, 512)
        )
        for m in batch_rows:
            shape = (m, n, k)
            if tuned["select_config"](shape) is None:
                continue
            case = report["cases"].setdefault(key(shape), {})
            if args.phase in case:
                continue
            old = Config(**report["previous"][key((16 if 1 < m < 16 else m, n, k))])
            options = (
                []
                if args.phase in ("verify", "match")
                else choices(args.phase, case, shape, old)
            )
            faces = {}
            for cfg in sorted(options, key=lambda x: x.name):
                try:
                    module["validate_config"](cfg, shape)
                except ValueError:
                    continue
                faces[cfg.name] = cfg
            rows = {}
            for seed in SEEDS[args.phase]:
                torch.manual_seed(seed + m)
                a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                expected = torch.mm(a, dense.T)
                store = torch.full((m * n + 16,), -99, device="cuda", dtype=a.dtype)
                out, guard = store[:-16].view(m, n), store[-16:]
                kwargs = {"out": out, "scale_is_divisor": True}
                fwd = partial(
                    module["matmul_nvfp4_padded_lds"], a, w, s, divisor, **kwargs
                )
                controls = {
                    "04": partial(
                        tuned["matmul_nvfp4_tiled"], a, w, s, divisor, **kwargs
                    )
                }
                launches = {
                    name: partial(fwd, config=cfg) for name, cfg in faces.items()
                }
                if args.phase == "verify":
                    launches = {"previous": partial(fwd, config=old), "installed": fwd}
                elif args.phase == "match":
                    installed = module["default_config"](shape)
                    geometry = asdict(installed)
                    geometry.pop("b_lds_mode")
                    fused = tuned["_fused"]
                    matched = fused.Config(**geometry, right_in_registers=False)
                    launches = {
                        "04_matched": partial(
                            fused.matmul_nvfp4_w4a16,
                            a,
                            w,
                            s,
                            divisor,
                            config=matched,
                            **kwargs,
                        ),
                        "05_baseline": partial(
                            fwd, config=replace(installed, b_lds_mode="baseline")
                        ),
                        "installed": fwd,
                    }
                names = list(launches)
                random.Random(seed + m).shuffle(names)
                batch_size = 6 if args.phase in ("screen", "refine") else len(names)
                for start in range(0, len(names), batch_size):
                    group = names[start : start + batch_size]
                    events, graphs = {}, {}
                    for name, launch in (
                        controls | {k: launches[k] for k in group}
                    ).items():
                        events[name] = graph["graph_timing_events"]()
                        graphs[name] = graph["capture"](
                            launch,
                            partial(w.bitwise_xor_, 0x88),
                            out,
                            guard,
                            expected,
                            1,
                            events=events[name],
                        )
                    if args.phase in ("select", "verify", "match"):
                        for _ in range(8):
                            for replay in graphs.values():
                                replay.replay()
                        torch.cuda.synchronize()
                    batches, replays = (
                        (3, 2)
                        if args.phase in ("screen", "refine")
                        else (11, 5)
                        if args.phase in ("verify", "match")
                        else (7, 4)
                    )
                    _, samples, _ = graph["measure"](
                        graphs, 1, batches, replays, seed + m + start, events=events
                    )
                    for name in group:
                        item = rows.setdefault(name, {"rounds": []})
                        if name in faces:
                            item["config"] = asdict(faces[name])
                        item["rounds"].append([samples[name], samples["04"]])
                    del graphs, events
            for item in rows.values():
                item["ratio"] = statistics.geometric_mean(
                    statistics.median(
                        a / b for a, b in zip(candidate, base, strict=True)
                    )
                    for candidate, base in item["rounds"]
                )
            case[args.phase] = rows
            write_report(path, report)
            winner = ranked(rows)[0]
            print(
                args.phase,
                projection,
                m,
                len(rows),
                winner,
                round(rows[winner]["ratio"], 3),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=[*SEEDS, "install", "profile"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--results", type=Path, default=HERE / "lesson05-retune.json.gz"
    )
    parser.add_argument("--initial-configs", type=Path, default=TABLE)
    parser.add_argument(
        "--projection", choices=("down", "gate"), help="Profile one projection"
    )
    parser.add_argument(
        "--rows", type=int, nargs="+", help="Profile selected row counts"
    )
    args = parser.parse_args()
    if args.phase != "profile" and (args.rows or args.projection):
        parser.error("--rows and --projection apply to profiling")
    with torch.inference_mode():
        run(args)
