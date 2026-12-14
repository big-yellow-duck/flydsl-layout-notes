"""Tune the lesson 13 W4A8 launcher and checkpoint each trial to CSV."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import runpy
import statistics
import sys
from dataclasses import asdict, fields, replace
from itertools import product
from pathlib import Path

import flydsl
import torch
from flydsl.compiler.diagnostics import DSLCompileError
from flydsl.compiler.external_llvm import ExternalLLVMError

KERNEL_PATH = (
    Path(__file__).resolve().parent.parent / "13-double-buffered-lds/solution.py"
)
kernel = runpy.run_path(str(KERNEL_PATH))
Config = kernel["Config"]
CONFIG_FIELDS = {field.name: field.type for field in fields(Config)}

GEOMETRY = "geometry_strategy"
CACHE = "cache"
TILES = (16, 32, 64, 128, 256)
WAVE_GRIDS = (
    (1, 1),
    (1, 2),
    (2, 1),
    (1, 4),
    (2, 2),
    (4, 1),
    (1, 8),
    (2, 4),
    (4, 2),
    (8, 1),
)
STAGE_K = (16, 32, 64, 128, 256)
SPLIT_K = (1, 2, 4)
K_UNROLL = (1, 2, 4, 8, 16)
B_LAYOUTS = ("baseline", "padding", "padding_swizzle", "fragment")
CACHE_MODIFIERS = (0, 2, 4, 6)
TRAVERSAL_WIDTHS = (1, 2, 4, 8)
SMOKE_SHAPE = (65, 83, 256)
STATUSES = ("ok", "compile_error", "incorrect", "out_of_memory")


def _blocks(shape, config):
    return (
        math.ceil(shape[0] / (config.group_tile_m * config.wave_groups_m)),
        math.ceil(shape[1] / (config.group_tile_n * config.wave_groups_n)),
    )


def _legal_candidates(shape, configs):
    legal = []
    for config in dict.fromkeys(configs):
        try:
            kernel["validate_config"](config, shape)
        except ValueError:
            continue
        stages = math.ceil(shape[2] / config.stage_k)
        per_split = math.ceil(stages / config.split_k)
        if (config.split_k - 1) * per_split >= stages:
            continue
        if config.lds_buffers == 2 and (not config.lds_bytes or per_split == 1):
            continue
        legal.append(config)
    return legal


def _tile_options(extent):
    padded = 1 << (extent - 1).bit_length()
    return tuple(tile for tile in TILES if tile <= max(16, padded))


def _geometry_seeds(shape, incumbent, cu_count):
    """Keep the incumbent and one tile per cooperating or independent wave grid."""
    yield incumbent
    wave_shapes = [(wm, wn, 1, 1) for wm, wn in WAVE_GRIDS]
    wave_shapes.extend((1, 1, gm, gn) for gm, gn in WAVE_GRIDS[1:])
    m, n, k = shape

    def tile_score(config):
        rows, cols = _blocks(shape, config)
        blocks = rows * cols * config.split_k
        covered = rows * cols * config.group_tile_m * config.group_tile_n
        covered *= config.wave_groups
        # Balance occupancy, padded work and per-wave accumulator pressure.
        return (
            max(1, cu_count / blocks) * covered / (m * n),
            abs(config.accumulator_values - 32),
        )

    for wm, wn, gm, gn in wave_shapes:
        configs = []
        for tm, tn in product(_tile_options(m), _tile_options(n)):
            if tm % (16 * wm) or tn % (16 * wn):
                continue
            blocks = math.ceil(m / (tm * gm)) * math.ceil(n / (tn * gn))
            stage_k = min(64, k)
            stages = math.ceil(k / stage_k)
            # Add K splits when the output grid alone undersubscribes the GPU.
            split = next(
                split
                for split in (4, 2, 1)
                if (split - 1) * math.ceil(stages / split) < stages
                and (split == 1 or blocks * (split // 2) < cu_count)
            )
            configs.append(
                Config(
                    group_tile_m=tm,
                    group_tile_n=tn,
                    stage_k=stage_k,
                    waves_per_group_m=wm,
                    waves_per_group_n=wn,
                    wave_groups_m=gm,
                    wave_groups_n=gn,
                    split_k=split,
                    k_unroll=2,
                    right_in_registers=m <= 16,
                )
            )
        legal = _legal_candidates(shape, configs)
        if legal:
            yield min(legal, key=tile_score)


def _strategy_neighbors(config):
    for field, values in (
        ("group_tile_m", TILES),
        ("group_tile_n", TILES),
        ("stage_k", STAGE_K),
        ("split_k", SPLIT_K),
        ("k_unroll", K_UNROLL),
        ("panel_waves", (False, True)),
    ):
        for value in values:
            yield replace(config, **{field: value})
    for left, right in product((True, False), repeat=2):
        layouts = ("padding",) if right else B_LAYOUTS
        for layout, buffers in product(layouts, (1, 2)):
            yield replace(
                config,
                left_in_registers=left,
                right_in_registers=right,
                b_lds_layout=layout,
                lds_buffers=buffers,
            )


def _cache_candidates(shape, finalists, modifiers):
    for config in finalists:
        rows, cols = _blocks(shape, config)
        widths = dict.fromkeys(min(rows, width) for width in TRAVERSAL_WIDTHS)
        if cols == 1:
            widths = (1,)
        for left, right, width in product(modifiers, modifiers, widths):
            yield replace(
                config,
                left_cache_modifier=left,
                right_cache_modifier=right,
                traversal_group_m=width,
            )


def _ranked(configs, history):
    return sorted(
        (cfg for cfg in configs if history.get(cfg) is not None),
        key=history.__getitem__,
    )


def _stages(shape, device, cu_count, args, history):
    # The synthetic scales fit the folded path. Hold cache and traversal fixed.
    incumbent = replace(
        kernel["default_config"](*shape, True, device),
        left_cache_modifier=0,
        right_cache_modifier=0,
        traversal_group_m=1,
    )
    if args.smoke:
        seeds = (
            incumbent,
            replace(incumbent, lds_buffers=2),
            replace(incumbent, split_k=2),
        )
    else:
        seeds = _geometry_seeds(shape, incumbent, cu_count)
    geometry = _legal_candidates(shape, seeds)
    yield GEOMETRY, geometry
    if not args.smoke:
        refinements = _legal_candidates(
            shape,
            (
                cfg
                for seed in _ranked(geometry, history)[:4]
                for cfg in _strategy_neighbors(seed)
            ),
        )
        yield GEOMETRY, refinements
        geometry = list(dict.fromkeys((*geometry, *refinements)))
    finalists = _ranked(geometry, history)[: args.cache_finalists]
    if finalists:
        modifiers = (0, 2) if args.smoke else CACHE_MODIFIERS
        yield CACHE, list(_cache_candidates(shape, finalists, modifiers))


def _sample_axis(extent, generator, device):
    if extent <= 128:
        return torch.arange(extent, device=device)
    evenly_spaced = torch.linspace(0, extent - 1, 96, device=device).long()
    random = torch.randperm(extent, generator=generator, device=device)[:32]
    return torch.cat((evenly_spaced, random)).unique()


def _make_problem(shape, device):
    m, n, k = shape
    generator = torch.Generator(device=device).manual_seed(0)
    a = torch.randn((m, k), generator=generator, device=device).to(torch.float8_e4m3fn)
    packed = torch.randint(
        256, (n, k // 2), dtype=torch.uint8, generator=generator, device=device
    )
    scales = torch.randint(
        120, 129, (n, k // 32), dtype=torch.uint8, generator=generator, device=device
    )
    weights = kernel["prepare_lane_weights"](packed, scales)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=device)

    rows, cols = (_sample_axis(axis, generator, device) for axis in (m, n))
    sampled = packed[cols]
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=device
    )
    codes = torch.stack((sampled & 15, sampled >> 4), dim=-1).flatten(1)
    dense = levels[codes.long()].view(len(cols), k // 32, 32)
    dense *= (scales[cols].float() - 127).exp2().unsqueeze(-1)
    # Float8 indexing is unavailable on some PyTorch builds. Index the bytes.
    a_rows = a.view(torch.uint8)[rows].view(torch.float8_e4m3fn).float()
    expected = (a_rows @ dense.flatten(1).T).bfloat16()
    return a, weights, out, (rows[:, None], cols), expected


def _measure(problem, config, stream, args):
    a, weights, out, sample, expected = problem

    def launch():
        kernel["matmul_mxfp4_lanes"](a, weights, out=out, config=config)

    def check():
        torch.testing.assert_close(out[sample], expected, rtol=0.016, atol=0.03125)

    out[sample] = float("nan")
    launch()
    check()
    graph = torch.cuda.CUDAGraph()
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    with torch.cuda.graph(graph, stream=stream):
        # Prime caches and initialize the graph's split-K workspace before timing.
        launch()
        start.record()
        for _ in range(args.graph_gemms):
            launch()
        end.record()

    out[sample] = float("nan")
    graph.replay()
    check()
    samples = []
    for _ in range(args.repeats):
        graph.replay()
        end.synchronize()
        latency = 1000 * start.elapsed_time(end) / args.graph_gemms
        if not math.isfinite(latency) or latency <= 0:
            raise RuntimeError(f"Invalid HIP event time: {latency}")
        samples.append(latency)
    return statistics.median(samples)


def _trial(problem, config, stream, args):
    try:
        return "ok", _measure(problem, config, stream, args), ""
    except (DSLCompileError, ExternalLLVMError) as error:
        return "compile_error", None, str(error)
    except AssertionError as error:
        return "incorrect", None, str(error)
    except torch.OutOfMemoryError as error:
        return "out_of_memory", None, str(error)
    finally:
        kernel["_workspace_for"].cache_clear()


def _identity(props, args):
    return {
        "gfx": props.gcnArchName,
        "device": props.name,
        "cu_count": str(props.multi_processor_count),
        "torch_version": str(torch.__version__),
        "hip_version": torch.version.hip,
        "flydsl_version": flydsl.__version__,
        "kernel_sha256": hashlib.sha256(KERNEL_PATH.read_bytes()).hexdigest(),
        "tuner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "repeats": str(args.repeats),
        "graph_gemms": str(args.graph_gemms),
    }


def _restore(handle, columns, identity, history):
    """Read flushed rows and remove a partial final line left by an interruption."""
    handle.seek(0)
    line_number = 0
    while True:
        offset = handle.tell()
        line = handle.readline()
        if not line:
            break
        if not line.endswith("\n"):
            handle.seek(offset)
            handle.truncate()
            break
        line_number += 1
        try:
            values = next(csv.reader([line], strict=True))
            if line_number == 1:
                if values != columns:
                    raise ValueError("unexpected header, use a fresh checkpoint")
                continue
            if len(values) != len(columns):
                raise ValueError("incorrect column count")
            row = dict(zip(columns, values))
            if any(row[name] != value for name, value in identity.items()):
                continue
            shape = tuple(int(row[axis]) for axis in ("m", "n", "k"))
            if shape not in history:
                continue
            config = Config(
                **{
                    name: {"True": True, "False": False}[row[name]]
                    if kind is bool
                    else kind(row[name])
                    for name, kind in CONFIG_FIELDS.items()
                }
            )
            latency = float(row["median_us"]) if row["status"] == "ok" else None
            if row["stage"] not in (GEOMETRY, CACHE) or row["status"] not in STATUSES:
                raise ValueError("unknown stage or trial status")
            if latency is not None and (latency <= 0 or not math.isfinite(latency)):
                raise ValueError("invalid latency")
            history[shape][config] = latency
        except (KeyError, ValueError, csv.Error) as error:
            raise ValueError(f"{handle.name}:{line_number}: {error}") from error
    handle.seek(0, 2)
    return line_number > 0


def _sweep(args, device, cu_count, history, record):
    new_trials = 0
    summaries = []
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for shape, tried in history.items():
            problem = None
            entered = {}
            complete = True
            for stage, candidates in _stages(shape, device, cu_count, args, tried):
                print(
                    f"{shape} [{stage}] {len(candidates)} candidates", file=sys.stderr
                )
                for config in candidates:
                    if config not in tried:
                        if new_trials == args.max_trials:
                            complete = False
                            break
                        if problem is None:
                            problem = _make_problem(shape, device)
                        status, latency, detail = _trial(problem, config, stream, args)
                        record(shape, stage, config, status, latency, detail)
                        tried[config] = latency
                        new_trials += 1
                        if status != "ok":
                            print(
                                f"{shape} [{stage}] {status}: {detail}", file=sys.stderr
                            )
                    entered.setdefault(config, stage)
                if not complete:
                    break
            ranked = _ranked(entered, tried)
            winner = None
            if ranked:
                config = ranked[0]
                winner = {
                    "stage": entered[config],
                    "median_us": tried[config],
                    "config": asdict(config),
                }
            summaries.append({"shape": shape, "complete": complete, "winner": winner})
            if not complete:
                break
    return {"new_trials": new_trials, "shapes": summaries}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, nargs="+", help="One or more batch sizes")
    parser.add_argument("--n", type=int)
    parser.add_argument("--k", type=int)
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Append trials and resume from this file",
    )
    parser.add_argument(
        "--device", type=int, default=0, help="Visible ROCm device index"
    )
    parser.add_argument(
        "--cache-finalists", type=int, help="Geometry winners to refine (default: 4)"
    )
    parser.add_argument(
        "--repeats", type=int, help="Timed graph replays per trial (default: 7)"
    )
    parser.add_argument(
        "--graph-gemms", type=int, help="Timed GEMMs per graph replay (default: 4)"
    )
    parser.add_argument(
        "--max-trials", type=int, help="Maximum new trials in this invocation"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run a small search through both stages"
    )
    args = parser.parse_args()
    if args.smoke:
        if any(value is not None for value in (args.m, args.n, args.k)):
            parser.error("--smoke supplies its own M, N and K")
        m, args.n, args.k = SMOKE_SHAPE
        args.m = [m]
    for field, smoke, full in (
        ("cache_finalists", 1, 4),
        ("repeats", 3, 7),
        ("graph_gemms", 2, 4),
    ):
        if getattr(args, field) is None:
            setattr(args, field, smoke if args.smoke else full)
    if not args.m or args.n is None or args.k is None:
        parser.error("supply --m, --n and --k, or use --smoke")
    if min(*args.m, args.n, args.k) <= 0 or args.k % 32:
        parser.error("M, N and K must be positive and K must be divisible by 32")
    counts = (args.cache_finalists, args.repeats, args.graph_gemms)
    if min(counts) <= 0 or (args.max_trials is not None and args.max_trials < 1):
        parser.error("trial and timing counts must be positive")
    return args


@torch.inference_mode()
def main():
    args = _parse_args()
    if not torch.version.hip or not 0 <= args.device < torch.cuda.device_count():
        raise SystemExit("Select a visible ROCm GPU with --device.")
    device = torch.device("cuda", args.device)
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(":")[0] not in ("gfx1200", "gfx1201"):
        raise SystemExit(f"Expected RDNA 4, got {props.gcnArchName}.")
    identity = _identity(props, args)
    columns = [
        *identity,
        "m",
        "n",
        "k",
        "stage",
        *CONFIG_FIELDS,
        "status",
        "median_us",
        "detail",
    ]
    history = {(m, args.n, args.k): {} for m in args.m}
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("a+", encoding="utf-8", newline="") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"Another tuner is writing {args.csv}") from error
        try:
            has_header = _restore(handle, columns, identity, history)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        if not has_header:
            writer.writeheader()
            handle.flush()

        def record(shape, stage, config, status, latency, detail):
            m, n, k = shape
            writer.writerow(
                {
                    **identity,
                    "m": m,
                    "n": n,
                    "k": k,
                    "stage": stage,
                    **asdict(config),
                    "status": status,
                    "median_us": latency,
                    "detail": " ".join(detail.splitlines()),
                }
            )
            handle.flush()

        with torch.cuda.device(device):
            report = _sweep(args, device, props.multi_processor_count, history, record)
    print(json.dumps({**identity, "csv": str(args.csv), **report}, indent=2))
    return int(
        any(row["complete"] and row["winner"] is None for row in report["shapes"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
