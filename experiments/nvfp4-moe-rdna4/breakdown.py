"""Replay each stage seen in the selector. Only full-layer graphs qualify a preset."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from common import (
    MOE,
    SHAPES,
    append,
    capture,
    device,
    digest,
    error,
    lesson,
    matched_inputs,
    measure,
)
from compare import reference
from tune import rows


def trace(module, call, x, preset):
    """Record arguments, including each bank pointer, during a real forward pass."""
    stages = defaultdict(list)
    gate, down, _ = preset
    band = bool(getattr(gate[1], "band", 0))
    windows = getattr(down[1], "windows", 1)
    # A sliced intermediate is overwritten by the next group of tiles.
    # Keep both producers and consumers together for isolated replays.
    gs = "gate_route" if band else "gate"
    ds = "down_reduce" if windows > 1 else "down"

    def watch(name):
        fn = getattr(module, name)

        def hook(*args):
            if name == "_schedule":
                stage = "schedule"
            elif name == "_launch_front_impl":
                stage = "schedule_token" if args[-3] else "schedule"
            elif name == "_launch_band_impl":
                stage = gs
            elif name in ("_convert", "_launch_metadata_impl"):
                stage = "token" if args[0] is x else "route"
            elif name == "_project":
                stage = ds if args[-4] == module.DOWN else gs
            elif name == "_launch_native_impl":
                stage = "down" if args[-3] == module.DOWN else "gate"
            elif name == "_launch_direct_down_impl":
                stage = "down"
            else:
                stage = ds if windows > 1 else "reduce"
            position = 5 if name == "_schedule" else len(args) - 1
            stages[stage].append((fn, args[:position], args[position + 1 :]))
            return fn(*args)

        return hook

    with ExitStack() as stack:
        for name in (
            "_schedule",
            "_launch_front_impl",
            "_launch_band_impl",
            "_convert",
            "_launch_metadata_impl",
            "_project",
            "_launch_native_impl",
            "_launch_direct_down_impl",
            "_launch_reduce_impl",
            "_launch_finish_impl",
        ):
            if hasattr(module, name):
                stack.enter_context(patch.object(module, name, watch(name)))
        call()
    assert gs in stages and ds in stages
    return stages


def overlap(module, calls, copies, extra):
    """Recreate the producer/consumer events of one sliced stage per bank."""
    count = len(calls) // copies
    assert count > 0 and count % 2 == 0
    primary = torch.cuda.current_stream()
    produce = module.fx.Stream(primary)
    for start in range(0, len(calls), count):
        alternate = torch.cuda.Stream(device=primary.device)
        consume = module.fx.Stream(alternate)
        done = [None] * (extra + 1)
        for j in range(0, count, 2):
            slot = (j // 2) % len(done)
            if done[slot] is not None:
                primary.wait_event(done[slot])
            project, args, rest = calls[start + j]
            finish, tail, other = calls[start + j + 1]
            assert project is module._project
            assert finish in (
                module._launch_finish_impl,
                getattr(module, "_launch_band_impl", None),
            )
            project(*args, produce, *rest)
            alternate.wait_stream(primary)
            finish(*tail, consume, *other)
            done[slot] = alternate.record_event()
        primary.wait_stream(alternate)


def breakdown(module, model, m, case, rounds, time_us):
    x, banks, wt, ids, act, counts, seed = case
    h, i, e, top = SHAPES[model]
    shape = m, h, e, i, top
    out = torch.empty_like(x)
    workspace = {
        k: torch.empty(dims, dtype=dtype, device=x.device)
        for k, dims, dtype in module._workspace_spec(shape)
    }
    expected = reference(case, module)

    def call():
        for bank in banks:
            module.moe_nvfp4(
                x, *bank, wt, ids, activation=act, out=out, workspace=workspace
            )

    preset = module._preset(shape)
    stages = trace(module, call, x, preset)
    buffers = {
        "gate_route": getattr(preset[0][1], "extra_buffers", 0),
        "down_reduce": getattr(preset[1][1], "extra_buffers", 0),
    }
    graphs = {}
    for stage, calls in stages.items():
        assert len(calls) % len(banks) == 0

        previous = buffers.get(stage, 0)

        def replay(calls=calls, extra=previous):
            if extra:
                overlap(module, calls, len(banks), extra)
                return
            stream = module.fx.Stream(torch.cuda.current_stream())
            for fn, prefix, rest in calls:
                fn(*prefix, stream, *rest)

        graphs[stage] = capture(replay)
    # The isolated stages in issue order must still produce the checked output.
    out.fill_(float("nan"))
    for graph in graphs.values():
        graph.replay()
    stage_check = error(out, expected)
    graphs["full"] = capture(call)
    check = error(out, expected)
    us = measure(graphs, rounds, target_us=time_us, copies=len(banks), warmup_us=12000)
    graphs["full"].replay()
    error(out, expected)
    return {
        "model": model,
        "m": m,
        "seed": seed,
        "active": sum(bool(c) for c in counts),
        "copies": len(banks),
        "preset": module._preset(shape),
        "check": check,
        "stage_check": stage_check,
        "extra_buffers": buffers,
        "calls": {k: len(calls) // len(banks) for k, calls in stages.items()},
        "us": us,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms",
        nargs="+",
        type=int,
        default=[1 << j for j in range(14)],
    )
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--time-us", type=int, default=3500)
    args = parser.parse_args()
    mod = lesson(args.lessons, 8)
    header = {
        "device": device(),
        "source": digest(mod.__file__),
        "driver": digest(__file__),
        "mib": 256,
        "rounds": args.rounds,
        "time_us": args.time_us,
    }
    done = set()
    if args.out.is_file():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            case = matched_inputs(model, m, mib=256)
            record = breakdown(mod, model, m, case, args.rounds, args.time_us)
            append(args.out, record)
            print(
                model,
                m,
                {k: round(median(v), 2) for k, v in record["us"].items()},
                flush=True,
            )
            del case


if __name__ == "__main__":
    main()
