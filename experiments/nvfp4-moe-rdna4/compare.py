"""Compare complete, standalone layers on the RDNA 3 selector fixtures."""

import argparse
import json
from pathlib import Path

import torch
from common import (
    HERE,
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
    paired,
)


def samples(model, m):
    lines = (HERE.parent / "nvfp4-moe-selector/samples.jsonl").read_text().splitlines()
    return next(
        record
        for record in map(json.loads, lines[1:])
        if record["model"] == model and record["m"] == m
    )


def reference(case, module):
    x, banks, wt, ids, act, _, _ = case
    return module.reference(x, *banks[0], wt, ids, activation=act)


def replay_inputs(case):
    x, banks, wt, ids, act, _, _ = case
    changed = ids.roll(1, 0).clone()
    changed[:, 0] = 0
    changed[::2, 1] = -1
    changed[::3, -1] = len(banks[0][0])
    if len(ids) > 1:
        changed[-1] = -1
    return x, banks, wt.flip(1), changed, act, None, None


def check_change(case, graphs, results, expected, changed, alternate):
    """Modify live data, including invalid slots, then restore using the same graph."""
    wt, ids = case[2:4]
    original = (wt.clone(), ids.clone())
    checks = {}
    for name, graph in graphs.items():
        graph.replay()
        eager = error(results[name], expected)
        wt.copy_(changed[2])
        ids.copy_(changed[3])
        graph.replay()
        alt = error(results[name], alternate)
        wt.copy_(original[0])
        ids.copy_(original[1])
        graph.replay()
        restored = error(results[name], expected)
        checks[name] = {"original": eager, "changed": alt, "restored": restored}
    return checks


def run_case(modules, model, m, rounds, batch, case=None):
    h, i, e, top = SHAPES[model]
    if case is None:
        case = matched_inputs(model, m)
        prev = samples(model, m)
        assert case[-1] == prev["seed"] and case[-2] == prev["counts"]
    x, banks, wt, ids, act, counts, seed = case
    graphs = {}
    results = {}
    oracle = next(iter(modules.values()))
    expected = reference(case, oracle)
    changed = replay_inputs(case)
    alternate = reference(changed, oracle)
    for name, module in modules.items():
        out = torch.empty_like(x)

        def fn(module=module, out=out):
            for bank in banks:
                module.moe_nvfp4(x, *bank, wt, ids, out=out, activation=act)

        graphs[name] = capture(fn)
        results[name] = out
    checks = check_change(case, graphs, results, expected, changed, alternate)
    timings = measure(
        graphs, rounds, target_us=batch, copies=len(banks), warmup_us=50000
    )
    return {
        "model": model,
        "m": m,
        "shape": [h, i, e, top],
        "seed": seed,
        "counts": counts,
        "copies": len(banks),
        "checks": checks,
        "us": timings,
        "paired": paired(*timings.values()),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("before", type=int)
    parser.add_argument("after", type=int)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--batch", type=int, default=10000)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--ms", nargs="+", type=int, default=[1, 128, 8192])
    args = parser.parse_args()
    modules = {str(j): lesson(args.lessons, j) for j in (args.before, args.after)}
    header = {
        "device": device(),
        "modules": {key: digest(module.__file__) for key, module in modules.items()},
        "rounds": args.rounds,
        "batch": args.batch,
    }
    done = set()
    if args.out.is_file():
        lines = args.out.read_text().splitlines()
        assert header == json.loads(lines[0])
        done = {(r["model"], r["m"]) for r in map(json.loads, lines[1:])}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            print(model, m, flush=True)
            record = run_case(modules, model, m, args.rounds, args.batch)
            append(args.out, record)
            print(record["paired"], flush=True)


if __name__ == "__main__":
    main()
