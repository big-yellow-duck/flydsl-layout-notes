"""Retest short calls with more distinct checkpoint addresses per graph."""

import argparse
import math
from pathlib import Path
from statistics import median

import torch
from common import (
    MOE,
    SHAPES,
    append,
    device,
    digest,
    error,
    lesson,
    matched_inputs,
    measure,
)
from compare import reference, samples
from qualify import graph
from tune import rows


def compare(mod, model, m, rounds, target):
    h, i, e, k = SHAPES[model]
    shape = m, h, e, i, k
    counts = samples(model, m)["counts"]
    active = sum(n > 0 for n in counts)
    expert = 3 * h * i * 9 // 16
    volume = active * expert
    # Cap total weight allocation. Inactive experts retain their full rows.
    # Release idle allocations from the previous shape before sizing banks.
    torch.cuda.empty_cache()
    memory = torch.cuda.mem_get_info()[0]
    cap = min(21 * 2**30, int(memory * 0.8)) // (e * (expert + 8))
    mib = min(max(1024, 2 * volume // 2**20 + 1), cap * volume // 2**20)
    if mib < 256:
        raise RuntimeError("Insufficient room for the primary checkpoint bank")
    case = matched_inputs(model, m, mib=mib)
    assert case[-2] == counts
    x, banks, *rest = case
    expected = reference(case, mod)
    copies = {"primary": math.ceil(256 * 2**20 / volume), "larger": len(banks)}
    if copies["primary"] >= len(banks):
        raise RuntimeError("No extra banks fit")
    graphs = {}
    keep = {}
    checks = {}
    for name, n in copies.items():
        out = torch.full_like(x, float("nan"))
        graphs[name], space = graph(mod, shape, (x, banks[:n], *rest), out)
        keep[name] = (out, space)
        checks[name] = error(out, expected)
    # Each graph contains a different number of complete layer calls.
    raw = measure(graphs, rounds, target_us=target, copies=1, warmup_us=24000)
    times = {name: [t / copies[name] for t in values] for name, values in raw.items()}
    change = 100 * (median(times["larger"]) / median(times["primary"]) - 1)
    return {
        "model": model,
        "m": m,
        "seed": case[-1],
        "active": active,
        "copies": copies,
        "active_mib": {name: n * volume / 2**20 for name, n in copies.items()},
        "checks": checks,
        "us": times,
        "change_pct": change,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 128]
    )
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--time-us", type=int, default=7200)
    args = parser.parse_args()
    mod = lesson(args.lessons, 8)
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(mod.__file__),
        "rounds": args.rounds,
        "time_us": args.time_us,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, meta)
    for model in SHAPES:
        for m in args.ms:
            if (model, m) in done:
                continue
            torch.cuda.empty_cache()
            result = compare(mod, model, m, args.rounds, args.time_us)
            append(args.out, result)
            print(
                model, m, result["copies"], round(result["change_pct"], 2), flush=True
            )


if __name__ == "__main__":
    main()
