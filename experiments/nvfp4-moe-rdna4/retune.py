"""Retune the shipped selector by pinning complete, geometry-compatible presets."""

import argparse
import random
from pathlib import Path
from statistics import median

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
    paired,
)
from compare import reference, samples
from confirm import consistent
from selection import effective, schedule
from tune import rows


def labels(module, shape):
    """Group identical schedules, giving the automatic label priority."""
    _, h, e, i, top = shape
    auto = module.select_config(*shape)
    groups = {}
    for name in [
        auto,
        *(module.select_config(1 << j, h, e, i, top) for j in range(14)),
    ]:
        members = groups.setdefault(effective(shape, module._preset(shape, name)), [])
        if name not in members:
            members.append(name)
    assert sum(map(len, groups.values())) == 14
    return auto, {v[0]: v for v in groups.values()}


def choose(incumbent, times):
    for label in sorted(times, key=lambda k: median(times[k])):
        if label == incumbent or consistent(times[incumbent], times[label]):
            return label
    raise AssertionError("Missing the incumbent")


def nominations(path, baseline):
    """Map a confirmed pinned label back to a plan for a fresh paired run."""
    result = {}
    data = rows(path)
    meta = next(data)
    for item in data:
        model, m = key = item["model"], item["m"]
        h, i, e, top = SHAPES[model]
        shape = m, h, e, i, top
        plans = {}
        groups = {}
        for n in [m, *(1 << j for j in range(14))]:
            label = f"{model}-m{n}"
            if label in plans:
                continue
            plan = plans[label] = baseline[model, n][1]
            groups.setdefault(
                effective(shape, schedule(plan, SHAPES[model])), []
            ).append(label)
        aliases = {names[0]: names for names in groups.values()}
        assert item["aliases"] == aliases, (model, m)
        assert set(item["checks"]) == set(item["screen_us"]) == set(aliases)
        assert all(len(t) == meta["screen"] for t in item["screen_us"].values())
        assert all(len(t) == meta["rounds"] for t in item["us"].values())
        fastest = sorted(
            item["screen_us"], key=lambda name: median(item["screen_us"][name])
        )
        auto = item["auto"]
        assert auto == f"{model}-m{m}"
        assert set(item["us"]) == {auto, *fastest[:4]}
        winner = choose(auto, item["us"])
        assert item["winner"] == winner
        if winner != auto:
            assert item["change"] == paired(item["us"][auto], item["us"][winner])
            result[key] = [plans[winner]]
    return result


def trial(module, oracle, model, m, case, screen, rounds, batch):
    h, i, e, top = SHAPES[model]
    shape = m, h, e, i, top
    x, banks, wt, ids, act, counts, seed = case
    expected = reference(case, oracle)
    auto, aliases = labels(module, shape)
    out = torch.empty_like(x)
    pool, graphs, checks = {}, {}, {}
    roster = list(aliases)
    random.Random(seed).shuffle(roster)
    for label in roster:
        scratch = {}
        for key, dims, dtype in module._workspace_spec(shape, config=label):
            spec = key, dims, dtype
            if spec not in pool:
                pool[spec] = torch.empty(dims, device=x.device, dtype=dtype)
            scratch[key] = pool[spec]

        def call(scratch=scratch, label=label):
            for bank in banks:
                module.moe_nvfp4(
                    x,
                    *bank,
                    wt,
                    ids,
                    out=out,
                    workspace=scratch,
                    activation=act,
                    config=label,
                )

        out.fill_(float("nan"))
        graphs[label] = capture(call)
        checks[label] = error(out, expected)
    screening = measure(
        graphs, screen, target_us=batch // 2, copies=len(banks), warmup_us=12000
    )
    fastest = sorted(screening, key=lambda label: median(screening[label]))
    finalists = {k: graphs[k] for k in [auto, *fastest[:4]]}
    timings = measure(
        finalists, rounds, target_us=batch, copies=len(banks), warmup_us=32000
    )
    winner = choose(auto, timings)
    return {
        "model": model,
        "m": m,
        "seed": seed,
        "counts": counts,
        "copies": len(banks),
        "aliases": aliases,
        "checks": checks,
        "screen_us": screening,
        "us": timings,
        "auto": auto,
        "winner": winner,
        "change": paired(timings[auto], timings[winner]) if auto != winner else None,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--base", type=Path, help="Experimental table used to build these lessons"
    )
    parser.add_argument("--lessons", default=MOE, type=Path)
    parser.add_argument(
        "--models", nargs="+", choices=list(SHAPES), default=list(SHAPES)
    )
    parser.add_argument(
        "--ms", type=int, nargs="+", default=[1 << j for j in range(14)]
    )
    parser.add_argument("--screen", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--time-us", type=int, default=8000)
    args = parser.parse_args()
    if min(args.ms) < 1 or max(args.ms) > 8192:
        parser.error("Use 1 through 8192 tokens.")
    if min(args.screen, args.rounds) < 4 or args.time_us <= 1:
        parser.error("Use at least four rounds and a positive time window.")
    mod, oracle = lesson(args.lessons, 8), lesson(MOE, 4)
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(mod.__file__),
        "oracle": digest(oracle.__file__),
        "screen": args.screen,
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
    }
    if args.base:
        if any(m & (m - 1) for m in args.ms):
            parser.error("A table comparison requires measured powers of two.")
        meta.update(kind="pinned", base=digest(args.base))
    done = set()
    if args.out.exists():
        items = rows(args.out)
        if next(items) != meta:
            raise ValueError("Choose a different output for changed settings")
        done = {(r["model"], r["m"]) for r in items}
    else:
        append(args.out, meta)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            case = matched_inputs(model, m, mib=256)
            if m & (m - 1) == 0:
                assert samples(model, m)["counts"] == case[-2]
            result = trial(
                mod, oracle, model, m, case, args.screen, args.rounds, args.time_us
            )
            append(args.out, result)
            label = result["winner"]
            print(
                model, m, label, round(median(result["us"][label]), 3), "us", flush=True
            )
            done.add((model, m))
            del case


if __name__ == "__main__":
    main()
