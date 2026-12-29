"""Recheck each later branch against earlier specialists outside their own domains."""

import argparse
from pathlib import Path
from statistics import median
from unittest.mock import patch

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
    paired,
)
from compare import reference, samples
from qualify import graph
from selection import effective
from tune import rows


def presets(mod, model, shape):
    keys, unique = {}, {}
    for name, preset in mod._PRESETS.items():
        if name.startswith(model + "-m"):
            first = unique.setdefault(effective(shape, preset), preset)
            keys.setdefault(first, []).append(name)
    return keys


def trial(modules, model, m, case, screen, rounds, batch, *, shared=False):
    x, banks, _, _, _, counts, seed = case
    h, i, e, top = SHAPES[model]
    shape = m, h, e, i, top
    number = 6 if m < 256 else 7
    expected = reference(case, modules[4])
    graphs, scratch, checks, names = {}, {}, {}, {}
    # The graphs run sequentially. Matching buffers can use the same
    # addresses to reduce sensitivity to where the allocator placed them.
    pool = {} if shared else None
    destination = torch.empty_like(x) if shared else None

    def observe(name, mod):
        out = destination if shared else torch.empty_like(x)
        out.fill_(float("nan"))
        result, storage = graph(mod, shape, case, out, pool=pool)
        checks[name] = error(out, expected)
        graphs[name] = result
        scratch[name] = out, storage

    # Pin an earlier lesson's private preset only inside this experiment.
    # Each lesson remains independently runnable with its ordinary public API.
    for prev in range(5, number):
        earlier = modules[prev]
        names[str(prev)] = {}
        for preset, labels in presets(earlier, model, shape).items():
            key = f"{prev}.{labels[0]}"
            names[str(prev)][key] = labels
            with patch.object(earlier, "_preset", return_value=preset):
                observe(key, earlier)
    tuning = measure(
        graphs, screen, target_us=batch // 2, copies=len(banks), warmup_us=12000
    )
    best = {
        idx: min(options, key=lambda k: median(tuning[k]))
        for idx, options in names.items()
    }
    observe("specialist", modules[number])
    names_to_compare = ["specialist"]
    same = effective(shape, modules[number]._preset(shape)) == effective(
        shape, modules[8]._preset(shape)
    )
    if not same:
        observe("selector", modules[8])
        names_to_compare.append("selector")
    # Timing noise cannot turn a reused schedule into an optimization.
    reused = {}
    for label in names_to_compare:
        mod = modules[8 if label == "selector" else number]
        selected = effective(shape, mod._preset(shape))
        for prev in range(5, number):
            for preset, labels in presets(modules[prev], model, shape).items():
                if effective(shape, preset) == selected:
                    reused[f"{prev}_{label}"] = labels

    finalists = {k: graphs[k] for k in (*best.values(), *names_to_compare)}
    timings = measure(
        finalists, rounds, target_us=batch, copies=len(banks), warmup_us=32000
    )
    verdicts = {
        f"{idx}_{candidate}": paired(timings[name], timings[candidate])
        for idx, name in best.items()
        for candidate in names_to_compare
    }
    return {
        "model": model,
        "m": m,
        "seed": seed,
        "counts": counts,
        "copies": len(banks),
        "lesson": number,
        "labels": names,
        "checks": checks,
        "screen_us": tuning,
        "best": best,
        "same": same,
        "us": timings,
        "comparisons": verdicts,
        "reused": reused,
        "pass": not reused and all(item["pass"] for item in verdicts.values()),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", default=MOE, type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1 << j for j in range(5, 14)]
    )
    parser.add_argument("--screen", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--time-us", type=int, default=8000)
    parser.add_argument(
        "--shared",
        action="store_true",
        help="Reuse the output and identically shaped scratch across comparisons",
    )
    args = parser.parse_args()
    modules = {4: lesson(MOE, 4)}
    modules.update({j: lesson(args.lessons, j) for j in (5, 6, 7, 8)})
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "modules": {str(k): digest(mod.__file__) for k, mod in modules.items()},
        "screen": args.screen,
        "rounds": args.rounds,
        "time_us": args.time_us,
        "mib": 256,
        "shared": args.shared,
        "capture": digest(Path(__file__).with_name("qualify.py")),
    }
    done = set()
    if args.out.exists():
        records = rows(args.out)
        assert next(records) == meta
        done = {(r["model"], r["m"]) for r in records}
    else:
        append(args.out, meta)
    for m in args.ms:
        for model in args.models:
            if (model, m) in done:
                continue
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            record = trial(
                modules,
                model,
                m,
                case,
                args.screen,
                args.rounds,
                args.time_us,
                shared=args.shared,
            )
            append(args.out, record)
            print(
                model,
                m,
                record["pass"],
                {k: round(d["saved_pct"], 3) for k, d in record["comparisons"].items()},
                flush=True,
            )
            del case


if __name__ == "__main__":
    main()
