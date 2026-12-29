"""Retest complete graphs and keep a challenger only on a repeatable paired win."""

import argparse
import random
from pathlib import Path
from statistics import median

import torch
from common import (
    RESULTS,
    SHAPES,
    append,
    device,
    digest,
    load,
    matched_inputs,
    paired,
)
from compare import samples
from shortlist import specialist
from tune import best, restore, rows, variants


def decisions(path):
    """Read a previous confirmation or the incumbent standalone sweep's ranking."""
    if "baseline" in next(rows(path)):
        return {
            (r["model"], r["m"]): (restore(r["specialist"]), restore(r["selector"]))
            for r in rows(path)
            if "specialist" in r
        }
    return {key: (specialist(v, key[1])[0], v[0]) for key, v in best([path]).items()}


def options(incumbents, studies, key, count):
    choices = dict.fromkeys(incumbents)
    for study in studies:
        candidates = study.get(key, [])
        choices.update(dict.fromkeys(candidates[:count]))
        choices.update(dict.fromkeys(specialist(candidates, key[1])[:count]))
    result = list(choices)
    random.Random(31 + 19 * key[1] + list(SHAPES).index(key[0])).shuffle(result)
    return result


def consistent(before, after):
    half = len(before) // 2
    return all(
        paired(before[s], after[s])["pass"]
        for s in (slice(None), slice(half), slice(half, None))
    )


def choose(record, baseline):
    times = {restore(r["plan"]): r["us"] for r in record["runs"] if "us" in r}
    for plan in baseline:
        if plan not in times:
            raise ValueError(f"Incumbent failed the reference: {plan}")
    ordered = sorted(times, key=lambda p: median(times[p]))

    def replacement(incumbent, plans):
        for p in plans:
            if p == incumbent or consistent(times[incumbent], times[p]):
                return p
        return incumbent

    domain = replacement(baseline[0], specialist(ordered, record["m"]))
    auto = replacement(baseline[1], ordered)
    # Prefer the standalone specialist unless a cross-domain plan also
    # wins against that specialist. Do not accept an unconfirmed switch.
    if auto != domain and not consistent(times[domain], times[auto]):
        if baseline[1] == domain or consistent(times[baseline[1]], times[domain]):
            auto = domain
        else:
            auto = baseline[1]
    return {
        "specialist": domain,
        "selector": auto,
        "changes": {
            "specialist": paired(times[baseline[0]], times[domain])
            if domain != baseline[0]
            else None,
            "selector": paired(times[baseline[1]], times[auto])
            if auto != baseline[1]
            else None,
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", default=RESULTS / "rank.jsonl", type=Path)
    parser.add_argument(
        "--test",
        type=Path,
        nargs="+",
        default=[RESULTS / f"{t}.jsonl" for t in ("shortlist", "combine")],
    )
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1 << j for j in range(14)]
    )
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--time-us", type=int, default=5600)
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    baseline = decisions(args.baseline)
    studies = []
    for path in args.test:
        meta = next(rows(path))
        if meta.get("kind") == "pinned":
            from retune import nominations

            assert meta["base"] == digest(args.baseline)
            studies.append(nominations(path, baseline))
        else:
            studies.append(best([path]))
    module = load(args.source)
    header = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "baseline": digest(args.baseline),
        "test": [digest(t) for t in args.test],
        "rounds": args.rounds,
        "time_us": args.time_us,
        "count": args.count,
        "mib": 256,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            key = model, m
            if key in done or not any(key in study for study in studies):
                continue
            case = matched_inputs(model, m, mib=256)
            assert samples(model, m)["counts"] == case[-2]
            candidates = options(baseline[key], studies, key, args.count)
            record = variants(
                module, model, m, case, candidates, args.rounds, args.time_us
            )
            record.update(choose(record, baseline[key]))
            append(args.out, record)
            gain = record["changes"]["selector"]
            if gain is not None:
                print(
                    "accepted",
                    model,
                    m,
                    round(gain["saved_pct"], 2),
                    gain["wins"],
                    flush=True,
                )
            del case


if __name__ == "__main__":
    main()
