"""Estimate compatible gate/down pairs from within-run differences, then time them."""

import argparse
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import torch
from ablate import supported
from common import SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from confirm import decisions
from extensions import BANDS
from rank import canonical
from reconcile import history
from selection import effective, schedule
from tune import restore, rows, variants

LOW = (1 << 13) - 1


def sources(base):
    """Use only full calls in the ancestry of the input table."""
    pool = {digest(p): p for p in sorted(base.parent.glob("*.jsonl"))}
    for table in history(base, [base.parent]):
        for parent in next(rows(table)).get("patches", []):
            final = pool[parent]
            header = next(rows(final))
            if header.get("mib") != 256:
                continue
            yield final
            for item in header.get("test", []):
                study = pool[item]
                if next(rows(study)).get("mib") == 256:
                    yield study


def plain(plan):
    gate, down, direct, _ = plan
    if direct or gate[0] < 16 or down[0] < 16:
        return False
    for cfg in (gate, down):
        if len(cfg) != 7:
            if cfg[1] < 100:
                return False
        elif cfg[5] & (BANDS | 32 | (1 << 54)) or cfg[6] & (1 << 31):
            return False
    return True


def training(studies, keys):
    # The first projection keeps its setup, and the second keeps its own
    # route conversion and reduction. Both use the same sorted BF16 rows.
    data = defaultdict(list)
    for path in studies:
        for case in rows(path):
            if "runs" not in case or "stage" in case:
                continue
            key = case["model"], case["m"]
            if key not in keys:
                continue
            batch = {}
            for run in case["runs"]:
                if "us" not in run or "plan" not in run:
                    continue
                plan = canonical(restore(run["plan"]))
                if plain(plan):
                    batch.setdefault(plan, run["us"])
            if len(batch) > 1:
                data[key].append(batch)
    return data


def split(plan):
    gate, down, _, post = plan
    return (gate, post & ~LOW), (down, post & LOW)


def fit(batches):
    """Fit the measured latency as a sweep offset plus two stage costs."""
    left, right = {}, {}
    obs = []
    for n, batch in enumerate(batches):
        reference = min(batch.values(), key=median)
        for plan, times in batch.items():
            a, b = split(plan)
            delta = median(x - y for x, y in zip(times, reference, strict=True))
            # Spend the resolution on close races. A very slow layout is
            # uncompetitive regardless of the other stage we pair with it.
            if delta > 0.10 * median(reference):
                continue
            obs.append(
                (
                    n,
                    left.setdefault(a, len(left)),
                    right.setdefault(b, len(right)),
                    delta,
                    min(len(times), 48),
                )
            )
    if not obs:
        return [], []
    data = np.array(obs).T
    n, a, b = data[:3].astype(np.int64)
    y, weights = data[3:]
    offsets = np.zeros(len(batches))
    lhs = np.zeros(len(left))
    rhs = np.zeros(len(right))

    def average(key, values, ridge, size):
        return np.bincount(key, values * weights, minlength=size) / np.maximum(
            np.bincount(key, weights, minlength=size) + ridge, 1
        )

    # A separate offset for each timed sweep absorbs differences in load.
    # Shrink estimates from rarely observed stages toward zero.
    for _ in range(80):
        offsets = average(n, y - lhs[a] - rhs[b], 0, len(batches))
        lhs = average(a, y - offsets[n] - rhs[b], 8, len(left))
        rhs = average(b, y - offsets[n] - lhs[a], 8, len(right))
    return (
        sorted(zip(lhs.tolist(), left, strict=True)),
        sorted(zip(rhs.tolist(), right, strict=True)),
    )


def choices(batches, anchor, model, m, count):
    h, i, e, k = shape = SHAPES[model]

    def key(p):
        return effective((m, h, e, i, k), schedule(p, shape))

    seen = {key(p) for batch in batches for p in batch}
    seen.add(key(anchor))
    left, right = fit(batches)
    ranked = []
    for a, (gate, pre) in left[:32]:
        for b, (down, post) in right[:32]:
            p = gate, down, False, pre | post
            ranked.append((a + b, p))
    # Avoid spending the entire budget on one projection or epilogue.
    uses = defaultdict(int)
    result = {}
    for _, p in sorted(ranked):
        if not supported(shape, p):
            continue
        signature = key(p)
        if signature in seen:
            continue
        if max(uses[p[0]], uses[p[1]]) >= (count + 3) // 4:
            continue
        result[p] = None
        seen.add(signature)
        uses[p[0]] += 1
        uses[p[1]] += 1
        if len(result) == count:
            break
    return list(result)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", type=int, nargs="+", default=[1 << j for j in range(5, 14)]
    )
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--time-us", type=int, default=7500)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--revisit", action="store_true")
    args = parser.parse_args()
    propose = choices
    if args.revisit:
        import revisit

        propose = revisit.choices
    table = decisions(args.base)
    studies = list(dict.fromkeys(sources(args.base)))
    keys = [(name, m) for name in args.models for m in args.ms]
    dataset = training(studies, keys)
    done = set()
    if not args.preview:
        mod = load(args.source)
        meta = {
            "driver": digest(__file__),
            "source": digest(args.source),
            "base": digest(args.base),
            "studies": [digest(p) for p in studies],
            "device": device(),
            "mib": 256,
            "count": args.count,
            "rounds": args.rounds,
            "time_us": args.time_us,
        }
        if args.revisit:
            meta["sweep"] = digest(revisit.__file__)
        if args.out.exists():
            runs = rows(args.out)
            assert next(runs) == meta
            done.update((r["model"], r["m"]) for r in runs)
        else:
            append(args.out, meta)
    for name, m in keys:
        if (name, m) in done:
            continue
        anchor = table[name, m][1]
        batches = dataset[name, m]
        options = propose(batches, anchor, name, m, args.count)
        if args.preview:
            print(name, m, len(batches), sum(map(len, batches)), len(options))
            continue
        if not options:
            continue
        case = matched_inputs(name, m, mib=256)
        assert case[-2] == samples(name, m)["counts"]
        plans = [anchor, *options]
        random.Random(case[-1]).shuffle(plans)
        record = variants(mod, name, m, case, plans, args.rounds, args.time_us)
        append(args.out, record)
        del case


if __name__ == "__main__":
    main()
