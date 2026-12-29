"""Isolate wave order, gate tile and reduction stream on the longest Gemma4 call."""

import argparse
import itertools
import random
import statistics
from pathlib import Path

import torch
from common import append, device, digest, load, matched_inputs, paired
from compare import samples
from confirm import decisions
from tune import rows, variants

CASE = ("Gemma4", 8192)
REVERSE = 12 << 58
EXTRA = 2 << 47
# Aligned displacements into new checkpoint allocations, in bytes. Retain
# the original, undisplaced allocation as a control.
OFFSETS = (0, 256, 4096, 65792)


def choices(before, after):
    gates = []
    for table in (before, after):
        g, d, direct, finish = decisions(table)[CASE][1]
        gates.append(g)
    assert (d, direct, finish) == decisions(before)[CASE][1][1:]
    assert d[6] & (3 << 47) == EXTRA
    assert [g[2] for g in gates] == [128, 64]
    assert [g[6] & (15 << 58) for g in gates] == [0, REVERSE]
    for g, reverse, streams in itertools.product(gates, (0, 1), (0, 1)):
        left = (*g[:6], (g[6] & ~REVERSE) | (reverse * REVERSE))
        right = (*d[:6], (d[6] & ~EXTRA) | (streams * EXTRA))
        yield left, right, direct, finish


def key(plan):
    gate, down = plan[:2]
    return gate[2], int(bool(gate[6] & REVERSE)), int(bool(down[6] & EXTRA))


def move(bank, shift):
    if not shift:
        return bank
    result = []
    for j, t in enumerate(bank):
        if j >= 4:
            result.append(t)
            continue
        # Change w1, w2, s1 and s2 addresses independently. Inputs, router
        # results and expert factors are the same objects in every capture.
        displacement = (2 * j + 1) * shift
        assert t.dtype == torch.uint8
        dst = t.new_empty(t.numel() + displacement)[displacement:].view_as(t)
        dst.copy_(t)
        assert torch.equal(dst, t)
        result.append(dst)
    return tuple(result)


@torch.inference_mode()
def run(args):
    model, m = CASE
    plans = list(choices(args.before, args.after))
    assert len(set(map(key, plans))) == 8
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "tables": [digest(args.before), digest(args.after)],
        "mib": 256,
        "rounds": args.rounds,
        "time_us": args.time_us,
        "offsets": OFFSETS,
        "captures": 4,
    }
    if args.out.exists():
        raise FileExistsError(args.out)
    append(args.out, meta)
    p = load(args.source)
    x, banks, wt, ids, act, counts, seed = matched_inputs(model, m, mib=256)
    assert counts == samples(model, m)["counts"] and len(banks) == 1
    for shift in OFFSETS:
        bank = move(banks[0], shift)
        case = (x, [bank], wt, ids, act, counts, seed)
        for capture in range(meta["captures"]):
            # Recapture even when only the order changes. Within one set of
            # captures, variants() shares output and equal-sized workspace.
            order = plans.copy()
            random.Random(seed + capture).shuffle(order)
            r = variants(p, model, m, case, order, args.rounds, args.time_us)
            assert len(r["runs"]) == 8 and all("us" in v for v in r["runs"])
            r.update(
                offset=shift,
                capture=capture,
                modulo_2mib=[t.data_ptr() % (2**21) for t in bank[:4]],
            )
            append(args.out, r)
        del bank, case


def summarize(path):
    records = rows(path)
    meta = next(records)
    data = {}
    for r in records:
        assert (r["model"], r["m"]) == CASE
        k = (r["offset"], r["capture"])
        assert k not in data
        data[k] = {key(v["plan"]): v["us"] for v in r["runs"]}
        assert len(data[k]) == 8
        assert all(len(t) == meta["rounds"] for t in data[k].values())
    assert set(data) == set(itertools.product(OFFSETS, range(meta["captures"])))
    for name, left, right in (
        ("gate_layout", 128, 64),
        ("reverse", 0, 1),
        ("streams", 0, 1),
    ):
        index = ("gate_layout", "reverse", "streams").index(name)
        for k in sorted(next(iter(data.values()))):
            if k[index] != left:
                continue
            other = (*k[:index], right, *k[index + 1 :])
            pairs = [paired(d[k], d[other]) for d in data.values()]
            gain = [p["saved_pct"] for p in pairs]
            print(
                name,
                k,
                "to",
                other,
                "passes",
                sum(p["pass"] for p in pairs),
                "/",
                len(pairs),
                "paired savings (%) min/median/max",
                *[round(fn(gain), 3) for fn in (min, statistics.median, max)],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--time-us", type=int, default=7600)
    args = parser.parse_args()
    if args.source:
        if not args.before or not args.after:
            parser.error("Pass the two measured tables with --before and --after")
        run(args)
    summarize(args.out)


if __name__ == "__main__":
    main()
