"""Recheck the best stage and layer proposals with independent graph captures."""

import argparse
import random
from pathlib import Path
from statistics import median

import torch
from common import SHAPES, append, device, digest, load, matched_inputs, paired
from compare import samples
from confirm import consistent, decisions
from finish_codes import setup
from positions import control
from rank import canonical
from tune import incompatible, restore, rows, variants


def plain(plan):
    return control(plan) or plan


def shortlist(row, original, top, ordering=False):
    """Hold the schedule fixed while separating each changed projection."""
    base = plain(canonical(original))
    g, d, direct, post = base
    h, _, e, _ = SHAPES[row["model"]]
    completes = any(len(t) == 7 and (t[6] >> 144) & 15 for t in (g, d))
    groups = {}
    for r in row["runs"]:
        if "us" not in r:
            continue
        p = plain(restore(r["plan"]))
        if p == base:
            continue
        # A fused control needs its arrival counters initialized. An
        # unfused screen may include an older plan without this work.
        # Such a plan cannot supply a matched schedule-only comparison.
        if completes and p[3] != post and setup(p[3], h, e) != p[3]:
            continue
        key = (p[0] != g, p[1] != d)
        groups.setdefault(key, []).append((median(r["us"]), p))
    yield "current", base
    if ordering:
        for _, p in sorted(groups.get((False, False), []))[:top]:
            yield "routing", p
        return
    alternatives = {}
    for key, label in (
        ((False, False), "schedule"),
        ((True, False), "gate"),
        ((False, True), "down"),
        ((True, True), "both"),
    ):
        ranked = sorted(groups.get(key, []))
        keep = ranked[: top if key[0] != key[1] else 1]
        for _, p in keep:
            alternatives.setdefault(label, []).append(p)
            yield label, p
            if p[3] != post:
                yield "schedule", (g, d, direct, p[3])
    for a in alternatives.get("gate", []):
        for b in alternatives.get("down", []):
            if a[2:] == b[2:]:
                yield "cross", (a[0], b[1], *a[2:])


def unsplit(plan):
    """Use a single producer, a full barrier and one weight read per stage."""
    a, b, direct, post = plan

    def one(tile):
        if len(tile) != 7:
            return tile
        tag = tile[6] & ~(1 << 171)
        if tag >> 144 & 15:
            tag &= ((1 << 260) - 1) & ~(7 << 162)
        return *tile[:6], tag

    return one(a), one(b), direct, post


def evaluate(result, labels, count):
    measured = {restore(r["plan"]): r["us"] for r in result["runs"] if "us" in r}
    current = next(p for p, v in labels.items() if v == "current")
    old = measured[current]
    for r in result["runs"]:
        p = restore(r["plan"])
        r["kind"] = labels[p]
        if "us" not in r or p == current:
            continue
        new = measured[p]
        by_capture = [paired(old[j::count], new[j::count]) for j in range(count)]
        validation = consistent(old, new) and all(pair["pass"] for pair in by_capture)
        r["paired"] = {
            **paired(old, new),
            "by_capture": by_capture,
            "confirmed": validation,
        }
        if unsplit(p) != p:
            single = measured[unsplit(p)]
            r["single_control"] = {
                **paired(single, new),
                "both_halves": consistent(single, new),
                "by_capture": [
                    paired(single[j::count], new[j::count]) for j in range(count)
                ],
            }
        if labels[p] not in ("schedule", "routing") and p[3] != current[3]:
            alt = measured[(*current[:3], p[3])]
            r["schedule_control"] = {
                **paired(alt, new),
                "both_halves": consistent(alt, new),
            }
    return [r for r in result["runs"] if r.get("paired", {}).get("confirmed")]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("screen", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--captures", type=int, default=3)
    parser.add_argument("--time-us", type=int, default=8600)
    parser.add_argument("--top", type=int, default=1)
    parser.add_argument(
        "--refine-boundary",
        action="store_true",
        help="Use the independently remeasured K-loop winners as controls.",
    )
    parser.add_argument(
        "--refine-folded",
        action="store_true",
        help="Compare against the best fused timeline for each shape.",
    )
    parser.add_argument(
        "--refine-retiled",
        action="store_true",
        help="Keep each confirmed tile change in the controls.",
    )
    parser.add_argument(
        "--refine-partial",
        action="store_true",
        help="Compare against the winners that trim inactive matrix fragments.",
    )
    parser.add_argument(
        "--order-only",
        action="store_true",
        help="Only retest worklist changes with both projection kernels held fixed.",
    )
    args = parser.parse_args()
    refinements = [v for k, v in vars(args).items() if k.startswith("refine_")]
    assert sum(refinements) <= 1
    assert args.captures >= 2 and args.rounds >= 4 and args.rounds % 2 == 0
    data = rows(args.screen)
    meta = next(data)
    header = {
        "source": digest(args.source),
        "base": digest(args.base),
        "driver": digest(__file__),
        "device": device(),
        "screen": digest(args.screen),
        "mib": 256,
        **{k: v for k, v in vars(args).items() if not isinstance(v, Path)},
    }
    assert meta["source"] == header["source"] and meta["base"] == header["base"]
    overrides = {}
    if any(refinements):
        if args.refine_partial:
            from late_rows import ROOT
            from partial_tune import RECORD, anchors
        elif args.refine_retiled:
            from second_round import RECORD, ROOT, anchors
        elif args.refine_folded:
            from late_rows import RECORD, ROOT, anchors
        else:
            from prompt_boundary import RECORD, ROOT, anchors
        from records import materialize

        overrides = anchors()
        with materialize(ROOT / "results") as (paths, _):
            header["incumbent"] = digest(paths[RECORD])
    done = set()
    if args.out.exists():
        it = rows(args.out)
        assert next(it) == header
        done = {(v["model"], v["m"]) for v in it}
    else:
        append(args.out, header)
    table = decisions(args.base)
    module = load(args.source)
    for row in data:
        model, m = row["model"], row["m"]
        if (model, m) in done:
            continue
        options = {}
        incumbent = overrides[model, m] if overrides else table[model, m][1]
        for label, p in shortlist(row, incumbent, args.top, args.order_only):
            if not incompatible(SHAPES[model], p):
                options.setdefault(p, label)
        for p in list(options):
            if unsplit(p) != p:
                options.setdefault(unsplit(p), "single")
        if len(options) < 2:
            continue
        case = matched_inputs(model, m, mib=256, offset=args.offset)
        if not args.offset:
            assert case[-2] == samples(model, m)["counts"]
        order = list(options)
        random.Random(case[-1] + 149).shuffle(order)
        result = variants(
            module,
            model,
            m,
            case,
            order,
            args.rounds,
            args.time_us,
            captures=args.captures,
        )
        confirmed = evaluate(result, options, args.captures)
        append(args.out, result)
        print(
            "confirmed",
            model,
            m,
            [(r["kind"], round(r["paired"]["saved_pct"], 3)) for r in confirmed],
            flush=True,
        )
        del case


if __name__ == "__main__":
    main()
