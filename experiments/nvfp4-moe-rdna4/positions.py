"""Compare a sliced reduction on one or two streams across repeated HIP captures."""

import argparse
from pathlib import Path

import torch
from common import HERE, append, device, digest, load, matched_inputs, paired
from compare import samples
from confirm import choose, decisions
from tune import restore, rows, variants

BUFFERS = 3 << 47


def control(plan):
    g, d, direct, finish = plan
    if len(d) == 7 and d[6] & BUFFERS:
        assert not direct and d[5] >> 21 & 63
        return g, (*d[:6], d[6] & ~BUFFERS), direct, finish


def per_capture(record, plan, count):
    times = {restore(r["plan"]): r["us"] for r in record["runs"]}
    single, overlap = times[control(plan)], times[plan]
    return [paired(single[j::count], overlap[j::count]) for j in range(count)]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--captures", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=32, help="Rounds per capture")
    parser.add_argument("--time-us", type=int, default=9000)
    args = parser.parse_args()
    if args.captures < 2 or args.rounds < 4 or args.rounds % 2:
        parser.error("Use at least two captures and an even number of rounds >= 4")
    baseline = decisions(args.base)
    module = load(args.source)
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "timing": digest(HERE / "tune.py"),
        "baseline": digest(args.base),
        "captures": args.captures,
        "rounds": args.rounds * args.captures,
        "time_us": args.time_us,
        "mib": 256,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, meta)
    for (model, m), pair in baseline.items():
        _, selected = pair
        plain = control(selected)
        if plain is None or (model, m) in done:
            continue
        assert pair[0] == selected
        case = matched_inputs(model, m, mib=256)
        assert samples(model, m)["counts"] == case[-2]
        # Build every replica of the *same* graph consecutively. Interleave
        # both options during replay, pairing matching capture positions.
        result = variants(
            module,
            model,
            m,
            case,
            [plain, selected],
            args.rounds,
            args.time_us,
            captures=args.captures,
        )
        result["positions"] = per_capture(result, selected, args.captures)
        result.update(choose(result, pair))
        append(args.out, result)
        print(
            model,
            m,
            "paired savings with overlap (%)",
            *(round(r["saved_pct"], 2) for r in result["positions"]),
            "changed",
            result["changes"]["selector"] is not None,
            flush=True,
        )
        del case


if __name__ == "__main__":
    main()
