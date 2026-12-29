"""Measure resident K64 packets against raw reads and the best fused layer."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from statistics import median

import lane_packets
import torch
from common import SHAPES, append, device, digest, load, matched_inputs, paired
from confirm import consistent, decisions
from edge_fused import stress
from lane_packets import description, plan_for, transform
from rank import canonical
from screen_candidates import choose, clean
from tune import restore, rows, variants


@contextmanager
def prepared(module, banks, plans):
    # Build exactly one copy per physical format. The reference continues
    # to receive the original checkpoint, including its original scales.
    stored = {}
    for plan in plans:
        for index, tile in enumerate(plan[:2]):
            format_id = description(tile)
            if not format_id:
                continue
            assert format_id & 128 and tile[6] >> 9 & 3 == 2
            height = 4 << (format_id & 15)
            for bank in banks:
                for position in [index, index + 2] if format_id & 64 else [index]:
                    x = bank[position]
                    key = (x.data_ptr(), height)
                    if key in stored:
                        continue
                    data = transform(x, height, scales=position >= 2)
                    assert torch.equal(
                        x, transform(data, height, scales=position >= 2, inverse=True)
                    )
                    stored[key] = data

    original = module.moe_nvfp4

    def apply(x, *args, config, **kwargs):
        operands = list(args)
        for j, tile in enumerate((config.gate, config.down)):
            code = description(tile)
            if not code:
                continue
            for p in [j, j + 2] if code & 64 else [j]:
                operands[p] = stored[args[p].data_ptr(), 4 << (code & 15)]
        return original(x, *operands, config=config, **kwargs)

    module.moe_nvfp4 = apply
    try:
        yield
    finally:
        module.moe_nvfp4 = original


def evaluate(r):
    valid = [v for v in r["runs"] if "us" in v]
    assert valid and valid[0] is r["runs"][0]
    ref = valid[0]
    ref["kind"] = "raw"
    times = {restore(v["plan"]): v["us"] for v in valid}
    for trial in valid[1:]:
        plan = restore(trial["plan"])
        packed = any(map(description, plan[:2]))
        trial["kind"] = "prepared" if packed else "original"
        a, b = ref["us"], trial["us"]
        trial["paired"] = {**paired(a, b), "both_halves": consistent(a, b)}
        if packed:
            tiles = [(*t[:6], t[6] & ~(255 << 128)) for t in plan[:2]]
            other = times.get((*tiles, *plan[2:]))
            if other:
                trial["same_tile"] = {
                    **paired(other, b),
                    "both_halves": consistent(other, b),
                }
    fastest = min(valid, key=lambda t: median(t["us"]))
    print(
        r["model"],
        r["m"],
        len(valid),
        fastest["kind"],
        round(median(ref["us"]), 2),
        round(median(fastest["us"]), 2),
        flush=True,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "base", "isa", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--rounds", type=int, default=14)
    p.add_argument("--time-us", type=int, default=6200)
    p.add_argument("--models", nargs="+", choices=SHAPES, default=list(SHAPES))
    p.add_argument("--ms", nargs="+", type=int, default=[1024, 2048, 4096, 8192])
    p.add_argument("--edge", action="store_true")
    args = p.parse_args()
    table = decisions(args.base)
    source = load(args.source)
    sweep = Path(lane_packets.__file__)
    allowed = clean(args.isa, args.source, sweep, args.base)
    header = {
        "device": device(),
        "source": digest(args.source),
        "driver": digest(__file__),
        "sweep": digest(sweep),
        "isa": digest(args.isa),
        "base": digest(args.base),
        "mib": 1 if args.edge else 256,
        "offset": 1877 if args.edge else 0,
        "rounds": args.rounds,
        "time_us": args.time_us,
        "count": 6,
    }
    done = set()
    if args.out.exists():
        it = rows(args.out)
        assert next(it) == header
        done = {(r["model"], r["m"]) for r in it}
    else:
        append(args.out, header)
    for model in args.models:
        h, i, e, k = SHAPES[model]
        for m in args.ms:
            if (model, m) in done:
                continue
            candidates = choose(table, model, m, lane_packets, allowed)
            next(candidates)
            plans = list(dict.fromkeys(candidates))
            if not plans:
                continue
            assert plans[0] == canonical(plan_for(table, model, m))
            case = matched_inputs(model, m, mib=header["mib"], offset=header["offset"])
            with prepared(source, case[1], plans):
                if args.edge:
                    results = stress(
                        source, (m, h, e, i, k), case, plans, header["count"]
                    )
                    r = {"model": model, "m": m, "runs": results, "seed": case[-1]}
                    passed = sum(len(v["equal"]) == header["count"] for v in results)
                    print(model, m, passed, len(results), flush=True)
                    append(args.out, r)
                    assert passed == len(results)
                else:
                    r = variants(
                        source, model, m, case, plans, args.rounds, args.time_us
                    )
                    evaluate(r)
                    append(args.out, r)


if __name__ == "__main__":
    main()
