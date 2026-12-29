"""Screen the packed K16 scale layout with and without weight panels."""

import argparse
from itertools import product
from pathlib import Path
from statistics import median

import repack
import scales
import torch
from common import (
    SHAPES,
    append,
    capture,
    device,
    digest,
    error,
    load,
    matched_inputs,
    measure,
    paired,
)
from compare import samples
from confirm import consistent, decisions
from pack_grid import PLAIN, parse
from tune import rows


def retained(banks, variants):
    shared = {}
    for _, weights, blocks in variants:
        for index, panel in enumerate((*weights, *blocks)):
            if panel == PLAIN or (index, panel) in shared:
                continue
            layout = repack if index < 2 else scales
            data = [layout.transform(bank[index], panel) for bank in banks]
            assert torch.equal(
                layout.transform(data[0], panel, inverse=True), banks[0][index]
            )
            shared[index, panel] = data
    return shared


def stored(banks, shared, weights, blocks):
    return [
        tuple(
            bank[i] if p == PLAIN else shared[i, p][j]
            for i, p in enumerate((*weights, *blocks))
        )
        + bank[4:]
        for j, bank in enumerate(banks)
    ]


def trial(mod, plan, model, m, case, variants, args):
    x, banks, wt, ids, act, counts, seed = case
    h, i, e, top = SHAPES[model]
    ref = mod.reference(x, *banks[0], wt, ids, activation=act)
    out = torch.empty_like(x)
    shared = retained(banks, variants)
    workspace = {
        key: torch.empty(shape, device=x.device, dtype=dtype)
        for key, shape, dtype in mod._workspace_spec((m, h, e, i, top), mod.Plan(*plan))
    }
    graphs = {}
    checks = {}
    configs = {}
    for name, weights, blocks in reversed(variants) if args.reverse else variants:
        cfg = mod.Plan(*scales.change(plan, model, weights, blocks))
        materialized = stored(banks, shared, weights, blocks)
        configs[name] = (cfg.gate, cfg.down, cfg.direct, cfg.reduce)

        def run(cfg=cfg, materialized=materialized):
            for tensors in materialized:
                mod.moe_nvfp4(
                    x,
                    *tensors,
                    wt,
                    ids,
                    out=out,
                    workspace=workspace,
                    activation=act,
                    config=cfg,
                )

        out.fill_(float("nan"))
        graphs[name] = capture(run)
        checks[name] = error(out, ref)
    us = measure(graphs, args.rounds, target_us=args.time_us, copies=len(banks))
    return {
        "seed": seed,
        "copies": len(banks),
        "counts": counts,
        "checks": checks,
        "layouts": {name: (a, b) for name, a, b in variants},
        "plans": configs,
        "us": us,
        "paired": {
            name: {**paired(us["row"], v), "both_halves": consistent(us["row"], v)}
            for name, v in us.items()
            if name != "row"
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--models", nargs="+", choices=list(SHAPES), default=list(SHAPES)
    )
    parser.add_argument(
        "--ms", type=int, nargs="+", default=[2**p for p in reversed(range(14))]
    )
    parser.add_argument(
        "--rows", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256]
    )
    parser.add_argument("--width", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument(
        "--sides",
        nargs="+",
        choices=["both", "gate", "down"],
        default=["gate", "down", "both"],
    )
    parser.add_argument("--panels", nargs=2, default=["row", "row"])
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--mib", type=int, default=64)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--time-us", type=int, default=5400)
    args = parser.parse_args()
    meta = {
        "device": device(),
        "source": digest(args.source),
        "base": digest(args.base),
        "driver": digest(__file__),
        "scales": digest(scales.__file__),
        "weights": digest(repack.__file__),
        **{k: v for k, v in vars(args).items() if not isinstance(v, Path)},
    }
    mod = load(args.source)
    table = decisions(args.base)
    panels = list(product(args.rows, args.width))
    weights = tuple(map(parse, args.panels))
    done = set()
    if args.out.exists():
        stream = rows(args.out)
        assert next(stream) == meta
        done = {(r["model"], r["m"]) for r in stream}
    else:
        append(args.out, meta)
    for model in args.models:
        variants = list(scales.proposals(table, model, panels, weights, args.sides))
        if len(variants) == 1:
            continue
        for m in args.ms:
            if (model, m) in done:
                continue
            case = matched_inputs(model, m, mib=args.mib, offset=args.offset)
            if not args.offset:
                assert case[-2] == samples(model, m)["counts"]
            record = trial(mod, table[model, m][1], model, m, case, variants, args)
            append(args.out, {"model": model, "m": m, **record})
            winner = min(record["us"], key=lambda t: median(record["us"][t]))
            print(
                model,
                m,
                len(variants),
                winner,
                round(record["paired"].get(winner, {}).get("saved_pct", 0), 2),
                flush=True,
            )
            del case


if __name__ == "__main__":
    main()
