"""Measure the same routed layer with one weight layout per expert geometry."""

import argparse
from pathlib import Path
from statistics import median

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
from repack import panel_limit, prepare, tag, transform
from tune import rows

PLAIN = (1, 0)


def parse(text):
    if text == "row":
        return PLAIN
    rows, width = map(int, text.split("x"))
    tag(rows, width)
    return rows, width


def layouts(table, model, panels, sides):
    h, i, _, _ = SHAPES[model]
    span = panel_limit(table, model, h, True)
    choices = {"row": (PLAIN, PLAIN)}
    for text in panels:
        panel = parse(text)
        n, k = panel
        gate = i % n == 0 and h % k == 0
        down = span % n == 0 and i % k == 0
        if "gate" in sides and gate:
            choices["gate-" + text] = panel, PLAIN
        if "down" in sides and down:
            choices["down-" + text] = PLAIN, panel
        if "both" in sides and gate and down:
            choices["both-" + text] = panel, panel
    return choices


def banks_for(banks, layouts):
    """Keep one copy of each representation common to all its consumers."""
    stored = {}
    for layouts_for_plan in layouts.values():
        for projection, layout in enumerate(layouts_for_plan):
            if layout != PLAIN and (projection, layout) not in stored:
                arrays = [transform(bank[projection], layout) for bank in banks]
                assert torch.equal(
                    transform(arrays[0], layout, inverse=True), banks[0][projection]
                )
                stored[projection, layout] = arrays
    return stored


def adapted(source, stored, index, pair, fresh):
    selected = []
    for projection, layout in enumerate(pair):
        raw = source[projection]
        if layout == PLAIN:
            selected.append(raw)
            continue
        target = stored[projection, layout][index]
        if fresh:
            transform(raw, layout, out=target)
        selected.append(target)
    return *selected, *source[2:]


def trial(mod, plan, shape, case, variants, args):
    x, banks, wt, ids, act, counts, seed = case
    ref = mod.reference(x, *banks[0], wt, ids, activation=act)
    out = torch.empty_like(x)
    workspace = {
        key: torch.empty(dims, device=x.device, dtype=dtype)
        for key, dims, dtype in mod._workspace_spec(shape, mod.Plan(*plan))
    }
    graphs = {}
    checks = {}
    store = banks_for(banks, variants)
    choices = list(variants)
    if args.reverse:
        choices.reverse()
    for name in choices:
        pair = variants[name]
        cfg = mod.Plan(*prepare(plan, *pair))
        for fresh in (False, True) if args.fresh and name != "row" else (False,):
            label = ("fresh-" if fresh else "") + name

            def run(pair=pair, fresh=fresh, cfg=cfg):
                for j, source in enumerate(banks):
                    mod.moe_nvfp4(
                        x,
                        *adapted(source, store, j, pair, fresh),
                        wt,
                        ids,
                        out=out,
                        workspace=workspace,
                        activation=act,
                        config=cfg,
                    )

            out.fill_(float("nan"))
            graphs[label] = capture(run)
            checks[label] = error(out, ref)
    times = measure(graphs, args.rounds, target_us=args.time_us, copies=len(banks))
    pack = {}
    if args.load_time:
        # One complete resident expert bank, independent of the number of banks
        # used to keep weights cold on short, repeated forward graphs.
        copies = {
            f"{'down' if stage else 'gate'}-{p[0]}x{p[1]}": capture(
                lambda stage=stage, p=p, data=data: transform(
                    banks[0][stage], p, out=data[0]
                )
            )
            for (stage, p), data in store.items()
        }
        pack = measure(copies, args.rounds, target_us=args.time_us)
    return {
        "seed": seed,
        "copies": len(banks),
        "counts": counts,
        "checks": checks,
        "layouts": variants,
        "us": times,
        "prepare_us": pack,
        "paired": {
            name: {
                **paired(times["row"], values),
                "both_halves": consistent(times["row"], values),
            }
            for name, values in times.items()
            if name != "row"
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panels", nargs="+", default=["64x32"])
    parser.add_argument("--sides", nargs="+", default=["gate", "down", "both"])
    parser.add_argument(
        "--models", nargs="+", choices=list(SHAPES), default=list(SHAPES)
    )
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[1 << i for i in reversed(range(14))]
    )
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--time-us", type=int, default=6500)
    parser.add_argument("--mib", type=int, default=64)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--load-time", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    meta = {
        "device": device(),
        "source": digest(args.source),
        "base": digest(args.base),
        "driver": digest(__file__),
        "packing": digest(Path(__file__).with_name("repack.py")),
        **{k: v for k, v in vars(args).items() if not isinstance(v, Path)},
    }
    table = decisions(args.base)
    mod = load(args.source)
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, meta)
    for model in args.models:
        h, i, e, top = SHAPES[model]
        variants = layouts(table, model, args.panels, args.sides)
        if len(variants) == 1:
            continue
        for m in args.ms:
            if (model, m) in done:
                continue
            plan = table[model, m][1]
            case = matched_inputs(model, m, mib=args.mib, offset=args.offset)
            if not args.offset:
                assert case[-2] == samples(model, m)["counts"]
            r = trial(mod, plan, (m, h, e, i, top), case, variants, args)
            append(args.out, {"model": model, "m": m, "plan": plan, **r})
            print(
                model,
                m,
                len(r["us"]),
                round(median(r["us"]["row"]), 2),
                "paired (%)",
                {s: round(v["saved_pct"], 2) for s, v in r["paired"].items()},
                flush=True,
            )
            del case


if __name__ == "__main__":
    main()
