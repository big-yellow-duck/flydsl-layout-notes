"""Tune tiny decode with the same stored weights chosen once for prefill."""

import argparse
from pathlib import Path
from statistics import median

import lane_tiles as lt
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
from locked_layout import RULES
from pack_grid import adapted, banks_for
from repack import prepare
from tune import restore, rows


def stream(path):
    records = rows(path)
    next(records)
    return records


def select(model, m, screen, top):
    g, d, _, _ = lt.packed(lt.native_pair(model), model)
    if not screen:
        return [g], [d]
    left, right = [g], [d]
    data = [r for r in screen if r["model"] == model]
    group = min(data, key=lambda row: abs(m.bit_length() - row["m"].bit_length()))
    for trial in sorted(
        (r for r in group["runs"] if r["kind"] == "lane"), key=lambda r: median(r["us"])
    ):
        a, b, direct, _ = restore(trial["plan"])
        assert direct and a[3] < 0 and b[0] == 0
        if len(left) <= top and a not in left:
            left.append(a)
        if len(right) <= top and b not in right:
            right.append(b)
    return left, right


def variants(model, m, base, eligible, screen, top):
    yield "raw", base
    yield "panels", prepare(base, *RULES[model])
    left, right = select(model, m, screen, top)
    for a in left:
        for b in right:
            yield "lane", (a, b, True, 0)
    if not screen:
        for gate, _, plan in lt.cases(model):
            if (model, plan[0 if gate else 1]) in eligible:
                yield "lane", plan
    elif base[0][0] == 1 and base[0][3] < 0 and base[1][0] == 0:
        original = prepare(base, *RULES[model])
        for a in left:
            yield "lane", (a, original[1], True, 0)
        for b in right:
            yield "lane", (original[0], b, True, 0)


def trial(mod, model, m, case, options, args):
    h, i, e, top = SHAPES[model]
    x, banks, wt, ids, act, counts, seed = case
    ref = mod.reference(x, *banks[0], wt, ids, activation=act)
    out = torch.empty_like(x)
    prepared = banks_for(banks, {"one": RULES[model]})
    materialized = [
        adapted(bank, prepared, j, RULES[model], False) for j, bank in enumerate(banks)
    ]
    pool = {}
    graphs = {}
    checks = {}
    for kind, layout in dict.fromkeys(options):
        cfg = mod.Plan(*layout)
        active = banks if kind == "raw" else materialized
        workspace = {}
        for key, shape, dtype in mod._workspace_spec((m, h, e, i, top), cfg):
            if (key, shape, dtype) not in pool:
                pool[key, shape, dtype] = torch.empty(
                    shape, device=x.device, dtype=dtype
                )
            workspace[key] = pool[key, shape, dtype]

        def run(workspace=workspace, active=active, cfg=cfg):
            for bank in active:
                mod.moe_nvfp4(
                    x,
                    *bank,
                    wt,
                    ids,
                    activation=act,
                    config=cfg,
                    workspace=workspace,
                    out=out,
                )

        out.fill_(float("nan"))
        graph = capture(run)
        try:
            checks[kind, layout] = error(out, ref)
        except AssertionError as exc:
            print("wrong", model, m, kind, layout, flush=True)
            raise AssertionError((model, m, kind, layout)) from exc
        graphs[kind, layout] = graph
    us = measure(
        graphs, args.rounds, target_us=args.time_us, copies=len(banks), warmup_us=5000
    )
    raw = next(values for (name, _), values in us.items() if name == "raw")
    return {
        "model": model,
        "m": m,
        "seed": seed,
        "counts": counts,
        "copies": len(banks),
        "panels": RULES[model],
        "runs": [
            {
                "kind": k,
                "plan": p,
                "check": checks[k, p],
                "us": values,
                "paired": {
                    **paired(raw, values),
                    "both_halves": consistent(raw, values),
                },
            }
            for (k, p), values in us.items()
        ],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("isa", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--top", type=int, default=6)
    parser.add_argument(
        "--models", choices=list(SHAPES), nargs="+", default=list(SHAPES)
    )
    parser.add_argument("--ms", type=int, nargs="+", default=[1, 8, 16])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--time-us", type=int, default=3400)
    parser.add_argument("--mib", type=int, default=64)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    table = decisions(args.base)
    mod = load(args.source)
    data = rows(args.isa)
    meta = next(data)
    assert meta["source"] == digest(args.source) and meta["sweep"] == digest(
        lt.__file__
    )
    eligible = {
        (r["model"], tuple(r["tile"]))
        for r in data
        if not r["scratch"] and not r["spill"]
    }
    screen = list(stream(args.screen)) if args.screen else None
    header = {
        "device": device(),
        "driver": digest(__file__),
        **{
            k: (digest(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
            if k != "out"
        },
    }
    done = set()
    if args.out.exists():
        records = rows(args.out)
        assert next(records) == header
        done = {(r["model"], r["m"]) for r in records}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            options = variants(model, m, table[model, m][1], eligible, screen, args.top)
            case = matched_inputs(model, m, mib=args.mib, offset=args.offset)
            if not args.offset:
                assert case[-2] == samples(model, m)["counts"]
            record = trial(mod, model, m, case, options, args)
            append(args.out, record)
            costs = [
                round(
                    min(median(r["us"]) for r in record["runs"] if r["kind"] == name), 2
                )
                for name in ("raw", "panels", "lane")
            ]
            print(model, m, len(record["runs"]), costs, flush=True)
            del case
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
