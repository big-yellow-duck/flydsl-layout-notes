"""Compare panel placement with a size-preserving rearrangement of each byte."""

import argparse
from pathlib import Path
from statistics import median

import bitlayout
import torch
from bitlayout import PLAIN, encode_byte, transfer, validate, with_codes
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
from positions import control
from repack import transform
from tune import rows


def exercise(weight, panel):
    """Check both copy directions, including byte identity and signed zeros."""
    raw = weight[:2]
    out = torch.empty_like(raw)
    for recode in (False, True):
        encoded = encode_byte(raw) if recode else raw
        for view in (PLAIN, panel):
            expected = transform(encoded, view)
            for write in (False, True):
                transfer(raw, out, view, recode=recode, write=write)
                assert torch.equal(out, expected), (recode, view, write)


def choices(pair):
    row = PLAIN, PLAIN
    yield "row", row, (0, 0)
    yield "pack", pair, (0, 0)
    for code in (5, 6, 7):
        both = code, code
        yield f"codes-{code}", row, both
        yield f"both-{code}", pair, both
        yield f"gate-{code}", (pair[0], PLAIN), (code, 0)
        yield f"down-{code}", (PLAIN, pair[1]), (0, code)


def trial(mod, model, m, plan, case, args):
    h, i, e, top = SHAPES[model]
    x, banks, wt, ids, act, counts, seed = case
    assert len(banks) == 1
    raw = banks[0]
    pair = RULES[model]
    cfg = mod.Plan(*plan)
    ref = mod.reference(x, *raw, wt, ids, activation=act)
    scratch = {
        k: torch.empty(s, dtype=t, device=x.device)
        for k, s, t in mod._workspace_spec((m, h, e, i, top), cfg)
    }
    out = torch.empty_like(x)
    stored = {}
    factors = raw[4] * 64, raw[5] * 64
    preparation = {}
    for stage, layout in enumerate(pair):
        base = raw[stage]
        exercise(base, layout)
        stored[stage, PLAIN, False] = base
        for view, bits in ((PLAIN, True), (layout, True), (layout, False)):
            output = torch.empty_like(base)
            stored[stage, view, bits] = output
            transfer(base, output, view, recode=bits)
            if args.prep and m == args.ms[0]:
                for write in (False, True):
                    name = f"{stage}-{view[0]}x{view[1]}-{int(bits)}-{int(write)}"
                    preparation[name] = capture(
                        lambda x=base, y=output, v=view, b=bits, w=write: transfer(
                            x, y, v, recode=b, write=w
                        )
                    )
    graphs = {}
    checks = {}
    configs = {}
    for label, views, methods in choices(pair):
        config = with_codes(plan, views, methods)
        current = mod.Plan(*config)
        inputs = [
            stored[j, v, bool(c)]
            for j, (v, c) in enumerate(zip(views, methods, strict=True))
        ]
        inputs.extend(raw[2:4])
        inputs.extend(
            factors[j] if c >= 6 else raw[4 + j] for j, c in enumerate(methods)
        )

        def call(inputs=inputs, current=current):
            mod.moe_nvfp4(
                x,
                *inputs,
                wt,
                ids,
                activation=act,
                out=out,
                workspace=scratch,
                config=current,
            )

        out.fill_(float("nan"))
        graphs[label] = capture(call)
        checks[label] = error(out, ref)
        configs[label] = config
    times = measure(graphs, args.rounds, target_us=args.time_us)
    prepare = (
        measure(preparation, args.rounds, target_us=args.time_us) if preparation else {}
    )
    return {
        "model": model,
        "m": m,
        "seed": seed,
        "counts": counts,
        "configs": configs,
        "panels": pair,
        "us": times,
        "checks": checks,
        "prepare_us": prepare,
        "paired": {
            k: {
                **paired(times["row"], samples),
                "both_halves": consistent(times["row"], samples),
            }
            for k, samples in times.items()
            if k != "row"
        },
        "versus_panel": {
            k: {
                **paired(times["pack"], samples),
                "both_halves": consistent(times["pack"], samples),
            }
            for k, samples in times.items()
            if k.startswith("both-")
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
        "--ms", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192]
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--time-us", type=int, default=6900)
    parser.add_argument("--prep", action="store_true")
    args = parser.parse_args()
    validate()
    header = {
        "device": device(),
        "source": digest(args.source),
        "base": digest(args.base),
        "driver": digest(__file__),
        "encoding": digest(bitlayout.__file__),
        **{k: v for k, v in vars(args).items() if not isinstance(v, Path)},
    }
    done = set()
    if args.out.exists():
        stream = rows(args.out)
        assert next(stream) == header
        done = {(r["model"], r["m"]) for r in stream}
    else:
        append(args.out, header)
    mod = load(args.source)
    table = decisions(args.base)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            plan = table[model, m][1]
            plan = control(plan) or plan
            case = matched_inputs(model, m, mib=256, offset=args.offset)
            if not args.offset:
                assert case[-2] == samples(model, m)["counts"]
            record = trial(mod, model, m, plan, case, args)
            append(args.out, record)
            winner = min(record["us"], key=lambda name: median(record["us"][name]))
            print(
                model,
                m,
                winner,
                {
                    k: round(v["saved_pct"], 3)
                    for k, v in record["versus_panel"].items()
                },
                flush=True,
            )
            del case


if __name__ == "__main__":
    main()
