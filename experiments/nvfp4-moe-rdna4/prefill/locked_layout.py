"""Test a fixed expert storage rule across placements, captures and prompt sizes."""

import argparse
from pathlib import Path
from statistics import median

import bitlayout
import torch
from bitlayout import PLAIN, encode_byte, transfer, with_codes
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
from positions import control
from repack import transform
from tune import interleaved_graphs, rows

# Pick the largest minimum paired gain among candidates that won both halves
# at all six prefill sizes in fixed.jsonl. Unit of K is one logical weight.
RULES = {
    "Qwen4": ((16, 32), (32, 64)),
    "Qwen3": ((16, 32), (64, 64)),
    "Qwen3.8": ((64, 64), (64, 64)),
    "Inkling": ((16, 32), (64, 64)),
    "Gemma4": ((64, 32), (64, 32)),
}


def freeze(path):
    data = rows(path)
    next(data)
    batches = {name: [] for name in SHAPES}
    for r in data:
        batches[r["model"]].append(r)
    for name, records in batches.items():
        assert sorted(r["m"] for r in records) == [256, 512, 1024, 2048, 4096, 8192]
        score = {}
        for label, layout in records[0]["layouts"].items():
            if label == "row":
                continue
            results = [r["paired"][label] for r in records]
            if all(r["both_halves"] for r in results):
                score[tuple(map(tuple, layout))] = min(t["saved_pct"] for t in results)
        assert RULES[name] == max(score, key=score.get), (name, score)


def compare(raw, packed, count):
    return {
        **paired(raw, packed),
        "both_halves": consistent(raw, packed),
        "by_capture": [paired(raw[j::count], packed[j::count]) for j in range(count)],
    }


def trial(module, plan, layout, model, m, case, args):
    h, i, e, top = SHAPES[model]
    x, banks, wt, ids, act, counts, seed = case
    out = torch.empty_like(x)
    ref = module.reference(x, *banks[0], wt, ids, activation=act)
    before = [tuple(bank) for bank in banks]
    after = [
        (torch.empty_like(bank[0]), torch.empty_like(bank[1]), *bank[2:])
        for bank in banks
    ]
    pair = module.Plan(*with_codes(plan, layout, (args.code,) * 2))
    recode = bool(args.code and not args.same_code)
    if args.same_code:
        # The direct comparison of row and panel order holds the byte
        # encoding constant. Replace the row weights after computing the
        # reference from the untouched checkpoint. No additional copy
        # survives into timing or graph capture.
        for raw, temp in zip(before, after, strict=True):
            for k in range(2):
                transfer(raw[k], temp[k], PLAIN, recode=True, write=True)
                for src, dst in zip(raw[k].split(32), temp[k].split(32), strict=True):
                    assert torch.equal(encode_byte(src), dst)
                raw[k].copy_(temp[k])
        ordinary = module.Plan(*with_codes(plan, (PLAIN, PLAIN), (args.code,) * 2))
    else:
        ordinary = module.Plan(*plan)
    spec = module._workspace_spec((m, h, e, i, top), ordinary)
    assert spec == module._workspace_spec((m, h, e, i, top), pair)
    scratch = {n: torch.empty(s, device=x.device, dtype=d) for n, s, d in spec}
    # The same two addresses trade roles. A and B supply identical scale,
    # router and activation addresses. The two representations have equal size.
    records = []
    for position in range(2):
        if position:
            for raw, packed in zip(before, after, strict=True):
                for s in range(2):
                    packed[s].copy_(raw[s])
            before, after = after, before

        def convert(j=0, raw=before, packed=after):
            for k in range(2):
                if args.fast_copy:
                    transfer(
                        raw[j][k],
                        packed[j][k],
                        layout[k],
                        recode=recode,
                        write=True,
                    )
                else:
                    transform(raw[j][k], layout[k], out=packed[j][k])

        for j in range(len(banks)):
            convert(j)
        for k in range(2):
            # Verify the complete transfer. Chunk the elementwise arithmetic
            # to bound peak memory for the 512-expert checkpoint.
            restored = transform(after[0][k], layout[k], inverse=True)
            for src, dst in zip(
                before[0][k].split(32), restored.split(32), strict=True
            ):
                assert torch.equal(encode_byte(src) if recode else src, dst)
            del restored, src, dst
        choices = {"row": (before, ordinary), "load": (after, pair)}
        graphs = {}
        checks = {}
        for name in reversed(choices) if position else choices:
            active, cfg = choices[name]

            def run(active=active, cfg=cfg):
                for bank in active:
                    module.moe_nvfp4(
                        x,
                        *bank,
                        wt,
                        ids,
                        activation=act,
                        workspace=scratch,
                        config=cfg,
                        out=out,
                    )

            graphs[name] = []
            checks[name] = []
            for _ in range(args.captures):
                out.fill_(float("nan"))
                graphs[name].append(capture(run))
                checks[name].append(error(out, ref))
        us = interleaved_graphs(
            graphs, args.captures, args.rounds, args.time_us, len(banks)
        )
        comparison = compare(us["row"], us["load"], args.captures)
        record = {"us": us, "checks": checks, "paired": comparison}
        if m >= 256 and args.fresh:

            def fresh(after=after, convert=convert):
                for j, bank in enumerate(after):
                    convert(j)
                    module.moe_nvfp4(
                        x,
                        *bank,
                        wt,
                        ids,
                        activation=act,
                        workspace=scratch,
                        config=pair,
                        out=out,
                    )

            out.fill_(float("nan"))
            call = capture(fresh)
            record["fresh_check"] = error(out, ref)
            prep = capture(convert)
            times = measure(
                {
                    "row": graphs["row"][0],
                    "fresh": call,
                    "load": graphs["load"][0],
                    "convert": prep,
                },
                args.rounds,
                target_us=args.time_us,
            )
            assert len(banks) == 1
            record["fresh_us"] = times
            record["fresh_paired"] = compare(times["row"], times["fresh"], 1)
            saving = comparison["old_us"] - comparison["new_us"]
            record["break_even_calls"] = (
                int(median(times["convert"]) // saving) + 1 if saving > 0 else None
            )
        records.append(record)
        del graphs, choices
    return {
        "model": model,
        "m": m,
        "plan": plan,
        "layout": layout,
        "copies": len(banks),
        "seed": seed,
        "counts": counts,
        "locations": records,
        "win": all(r["paired"]["both_halves"] for r in records),
        "capture_win": all(
            t["pass"] for r in records for t in r["paired"]["by_capture"]
        ),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("training", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--models", choices=list(SHAPES), nargs="+", default=list(SHAPES)
    )
    parser.add_argument(
        "--ms", type=int, nargs="+", default=[1 << p for p in reversed(range(14))]
    )
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--captures", type=int, default=3)
    parser.add_argument("--time-us", type=int, default=8600)
    parser.add_argument("--offset", type=int, default=911)
    parser.add_argument("--mib", type=int, default=256)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--preserve-overlap", action="store_true")
    parser.add_argument("--fast-copy", action="store_true")
    parser.add_argument("--code", type=int, choices=(0, 5), default=0)
    parser.add_argument("--no-panels", action="store_true")
    parser.add_argument(
        "--same-code",
        action="store_true",
        help="Compare resident row and panel order using the same encoded bytes",
    )
    args = parser.parse_args()
    if args.same_code and (args.no_panels or not args.code or args.fresh):
        parser.error("Use --same-code with --code 5 and resident panels")
    if args.no_panels and not args.code:
        parser.error("Use a different encoding for the row to row control")
    if args.code:
        bitlayout.validate()
        args.fast_copy = True
    freeze(args.training)
    header = {
        "source": digest(args.source),
        "base": digest(args.base),
        "device": device(),
        "training": digest(args.training),
        "encoding": digest(bitlayout.__file__),
        "driver": digest(__file__),
        **{k: v for k, v in vars(args).items() if not isinstance(v, Path)},
    }
    table = decisions(args.base)
    module = load(args.source)
    done = set()
    if args.out.exists():
        stream = rows(args.out)
        assert next(stream) == header
        done = {(r["model"], r["m"]) for r in stream}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            plan = table[model, m][1]
            if not args.preserve_overlap:
                plan = control(plan) or plan
            case = matched_inputs(model, m, mib=args.mib, offset=args.offset)
            if not args.offset:
                assert case[-2] == samples(model, m)["counts"]
            layout = (PLAIN, PLAIN) if args.no_panels else RULES[model]
            record = trial(module, plan, layout, model, m, case, args)
            append(args.out, record)
            print(
                model,
                m,
                record["win"],
                record["capture_win"],
                [round(r["paired"]["saved_pct"], 3) for r in record["locations"]],
                flush=True,
            )
            del case
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
