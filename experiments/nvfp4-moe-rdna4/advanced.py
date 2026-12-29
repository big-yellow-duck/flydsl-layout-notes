"""Screen variants of the best single-buffer panels after filtering spills on the CPU."""

import argparse
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, inputs, load
from compile_panels import compile_one, initialize
from panels import valid
from refine import shortlist
from screen import projection
from tune import down_exclusion, rows


def configurations(kind, model, gate, ranked):

    def fastest(count):
        for m in (512, 1024, 2048, 4096, 8192):
            bins = {}
            for tile in ranked[model, gate, m]:
                bins.setdefault(tile[:5], tile)
            yield from list(bins.values())[:count]

    for bm, bn, bk, gm, gn, flags, _ in dict.fromkeys(fastest(3)):

        def proposal(step, modifier, bm=bm, bn=bn, gm=gm, gn=gn, flags=flags):
            return bm, bn, step, gm, gn, (flags | 4) | modifier, 1

        if kind == "wide":
            for mod in [
                2048,
                4096,
                6144,
                8192,
                8192 + 6144,
                16384 + 6144,
                24576 + 6144,
            ]:
                yield proposal(bk, mod)
            if bk == 64:
                for mod in (0, 2048, 4096, 6144):
                    if (2 * gn // 16 * (2 if gate else 1)) % 4 and mod & 4096:
                        continue
                    yield proposal(32, mod)
        elif kind == "cluster":
            for extra in (0, 6144):
                for span in (32768, 65536, 98304):
                    yield proposal(bk, extra + span)
        else:
            raise ValueError(kind)


def prepare(args, ranked):
    header = {
        "source": digest(args.source),
        "kind": args.kind,
        "driver": digest(__file__),
    }
    done = set()
    if args.meta.is_file():
        data = rows(args.meta)
        assert next(data) == header
        for row in data:
            done.add((row["model"], row["stage"] == "gate", tuple(row["config"])))
    else:
        append(args.meta, header)
    todo = []
    for model in args.models:
        h, i, _, _ = SHAPES[model]
        for gate in (True, False):
            n, k = (i, h) if gate else (h, i)
            for cfg in dict.fromkeys(configurations(args.kind, model, gate, ranked)):
                if (model, gate, cfg) not in done and valid(gate, n, k, cfg):
                    todo.append((model, gate, cfg))
    print(len(todo), "new specializations", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(args.source,),
    ) as pool:
        for j, r in enumerate(pool.map(compile_one, todo)):
            append(args.meta, r)
            if j % 25 == 0:
                print(
                    j, r["model"], r["stage"], r["config"], r["vgpr_count"], flush=True
                )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("kind")
    parser.add_argument("out", type=Path)
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument(
        "--ms", nargs="+", type=int, default=[512, 1024, 2048, 4096, 8192]
    )
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--time-us", type=int, default=1850)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.meta = args.out.with_name(args.kind + "-isa.jsonl")
    if args.compile:
        paths = [RESULTS / f"{k}.jsonl" for k in ("core", "issue")]
        prepare(args, shortlist(paths))
        return
    options = defaultdict(list)
    data = rows(args.meta)
    assert next(data)["source"] == digest(args.source)
    blocked = []
    for r in data:
        tile = r["config"]
        if r["stage"] == "down" and (
            reason := down_exclusion(SHAPES[r["model"]], tile)
        ):
            blocked.append([r["model"], r["stage"], tile, reason])
            continue
        # A broadcast from the opposite half-wave needs the producer alive,
        # including on the final row. Keep stores masked for that mode.
        if len(tile) == 7 and ((tile[6] >> 14) & 3) == 1 and not tile[5] & 256:
            continue
        if not any(
            r[k]
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            )
        ):
            options[r["model"], r["stage"]].append(tuple(r["config"]))
    header = {
        "device": device(),
        "source": digest(args.source),
        "isa": digest(args.meta),
        "driver": digest(__file__),
        "kind": args.kind,
        "rounds": args.rounds,
        "time_us": args.time_us,
    }
    if blocked:
        header["blocked"] = blocked
    done = set()
    if args.out.is_file():
        previous = rows(args.out)
        assert next(previous) == header
        done = {(r["model"], r["m"], r["stage"]) for r in previous}
    else:
        append(args.out, header)
    module = load(args.source)
    for model in args.models:
        for m in args.ms:
            case = None
            for gate in (True, False):
                stage = "gate" if gate else "down"
                if (model, m, stage) in done:
                    continue
                choices = options[model, stage]
                if choices:
                    if case is None:
                        case = inputs(model, m)
                    projection(module, args, model, m, case, gate, choices)
            del case


if __name__ == "__main__":
    main()
