"""Specialize more prefill pipelines around fast tile shapes from the first screens."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import torch
from common import RESULTS, SHAPES, append, device, digest, inputs, load
from compile_panels import compile_one, initialize
from panels import proposals, valid
from screen import projection
from tune import rows


def shortlist(paths):
    choices = {}
    for path in paths:
        for row in rows(path):
            if "runs" not in row:
                continue
            key = (row["model"], row["stage"] == "gate", row["m"])
            ranks = choices.setdefault(key, {})
            for run in row["runs"]:
                cfg = tuple(run["config"])
                if len(cfg) == 7:
                    ranks[cfg] = median(run["us"])
    return {k: sorted(v, key=v.get) for k, v in choices.items()}


def options(mode, model, gate, ranked):
    h, i, _, _ = SHAPES[model]
    n, k = (i, h) if gate else (h, i)

    def picks(sizes, count):
        for m in sizes:
            by_geometry = {}
            for cfg in ranked[model, gate, m]:
                by_geometry.setdefault(cfg[:5], cfg)
            yield from list(by_geometry.values())[:count]

    if mode == "pipeline":
        geometries = dict.fromkeys(picks([512, 1024, 2048, 4096, 8192], 3))
        for bm, bn, bk, gm, gn, flags, _ in geometries:
            for mods, unroll in [
                (1, 1),
                (2, 1),
                (3, 1),
                (128, 1),
                (16, 2),
                (17, 2),
                (18, 2),
                (0, 2),
                (64, 1),
                (0, 1),
            ]:
                if mods == 0 and unroll == 1:
                    continue
                layout = (bm, bn, bk, gm, gn, flags | mods, unroll)
                if valid(gate, n, k, layout):
                    yield layout
    elif mode == "geometry":
        tested = set(proposals("issue", gate, n, k)) | set(
            proposals("core", gate, n, k)
        )
        for bm, bn, bk, gm, gn, _, u in proposals("geometry", gate, n, k):
            for flags in [516 if gate else 772]:
                cfg = (bm, bn, bk, gm, gn, flags, u)
                if cfg not in tested:
                    yield cfg
    elif mode == "group":
        for cfg in dict.fromkeys(picks([512, 1024, 2048, 4096, 8192], 5)):
            bm, bn, bk, gm, gn, flags, _ = cfg
            for pack in [0, 512, 1024, 1536]:
                for mask in [0, 256]:
                    alt = (bm, bn, bk, gm, gn, (flags & 255) | pack | mask, 1)
                    if alt not in ranked[model, gate, 8192]:
                        yield alt
    else:
        raise ValueError(mode)


def compile_grids(args, ranked):
    meta = args.out.with_name(args.kind + "-isa.jsonl")
    header = {
        "source": digest(args.source),
        "kind": args.kind,
        "driver": digest(__file__),
    }
    done = set()
    if meta.is_file():
        with meta.open() as f:
            assert json.loads(next(f)) == header
            for row in map(json.loads, f):
                done.add((row["model"], row["stage"] == "gate", tuple(row["config"])))
    else:
        append(meta, header)
    todo = []
    for model in args.models:
        for gate in (True, False):
            for cfg in dict.fromkeys(options(args.kind, model, gate, ranked)):
                if (model, gate, cfg) not in done:
                    todo.append((model, gate, cfg))
    print(len(todo), "new specializations", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(args.source,),
    ) as pool:
        for j, record in enumerate(pool.map(compile_one, todo)):
            append(meta, record)
            if j % 25 == 0:
                print(
                    j,
                    record["model"],
                    record["stage"],
                    record["config"],
                    record["vgpr_count"],
                    flush=True,
                )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("kind", choices=["pipeline", "geometry", "group"])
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
    paths = [RESULTS / f"{s}.jsonl" for s in ("core", "issue")]
    ranked = shortlist(paths)
    if args.compile:
        compile_grids(args, ranked)
        return
    meta = args.out.with_name(args.kind + "-isa.jsonl")
    metadata = rows(meta)
    assert next(metadata)["source"] == digest(args.source)
    included = {
        (r["model"], r["stage"], tuple(r["config"]))
        for r in metadata
        if not any(
            r[k]
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            )
        )
    }
    mod = load(args.source)
    header = {
        "device": device(),
        "source": digest(args.source),
        "isa": digest(meta),
        "driver": digest(__file__),
        "kind": args.kind,
        "rounds": args.rounds,
        "time_us": args.time_us,
    }
    done = set()
    if args.out.is_file():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["m"], r["stage"]) for r in data}
    else:
        append(args.out, header)
    for model in args.models:
        for m in args.ms:
            case = None
            for gate in (True, False):
                stage = "gate" if gate else "down"
                if (model, m, stage) in done:
                    continue
                choices = [
                    c
                    for c in dict.fromkeys(options(args.kind, model, gate, ranked))
                    if (model, stage, c) in included
                ]
                if choices:
                    if case is None:
                        case = inputs(model, m)
                    projection(mod, args, model, m, case, gate, choices)
            del case


if __name__ == "__main__":
    main()
