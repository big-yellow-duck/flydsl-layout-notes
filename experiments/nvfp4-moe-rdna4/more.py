"""Generate follow-up experiments on previously screened prefill tiles."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import RESULTS, SHAPES, append, digest, load
from extensions import candidates
from tune import best, rows


def prepare(args):
    layouts = load(args.sweep).layouts
    meta = {
        "sweep": digest(args.sweep),
        "source": digest(args.source),
        "driver": digest(__file__),
        "kind": args.kind,
        "stripes": args.stripes,
        "first": [digest(p) for p in args.first],
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["stage"] == "gate", tuple(r["config"])) for r in data}
    else:
        append(args.out, meta)
    ranks = best(args.first)
    pending = [
        (model, gate, cfg)
        for model in args.models
        for gate in (True, False)
        for cfg in dict.fromkeys(
            layouts(SHAPES[model], gate, list(candidates(ranks, model, gate)))
        )
        if (model, gate, cfg) not in done
    ]
    print(len(pending), "pending", flush=True)
    if args.stripes:
        import compile_stripes as backend
    else:
        import compile_panels as backend
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=backend.initialize,
        initargs=(args.source,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for j, item in enumerate(pool.map(backend.compile_one, pending)):
            append(args.out, item)
            if j % 25 == 0:
                print(j, item["model"], item["stage"], item["vgpr_count"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--first",
        type=Path,
        nargs="+",
        default=[
            RESULTS / (name + ".jsonl")
            for name in ("shortlist", "combine", "confirmed")
        ],
    )
    parser.add_argument("--models", nargs="+", default=list(SHAPES))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stripes", action="store_true")
    args = parser.parse_args()
    args.kind = args.sweep.stem
    prepare(args)
