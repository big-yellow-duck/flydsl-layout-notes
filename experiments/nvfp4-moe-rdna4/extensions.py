"""Screen changes to the staged kernel, then recheck promising full compositions."""

import argparse
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from common import RESULTS, SHAPES, append, device, digest, load, matched_inputs
from compare import samples
from compile_panels import compile_one, initialize
from confirm import decisions
from panels import valid
from rank import canonical, projections, unique
from tune import best, rows, variants

PROMPTS = (256, 512, 1024, 2048, 4096, 8192)
OUTPUT = 1023 << 17
BANDS = 2047 << 36


def candidates(rank, model, gate):
    """Keep the best distinct tiles across prompt sizes. Reset output slicing."""
    by_size = {}
    for m in PROMPTS:
        proposals = []
        for plan in rank.get((model, m), []):
            cfg = plan[int(not gate)]
            if len(cfg) != 7:
                continue
            bm, bn, bk, gm, gn, flags, unroll = cfg
            if flags & (32 | 1 << 54):
                continue
            props = bm, bn, bk, gm, gn, flags & ~(OUTPUT | BANDS), unroll
            proposals.append(props)
        # Preserve the order of the fastest occurrences, including repeated tiles.
        keep = {}
        for p in proposals:
            keep.setdefault(p[:5], p)
        by_size[m] = list(keep.values())
    seen = set()
    for nth in range(6):
        for m in reversed(PROMPTS):
            if len(by_size[m]) <= nth:
                continue
            layout = by_size[m][nth]
            if layout[:5] not in seen:
                yield layout
                seen.add(layout[:5])


def layouts(kind, model, gate, ranks):
    h, i, _, _ = SHAPES[model]
    n, k = (i, h) if gate else (h, i)
    pool = list(candidates(ranks, model, gate))
    if kind == "duo":
        for bm, bn, bk, gm, gn, f, u in pool[:9]:
            if bk < 64 or f & 129:
                continue
            # Stage adjacent K16 steps in 128-bit operands. Try the
            # combinations separately to gauge register pressure.
            for basis in (0, 1, 2, 3):
                for pair in (1, 2, 3):
                    flags = (f & ~(3 << 13)) | 2052 | (basis << 13) | (pair << 59)
                    cfg = bm, bn, bk, gm, gn, flags, u
                    if valid(gate, n, k, cfg):
                        yield cfg
    else:
        raise ValueError(kind)


def prepare(args):
    meta = {
        "source": digest(args.source),
        "driver": digest(__file__),
        "kind": args.kind,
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
        for cfg in dict.fromkeys(layouts(args.kind, model, gate, ranks))
        if (model, gate, cfg) not in done
    ]
    print(len(pending), "pending", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize,
        initargs=(args.source,),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for j, item in enumerate(pool.map(compile_one, pending)):
            append(args.out, item)
            if j % 25 == 0:
                print(j, item["model"], item["stage"], item["vgpr_count"], flush=True)


def carry_store(candidate, original):
    """Try the incumbent BF16 write hint on a new panel with its own loads."""
    if len(original) == 7 and len(candidate) == 7:
        hint = original[6] & (7 << 44)
        if hint:
            return (
                *candidate[:5],
                candidate[5] | 256,
                (candidate[6] & ~(7 << 44)) | hint,
            )
    return candidate


def options(model, m, base, probes):
    g, d, direct, post = base
    assert not direct
    h = SHAPES[model][0]
    yield base
    gates = probes[model, m, "gate"]
    downs = probes[model, m, "down"]
    for cfg in gates[:6]:
        yield cfg, d, False, post
    for cfg in downs[:6]:
        yield g, cfg, False, post
    # Projection screens run the original variants. A new tile can also
    # benefit from the measured store policy when its reader is in the graph.
    for cfg in gates[:3]:
        yield carry_store(cfg, g), d, False, post
    for cfg in downs[:3]:
        yield g, carry_store(cfg, d), False, post
    # Apply known output layouts only where reduction sees the same format.
    if len(d) == 7 and d[5] & OUTPUT and not d[5] & (1 << 54):
        width = h // ((d[5] >> 21) % 64 or 1)
        for cfg in downs[:5]:
            if width % cfg[1]:
                continue
            flag = cfg[5] | (d[5] & OUTPUT)
            sliced = *cfg[:5], flag, cfg[6]
            yield g, sliced, False, post
            yield g, carry_store(sliced, d), False, post
    for gate in gates[:3]:
        for down in downs[:3]:
            yield gate, down, False, post
    for key, group in enumerate([gates, downs]):
        # Ensure all fast tile shapes reach at least one full validation.
        for dims in unique((v[:5] for v in group), 5):
            cfg = next(v for v in group if v[:5] == dims)
            yield (g, cfg, False, post) if key else (cfg, d, False, post)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("kind")
    parser.add_argument("out", type=Path)
    parser.add_argument("--compile", action="store_true")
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
    parser.add_argument("--ms", nargs="+", type=int, default=PROMPTS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stages", type=Path)
    parser.add_argument("--base", type=Path, default=RESULTS / "chosen.jsonl")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--time-us", type=int, default=5300)
    args = parser.parse_args()
    if args.compile:
        prepare(args)
        return
    source = load(args.source)
    baseline = decisions(args.base)
    stages = args.stages or RESULTS / (args.kind + ".jsonl")
    assert next(rows(stages))["source"] == digest(args.source)
    probes = projections([stages])
    meta = {
        "device": device(),
        "driver": digest(__file__),
        "source": digest(args.source),
        "base": digest(args.base),
        "stages": digest(stages),
        "time_us": args.time_us,
        "rounds": args.rounds,
        "mib": 256,
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["m"]) for r in data}
    else:
        append(args.out, meta)
    for model in args.models:
        for m in args.ms:
            if (model, m) in done:
                continue
            old = baseline[model, m][1]
            plans = list(dict.fromkeys(map(canonical, options(model, m, old, probes))))
            case = matched_inputs(model, m, mib=256)
            assert case[-2] == samples(model, m)["counts"]
            random.Random(case[-1]).shuffle(plans)
            record = variants(source, model, m, case, plans, args.rounds, args.time_us)
            append(args.out, record)
            del case


if __name__ == "__main__":
    main()
