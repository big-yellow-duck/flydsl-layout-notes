"""Trim 48 to 96 row wave tiles around the most common expert counts."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import product
from pathlib import Path

import compile_panels
from ablate import unique
from common import RESULTS, SHAPES, append, digest
from confirm import decisions
from extensions import OUTPUT
from occupancy import compile_limited
from panels import valid
from rank import unique as distinct
from tune import rows

CASES = {
    "Qwen4": (2048, 4096),
    "Qwen3": (1024, 2048),
    "Qwen3.8": (4096, 8192),
    "Inkling": (1024, 2048),
    "Gemma4": (1024, 2048),
}


def heights(mean):
    # One descriptor near the mean, or two for the longer prompts.
    for bm, gm in (
        (64, 64),
        (80, 80),
        (96, 48),
        (96, 96),
        (128, 64),
        (144, 48),
        (160, 80),
        (192, 64),
        (192, 96),
    ):
        if mean <= bm <= mean + 64 or mean - 16 <= bm < mean:
            yield bm, gm


def thresholds(gm):
    yield 0
    # Test the nearest smaller 16-row fragment, then two cutoffs.
    high = gm // 16 + 1
    yield high
    if gm == 64:
        yield high + 4
        yield high - 1


def tile(gate, bm, gm, bk, code, style, output=0):
    # Codes 4 to 7 emit one short path. Codes 9 to 11 handle two heights.
    # Ordinary tiles still use the same cutoff field in their public layout.
    bn, gn = (64, 16) if gate or gm >= 80 else (128, 32)
    flags = 4 | 256 | 512 | 4096 | output | ((code & 3) << 57)
    u = 1 | ((code >> 2) << 124)
    if style == 0:
        flags |= 5 << 30
        u |= 2 << 44
    else:
        flags |= 45 << 30
        u |= (7 << 44) | ((12 if style == 1 else 0) << 39)
    if gate:
        flags |= (79 if style else 3) << 47
    else:
        flags |= (0 if style else 4) << 47
        u |= (1 + (style % 2)) << 14
        if style and gn >= 32:
            u |= 1 << 27
    return bm, bn, bk, gm, gn, flags, u


def candidates(model, m, anchor):
    h, i, e, top = SHAPES[model]
    left, right, _, post = anchor
    for gate, (n, k) in ((True, (i, h)), (False, (h, i))):
        output = 0 if gate else right[5] & OUTPUT
        for bm, gm in heights(m * top // e):
            for bk, style in ((64, 0), (64, 1), (128, 1), (128, 2)):
                if gm > 64 and bk == 128:
                    continue
                for code in thresholds(gm):
                    cfg = tile(gate, bm, gm, bk, code, style, output)
                    if valid(gate, n, k, cfg):
                        yield (
                            (cfg, right, False, post)
                            if gate
                            else (left, cfg, False, post)
                        )


def requested(table):
    for model, sizes in CASES.items():
        for m in sizes:
            anchor = table[model, m][1]
            for gate, down, _, _ in candidates(model, m, anchor):
                if gate != anchor[0]:
                    yield model, True, gate
                if down != anchor[1]:
                    yield model, False, down


@cache
def accepted():
    data = rows(RESULTS / "trimming-isa.jsonl")
    next(data)
    return {
        (r["model"], r["stage"] == "gate", tuple(r["config"]))
        for r in data
        if not any(
            r[k]
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            )
        )
    }


def options(table, model, m, *trials):
    if m not in CASES[model]:
        return
    anchor = table[model, m][1]
    if not trials:
        usable = accepted()
        choices = (
            p
            for p in candidates(model, m, anchor)
            if all(
                a == b or (model, j == 0, a) in usable
                for j, (a, b) in enumerate(zip(p[:2], anchor[:2], strict=True))
            )
        )
        yield from unique(model, m, choices)
        return
    plans = trials[0][model, m]
    gate, down, _, post = anchor
    left = distinct((p[0] for p in plans if p[0] != gate), 7)
    right = distinct((p[1] for p in plans if p[1] != down), 7)
    yield from unique(model, m, ((a, b, False, post) for a, b in product(left, right)))


def probes(model):
    for gm in (48, 64):
        for code in thresholds(gm):
            if code:
                yield (
                    "trim wave rows",
                    tile(True, gm, gm, 64, code, 0),
                    tile(False, gm, gm, 64, code, 1),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    header = {
        "source": digest(args.source),
        "driver": digest(__file__),
        "table": digest(args.base),
        "kind": "trimming",
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == header
        done = {(r["model"], r["stage"] == "gate", tuple(r["config"])) for r in data}
    else:
        append(args.out, header)
    jobs = [p for p in dict.fromkeys(requested(decisions(args.base))) if p not in done]
    print(len(jobs), "pending", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=compile_panels.initialize,
        initargs=(args.source,),
    ) as pool:
        for j, record in enumerate(pool.map(compile_limited, jobs)):
            append(args.out, record)
            if j % 50 == 0:
                print(
                    j,
                    record["model"],
                    record["stage"],
                    record["vgpr_count"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
