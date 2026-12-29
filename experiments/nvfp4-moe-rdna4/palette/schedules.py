"""Retune the gate on identical native and prepared schedule choices."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import torch
from common import append, digest

from cases import ROOT, layouts
from instructions import compile_one
from wmma_isa import blocked

KINDS = ("inline", "scale", "scale-buffer", "expert", "expert-buffer")
SIZES = (1, 2, 4, 8)


def vary(model):
    # Start with both incumbent gate layouts and vary one behavior at a time.
    # A native tile spans a whole wave along K, with one or two output pairs.
    for key in (1, 8) if model == "Qwen4" else (1,):
        a, v, sub, mode = layouts(model, key)[0].gate
        assert (a, v, sub) == (1, 1, 32)
        f = abs(mode) - 1
        yield a, v, sub, mode
        # Nibble extraction and the position of the compensating power of two.
        for code, early in product(range(8), range(2)):
            t = (f & ~(7 << 28)) | code << 28
            if early:
                t |= 1 << 18
            yield a, v, sub, -(t + 1)
        # Try cache hints for the scales and weights independently.
        for w, s in product((0, 1, 3, 5), (0, 1, 3, 5)):
            t = (f & ~(63 << 10)) | w << 10 | s << 13
            yield a, v, sub, -(t + 1)
        for bit in (0, 1, 6, 8, 9, 16, 17, 18, 31):
            yield a, v, sub, -((f ^ (1 << bit)) + 1)
        for group in (1, 2, 3, 5, 6, 7, 8, 11, 16, 19):
            yield a, v, sub, -((f | group << 34) + 1)
        for layout, vec, before in product(range(5), (1, 2), range(3)):
            h = layout << 3 if layout < 4 else 1 << 17
            u = (0, 1 << 18, 3 << 18)[before]
            t = (f & ~((3 << 3) | (1 << 17))) | h | u
            yield a, vec, sub, -(t + 1)


def cases(model="Qwen4"):
    return list(dict.fromkeys(vary(model)))


def compile_gate(job):
    model, code, tile, kind = job
    tag = kind.split("-")[0]
    r = compile_one(
        (
            (model, True, tile, tag, "-buffer" in kind),
            SIZES if model == "Qwen4" else (1,),
        )
    )
    return {**r, "index": code, "kind": kind}


def eligible(source):
    with source.open() as f:
        info = next(map(json.loads, f))
        data = list(map(json.loads, f))
    assert info["count"] == len(data)
    # A table is eligible only if the corresponding inline policy also fits.
    inline = {r["index"] for r in data if r["kind"] == "inline" and not blocked(r)}
    seen = set()
    for r in data:
        if r["index"] not in inline or blocked(r):
            continue
        uid = (r["kind"], r["isa_sha256"])
        if uid not in seen:
            seen.add(uid)
            yield r


def strips():
    """Cross the short strips, cache hints and prefetch from the M = 8 screen."""
    earlier = set(cases())
    for strip, vec, cache, prefetch in product((1, 2), (1, 2), (3, 5), (0, 1)):
        policy = 1 | strip << 3 | cache << 10 | prefetch << 18 | 1 << 31
        variants = [policy, policy ^ (1 << 31), policy | 256, policy | (1 << 16)]
        variants.extend(policy | (group << 34) for group in (2, 3, 7, 8, 11))
        variants.extend(policy | (c << 28) for c in (1, 2, 3, 5, 6))
        variants.extend(policy | (c << 13) for c in (1, 3, 5))
        if prefetch:
            variants.append(policy | (1 << 19))
        for flags in variants:
            t = 1, vec, 32, -(flags + 1)
            if t not in earlier:
                yield t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--model", choices=("Qwen4", "Qwen3.8"), default="Qwen4")
    p.add_argument("--strips", action="store_true")
    args = p.parse_args()
    if args.strips and args.model != "Qwen4":
        p.error("The extended strip search targets Qwen4 only")
    tiles = list(dict.fromkeys(strips())) if args.strips else cases(args.model)
    jobs = [
        (args.model, j, t, q)
        for j, t in enumerate(tiles, len(cases()) if args.strips else 0)
        for q in KINDS
        if not (q.startswith("expert") and args.strips and ((-t[3] - 1) >> 28) & 7)
    ]
    meta = {
        "source": digest(ROOT / "direct.py"),
        "driver": digest(__file__),
        "arch": "gfx1201",
        "count": len(jobs),
        "model": args.model,
    }
    done = 0
    if args.out.is_file():
        with args.out.open() as f:
            assert next(map(json.loads, f)) == meta
            done = sum(1 for _ in f)
    else:
        append(args.out, meta)
    torch.set_num_threads(1)
    print(len(jobs), "policies", done, "cached", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, r in enumerate(pool.map(compile_gate, jobs[done:]), 1 + done):
            append(args.out, r)
            if i % 100 == 0 or i == len(jobs):
                print("compiled", i, flush=True)
    print(sum(1 for _ in eligible(args.out)), "unique policies", flush=True)


if __name__ == "__main__":
    main()
