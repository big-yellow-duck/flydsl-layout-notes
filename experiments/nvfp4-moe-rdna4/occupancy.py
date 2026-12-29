"""Tune compiler occupancy on already measured full-layer layouts."""

import argparse
import hashlib
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import compile_panels
import torch
from common import RESULTS, SHAPES, append, digest
from confirm import decisions
from extensions import PROMPTS
from flydsl.compiler.kernel_function import CompilationContext
from tune import rows


def requested(table):
    for model in SHAPES:
        for m in PROMPTS:
            for gate, cfg in enumerate(table[model, m][1][:2]):
                if len(cfg) != 7:
                    continue
                u = cfg[6]
                # Reserve the transfer bits on plain single-kernel tiles.
                if u & ((1 << 62) | (127 << 7) | (511 << 17) | (1 << 31)):
                    continue
                for mode in range(8):
                    yield model, not gate, (*cfg[:6], u | (mode << 11))


def compile_limited(request):
    model, gate, cfg = request
    mod = compile_panels.SOURCE
    launch = mod._launch_panel_impl
    minimum = mod._minimum(cfg)
    params = list(compile_panels.operands(mod, model, gate, cfg))
    windows = (cfg[5] >> 21) % 64
    if windows:
        width = params[10] // windows
        params[2] = params[2][:, :width]
        params[3] = params[3][:, :width]
        params[9] = params[9][:, :width].contiguous()
        params[10] = width
    launch._mem_cache.clear()
    with CompilationContext.compile_hints({"waves_per_eu": minimum} if minimum else {}):
        launch._compile_only(*params)
    (entry,) = launch._mem_cache.values()
    info, binary = entry._ir_text.split('bin = "', 1)
    assert "gfx1201" in info and not torch.cuda.is_initialized()
    fields = {k: int(v) for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", info)}
    return {
        "model": model,
        "stage": "gate" if gate else "down",
        "config": cfg,
        "waves_per_eu": minimum,
        "object": hashlib.sha256(binary.rsplit('">]', 1)[0].encode()).hexdigest(),
        **{
            k: fields[k]
            for k in (
                "vgpr_count",
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "group_segment_fixed_size",
            )
        },
    }


def plain(cfg):
    return (*cfg[:6], cfg[6] & ~(7 << 11))


def options(table, model, m):
    g, d, direct, post = table[model, m][1]
    if direct:
        return
    left, right = [], []
    seen = set()
    for row in rows(RESULTS / "occupancy-isa.jsonl"):
        if row.get("model") != model or row["object"] in seen:
            continue
        gate = row["stage"] == "gate"
        tile = tuple(row["config"])
        if plain(tile) != (g if gate else d):
            continue
        seen.add(row["object"])
        if row["waves_per_eu"] == 0 or any(
            row[k]
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            )
        ):
            continue
        if gate:
            left.append(tile)
            yield tile, d, False, post
        else:
            right.append(tile)
            yield g, tile, False, post
    for a in left:
        for b in right:
            yield a, b, False, post


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    meta = {
        "source": digest(args.source),
        "driver": digest(__file__),
        "table": digest(args.base),
        "kind": "occupancy",
    }
    done = set()
    if args.out.exists():
        data = rows(args.out)
        assert next(data) == meta
        done = {(r["model"], r["stage"] == "gate", tuple(r["config"])) for r in data}
    else:
        append(args.out, meta)
    pending = [
        t for t in dict.fromkeys(requested(decisions(args.base))) if t not in done
    ]
    print(len(pending), "pending", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=compile_panels.initialize,
        initargs=(args.source,),
    ) as pool:
        for j, r in enumerate(pool.map(compile_limited, pending)):
            append(args.out, r)
            if j % 25 == 0:
                print(j, r["model"], r["waves_per_eu"], r["vgpr_count"], flush=True)


if __name__ == "__main__":
    main()
