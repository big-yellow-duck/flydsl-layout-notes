"""Compile each unique small-decode layout offline and count gfx1201 instructions."""

import argparse
import hashlib
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from common import SHAPES, append, digest
from compile_panels import operands
from inspect_presets import disassemble

import direct
from cases import LAYOUTS, PLANS, ROOT, layouts
from palettes import MODES, _shape


def requests():
    cases = {}
    for label in PLANS["layouts"]:
        model, size = label.split("-")
        pair = layouts(model, int(size))[0]
        for gate, tile in zip((True, False), pair[:2], strict=True):
            for mode in MODES:
                for buffer in (False,) if mode == "inline" else (False, True):
                    cases.setdefault((model, gate, tile, mode, buffer), []).append(
                        int(size)
                    )
    return list(cases.items())


def compile_one(item):
    (model, gate, tile, mode, buffer), sizes = item
    a, _, w, s, g, ids, _, _, wt, out, n, k, top, act, _, stream = operands(
        direct, model, gate, tile
    )
    e = SHAPES[model][2]
    if mode == "inline":
        table = g
    else:
        shape, dtype = _shape(mode, e)
        table = torch.empty(shape, dtype=dtype)
        if mode != "shared":
            table = table[:e]
    other = torch.empty((2, k, n // 2), dtype=torch.uint8)
    layout = (*tile, MODES.index(mode), buffer)
    fn = direct._launch_native_impl
    fn._mem_cache.clear()
    fn._compile_only(
        a.bfloat16(),
        w,
        s,
        g,
        ids,
        wt,
        out,
        other,
        table,
        e,
        n,
        k,
        top,
        act,
        layout,
        stream,
    )
    (entry,) = fn._mem_cache.values()
    ir = entry._ir_text
    info = ir.split('bin = "', 1)[0]
    assert not torch.cuda.is_initialized() and "gfx1201" in info
    props = {k: int(v) for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", info)}
    code = disassemble(ir)
    body = "\n".join(
        line.split("//")[0].strip()
        for line in code.splitlines()
        if line.startswith("\t")
    )
    stats = {
        tag: props[tag]
        for tag in (
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "group_segment_fixed_size",
        )
    }
    for mnemonic in (
        "v_dot4_f32_fp8_fp8",
        "v_perm_b32",
        "v_cvt_f32_fp8",
        "v_cvt_pk_f32_fp8",
        "v_fmac_f32",
        "global_load",
        "buffer_load",
        "s_load",
        "s_wait_loadcnt",
        "scratch_load",
        "scratch_store",
    ):
        stats[mnemonic] = body.count(mnemonic)
    assert stats["v_dot4_f32_fp8_fp8"] > 0
    return {
        "model": model,
        "stage": "gate" if gate else "down",
        "sizes": sizes,
        "tile": tile,
        "mode": mode,
        "buffer": buffer,
        "isa_sha256": hashlib.sha256(body.encode()).hexdigest(),
        **stats,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    jobs = requests()
    append(
        args.out,
        {
            "source": digest(ROOT / "direct.py"),
            "metadata": digest(LAYOUTS),
            "driver": digest(__file__),
            "arch": "gfx1201",
            "count": len(jobs),
        },
    )
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        spills = 0
        for i, r in enumerate(pool.map(compile_one, jobs), 1):
            append(args.out, r)
            spills += int(
                any(
                    r[k]
                    for k in (
                        "vgpr_spill_count",
                        "sgpr_spill_count",
                        "private_segment_fixed_size",
                        "scratch_load",
                        "scratch_store",
                    )
                )
            )
            if i % 55 == 0 or i == len(jobs):
                print(i, "of", len(jobs), "scratch or spills", spills, flush=True)


if __name__ == "__main__":
    main()
