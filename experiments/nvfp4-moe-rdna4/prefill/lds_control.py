"""Measure the real K64 gate loop with both FP8 panels resident in LDS.

Use exactly the assembly in the paired-read study. A workgroup fills the
two 128 × 64 panels once. It then reuses them, including the K16 scales,
for 1,024 matrix instructions per wave. This omits all ongoing loads from
global memory, barriers between panels, unpacking and the MoE epilogue.
"""

import argparse
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from common import append, capture, device, digest, load, measure
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from inspect_presets import disassemble
from issue_budget import MATRIX, STEPS, WAVES
from tune import rows


def offset(row, half, chunk, rule, weight):
    if rule:
        return source._lane_address(row, half, chunk, 64, rule, weight)
    packet = 2 * chunk + half if weight else 2 * half + chunk
    return row * 64 + ((packet * 16) ^ ((row * 8) & 48))


def program(gm, policy):
    return source._two_k_schedule(gm // 16, 2, True, 64, 64, policy)


@flyc.kernel
def _loop_impl(
    data: fx.Tensor,
    scales: fx.Tensor,
    out: fx.Tensor,
    CONFIG: fx.Constexpr,
    STEPS: fx.Constexpr,
):
    GM, X_RULE, W_RULE, POLICY = CONFIG
    ROWS = GM // 16
    LIVE = 16 * ROWS
    NT = 32 * 4 * (128 // GM)
    tid = fx.thread_idx.x
    lane, wave = tid % 32, tid // 32
    alloc = fx.SharedAllocator()
    shared = (
        alloc.allocate(fx.Array[fx.Int32, 4096, 16])
        .peek()
        .view(fx.make_layout(4096, 1))
    )
    for j in fx.range_constexpr(2048 // NT):
        idx = tid + j * NT
        shared[idx] = data[X_RULE, 0, idx]
        shared[idx + 2048] = data[W_RULE, 1, idx]
    fx.barrier()
    base = fx.Uint32(fx.ptrtoint(fx.get_iter(shared)))
    r = wave // 4 * GM + lane % 16
    c = wave % 4 * 16 + lane % 16
    extra = []
    for t in fx.range_constexpr(2):
        a = offset(r, lane // 16, t, X_RULE, False)
        b = offset(c, lane // 16, t, W_RULE, True)
        extra.append((base + fx.Uint32(a)).ir_value())
        extra.append((base + fx.Uint32(b + 8192)).ir_value())
    extra.append(scales[wave % 4].ir_value())
    extra.append(scales[wave % 4 + 4].ir_value())
    acc = fx.make_rmem_tensor(LIVE, fx.Float32)
    acc.fill(0)
    split = fx.flat_divide(acc, (32,))
    instructions, bindings = program(GM, POLICY)
    for _ in range(STEPS // (8 * ROWS)):
        if fx.const_expr(LIVE == 32):
            vals = acc.load()
            acc.store(
                llvm.inline_asm(
                    vals.type,
                    [vals, *extra],
                    instructions,
                    bindings,
                    has_side_effects=True,
                )
            )
        else:
            vals0 = fx.slice(split, (None, 0)).load()
            vals1 = fx.slice(split, (None, 1)).load()
            tp = ir.Type.parse("!llvm.struct<(vector<32xf32>, vector<32xf32>)>")
            pair = llvm.inline_asm(
                tp,
                [vals0, vals1, *extra],
                instructions,
                bindings,
                has_side_effects=True,
            )
            for n in fx.range_constexpr(2):
                fx.slice(split, (None, n)).store(
                    llvm.extractvalue(vals0.type, pair, [n])
                )
    for j in fx.range_constexpr(2 * ROWS):
        subtotal = fx.Float32(0.0)
        for p in fx.range_constexpr(8):
            subtotal = subtotal + acc[j * 8 + p]
        out[fx.block_idx.x * NT + tid, j] = subtotal


@flyc.jit
def _launch_loop_impl(
    data, scales, out, CONFIG: fx.Constexpr, STEPS: fx.Constexpr, stream: fx.Stream
):
    nt = 128 * (128 // CONFIG[0])
    _loop_impl(data, scales, out, CONFIG, STEPS).launch(
        grid=(fx.get_scalar(out.shape[0]) // nt, 1, 1), block=(nt, 1, 1), stream=stream
    )


def candidates():
    for gm in (32, 64):
        for left, right in (
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (4, 4),
            (6, 6),
            (0, 2),
            (2, 0),
        ):
            for policy in (
                1,
                5,
                54,
                101,
                128,
                129,
                130,
                131,
                136,
                138,
                142,
                162,
                174,
                194,
                234,
            ):
                yield gm, left, right, policy


def arrays(dev):
    return (
        torch.empty((7, 2, 2048), device=dev, dtype=torch.int32),
        torch.empty(8, device=dev, dtype=torch.int32),
        torch.empty((WAVES * 32, 8), device=dev),
    )


def initialize(data, scales, seed):
    # Distinct integral vectors for each band, column and K16 step keep
    # the dot products and every partial sum exactly representable.
    gen = torch.Generator().manual_seed(seed)
    x, w = torch.randint(-5, 6, (2, 8, 4, 16), generator=gen).float()
    s = torch.randint(1, 5, (8, 4), generator=gen).float()
    codes = s.to(torch.float8_e4m3fn).view(torch.int32).flatten()
    scales.copy_(codes)
    signed = torch.stack((x, w)).to(torch.float8_e4m3fn).view(torch.int32)
    packed = torch.empty_like(data, device="cpu").view(7, 2, 512, 4)
    row = torch.arange(128)
    for rule in range(7):
        for side in (0, 1):
            used = set()
            for half in (0, 1):
                for chunk in (0, 1):
                    indices = offset(row, half, chunk, rule, bool(side)) // 16
                    used.update(indices.tolist())
                    values = signed[side, row // 16, 2 * chunk : 2 * chunk + 2]
                    packed[rule, side, indices] = values[
                        :, :, 2 * half : 2 * half + 2
                    ].reshape(128, 4)
            assert used == set(range(512))
    data.copy_(packed.view_as(data))
    products = torch.einsum("aki,bki,bk->ab", x, w, s)
    reference = {}
    for group in (32, 64):
        bands = group // 16
        repeat = STEPS // (8 * bands)
        values = products.view(8 // bands, bands, 2, 4).permute(0, 3, 2, 1)
        reference[group] = (values.reshape(-1, 1, 2 * bands) * repeat * 8).to(
            data.device
        )
    return reference


def compile_case(cfg):
    fn = _launch_loop_impl
    fn._mem_cache.clear()
    fn._compile_only(*arrays("cpu"), cfg, STEPS, fx.Stream())
    (entry,) = fn._mem_cache.values()
    text = entry._ir_text
    assert "gfx1201" in text and not torch.cuda.is_initialized()
    meta = {
        k: int(v)
        for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", text.split('bin = "', 1)[0])
    }
    isa = disassemble(text)
    matrix = isa.count(MATRIX)
    vector = isa.count("ds_load_b128")
    dual = isa.count("v_dual_fmac_f32")
    bands = cfg[0] // 16
    assert matrix and matrix % (8 * bands) == 0
    assert vector * (8 * bands) == 2 * (bands + 2) * matrix
    assert dual == matrix * 8
    return {
        "config": cfg,
        "wmma": matrix,
        "vector_reads": vector,
        "dual_ops": dual,
        "vgpr": meta["vgpr_count"],
        "spill": meta["vgpr_spill_count"] + meta["sgpr_spill_count"],
        "scratch": meta["private_segment_fixed_size"],
    }


def compare(out, ref, cfg):
    expected = ref[cfg[0]]
    observed = out[:, : expected.shape[-1]].reshape(
        -1, len(expected), 32, expected.shape[-1]
    )
    assert torch.equal(observed, expected.expand_as(observed)), cfg


def main():
    global source
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--isa", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=18)
    parser.add_argument("--time-us", type=int, default=4700)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    source = load(args.source)
    header = {
        "driver": digest(__file__),
        "source": digest(args.source),
        "waves": WAVES,
        "steps": STEPS,
    }
    configs = list(candidates())
    if args.probe:
        configs = [
            cfg
            for cfg in configs
            if cfg[1:3] in ((0, 0), (2, 2)) and cfg[3] in (1, 138)
        ]
    assert not args.out.exists()
    if not args.isa:
        initialize(*arrays("cpu")[:2], 228)
        append(args.out, header)
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            for j, result in enumerate(pool.map(compile_case, configs)):
                append(args.out, result)
                if j % 30 == 0:
                    print(j, result, flush=True)
        return
    it = rows(args.isa)
    assert next(it) == header
    assert configs == [
        tuple(r["config"]) for r in it if not r["spill"] and not r["scratch"]
    ]
    append(
        args.out,
        {
            **header,
            "isa": digest(args.isa),
            "device": device(),
            "rounds": args.rounds,
            "time_us": args.time_us,
        },
    )
    data, scales, out = arrays("cuda")
    ref = initialize(data, scales, 501)
    graphs = {}
    for cfg in configs:

        def run(cfg=cfg):
            _launch_loop_impl(
                data, scales, out, cfg, STEPS, fx.Stream(torch.cuda.current_stream())
            )

        out.fill_(float("nan"))
        graphs[cfg] = capture(run)
        compare(out, ref, cfg)
    times = measure(graphs, args.rounds, target_us=args.time_us)
    ref = initialize(data, scales, 509)
    for cfg, graph in graphs.items():
        out.fill_(float("nan"))
        graph.replay()
        compare(out, ref, cfg)
        us = times[cfg]
        rate = 8192 * STEPS * WAVES / median(us) * 1e-6
        append(args.out, {"config": cfg, "us": us, "exact_draws": 2, "tflops": rate})
    for gm in (32, 64):
        print(
            max(
                (8192 * STEPS * WAVES / median(v) * 1e-6, c)
                for c, v in times.items()
                if c[0] == gm
            )
        )


if __name__ == "__main__":
    main()
