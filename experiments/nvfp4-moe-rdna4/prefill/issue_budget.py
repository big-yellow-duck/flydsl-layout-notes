"""Separate the FP8 WMMA and FP32 scale instruction costs in registers.

Inputs repeat across K. Use the result to bound expectations for one instruction
sequence. Real routed layers still have to move, unpack, route and write data.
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
from common import append, capture, device, digest, measure
from flydsl._mlir.dialects import llvm
from inspect_presets import disassemble
from tune import rows

WAVES = 8192
STEPS = 1024
MATRIX = "v_wmma_f32_16x16x16_fp8_fp8"


def sequence(bands, width, slots, style, padding):
    # One constant row operand. Each band supplies a different column
    # operand and scale. Preserve the partial until all eight lanes use it.
    size = bands * 8
    fixed = f"=&{{v[0:{size - 1}]}},0,v" + ",v,v" * bands
    temp = size + padding
    if slots:
        fixed += "".join(f",~{{v{j}}}" for j in range(temp, temp + 8 * slots))
    lines = []

    def matrix(j):
        band = j % bands
        col = 3 + 2 * band
        c = 8 * band
        r = temp + 8 * (j % slots) if slots else c
        src = "0" if slots else f"v[{c}:{c + 7}]"
        lines.append(f"{MATRIX} v[{r}:{r + 7}], $2, ${col}, {src}")

    def add(j, pair):
        s = 4 + 2 * (j % bands)
        left = 8 * (j % bands) + 2 * pair
        right = temp + 8 * (j % slots) + 2 * pair
        if style == 4:
            for i in range(2):
                lines.append(f"v_fmac_f32 v{left + i}, v{right + i}, ${s}")
        else:
            lines.append(
                f"v_dual_fmac_f32 v{left}, v{right}, ${s} :: v_dual_fmac_f32 v{left + 1}, v{right + 1}, ${s}"
            )

    if slots == 0:
        for j in range(width):
            matrix(j)
    elif style in (0, 1, 4):
        for first in range(0, width, slots):
            live = range(first, min(first + slots, width))
            for j in live:
                matrix(j)
            if style == 1:
                for pair in range(4):
                    for j in live:
                        add(j, pair)
            else:
                for j in live:
                    for pair in range(4):
                        add(j, pair)
    else:
        for j in range(width + slots - 1):
            if j < width:
                matrix(j)
            if j >= slots - 1:
                for pair in range(4):
                    add(j - slots + 1, 3 - pair if style == 3 else pair)
    return "\n".join(lines), fixed


@flyc.kernel
def _budget_impl(
    x: fx.Tensor,
    scale: fx.Tensor,
    out: fx.Tensor,
    CONFIG: fx.Constexpr,
    STEPS: fx.Constexpr,
):
    bands, width, slots, style, pad = CONFIG
    tid = fx.thread_idx.x + 128 * fx.block_idx.x
    lane = tid % 32
    acc = fx.make_rmem_tensor(bands * 8, fx.Float32)
    acc.fill(0)
    code = fx.make_rmem_tensor(2, fx.Int32)
    code[0], code[1] = x[0, lane, 0], x[0, lane, 1]
    fields = [code.load()]
    for band in fx.range_constexpr(bands):
        code[0], code[1] = x[1 + band, lane, 0], x[1 + band, lane, 1]
        fields.append(code.load())
        fields.append(scale[band, lane].ir_value())
    instructions, bindings = sequence(bands, width, slots, style, pad)
    for _ in range(STEPS // width):
        vals = acc.load()
        acc.store(
            llvm.inline_asm(
                vals.type,
                [vals, *fields],
                instructions,
                bindings,
                has_side_effects=True,
            )
        )
    for j in fx.range_constexpr(bands):
        total = fx.Float32(0)
        for col in fx.range_constexpr(8):
            total = total + acc[j * 8 + col]
        out[tid, j] = total


@flyc.jit
def _launch_budget_impl(
    x, scale, out, CONFIG: fx.Constexpr, STEPS: fx.Constexpr, stream: fx.Stream
):
    _budget_impl(x, scale, out, CONFIG, STEPS).launch(
        grid=(fx.get_scalar(out.shape[0]) // 128, 1, 1),
        block=(128, 1, 1),
        stream=stream,
    )


def candidates():
    for bands in (1, 2, 4):
        for width in (8, 32, 64):
            yield bands, width, 0, 0, 0
            for slots in (1, 2, 3, 4, 6, 8):
                for style in (0,) if slots == 1 else (0, 1, 2, 3, 4):
                    for pad in (0, 2) if width == 32 and style != 4 else (0,):
                        yield bands, width, slots, style, pad


def arrays(dev):
    x = torch.empty((5, 32, 2), device=dev, dtype=torch.int32)
    scale = torch.empty((4, 32), device=dev, dtype=torch.float32)
    out = torch.empty((WAVES * 32, 4), device=dev, dtype=torch.float32)
    return x, scale, out


def initialize(x, scale, seed):
    # Distinct signed integer columns keep the sums exactly representable.
    gen = torch.Generator().manual_seed(seed)
    left = torch.randint(-3, 4, (1, 1, 16), generator=gen).float().expand(1, 16, 16)
    right = torch.randint(-4, 5, (4, 16, 16), generator=gen).float()
    words = torch.cat([left, right]).view(5, 16, 2, 8).transpose(1, 2).contiguous()
    x.copy_(words.to(torch.float8_e4m3fn).view(torch.int32).view_as(x))
    s = torch.randint(1, 9, (4, 16), generator=gen).float().mul_(0.125)
    scale.copy_(s.repeat(1, 2))
    dot = (left * right).sum(-1)
    return torch.stack((dot, dot * s)).to(x.device)


def compile_case(cfg):
    fn = _launch_budget_impl
    fn._mem_cache.clear()
    fn._compile_only(*arrays("cpu"), cfg, STEPS, fx.Stream())
    (entry,) = fn._mem_cache.values()
    text = entry._ir_text
    assert not torch.cuda.is_initialized()
    assert "gfx1201" in text
    meta = {
        k: int(v)
        for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", text.split('bin = "', 1)[0])
    }
    isa = disassemble(text)
    _, width, slots, style, _ = cfg
    count = isa.count(MATRIX)
    paired = isa.count("v_dual_fmac_f32")
    single = isa.count("v_fmac_f32")
    assert count % width == 0 and count >= width
    assert paired + single == (8 * count if slots else 0), (cfg, count, paired, single)
    assert not paired if style == 4 else not single
    return {
        "config": cfg,
        "wmma": count,
        "dual_ops": paired,
        "single_ops": single,
        "vgpr": meta["vgpr_count"],
        "spill": meta["vgpr_spill_count"] + meta["sgpr_spill_count"],
        "scratch": meta["private_segment_fixed_size"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--isa", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=18)
    parser.add_argument("--time-us", type=int, default=5800)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    header = {
        "driver": digest(__file__),
        "source": digest(__file__),
        "waves": WAVES,
        "steps": STEPS,
    }
    configs = list(candidates())
    if args.probe:
        configs = [
            (b, 8, s, style, 0)
            for b in (1, 2, 4)
            for s, style in ((0, 0), (2, 0), (3, 2), (2, 4))
        ]
    assert not args.out.exists()
    if args.isa is None:
        append(args.out, header)
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
        ) as p:
            for j, r in enumerate(p.map(compile_case, configs)):
                append(args.out, r)
                if j % 30 == 0:
                    print(j, r, flush=True)
        return
    available = rows(args.isa)
    assert next(available) == header
    valid = [
        tuple(r["config"]) for r in available if not r["scratch"] and not r["spill"]
    ]
    assert valid == configs
    append(
        args.out,
        {
            **header,
            "isa": digest(args.isa),
            "rounds": args.rounds,
            "time_us": args.time_us,
            "device": device(),
        },
    )
    x, s, out = arrays("cuda")
    inputs = initialize(x, s, 2041)
    graphs = {}
    for cfg in configs:

        def run(cfg=cfg):
            _launch_budget_impl(
                x, s, out, cfg, STEPS, fx.Stream(torch.cuda.current_stream())
            )

        out.fill_(float("nan"))
        graphs[cfg] = capture(run)
        expected = inputs[int(cfg[2] > 0), : cfg[0]].T * (STEPS // cfg[0]) * 8
        observed = out[:, : cfg[0]].view(-1, 16, cfg[0])
        assert torch.equal(observed, expected.expand_as(observed)), cfg
    times = measure(graphs, args.rounds, target_us=args.time_us)
    inputs = initialize(x, s, 2045)
    for cfg, g in graphs.items():
        out.fill_(float("nan"))
        g.replay()
        expected = inputs[int(cfg[2] > 0), : cfg[0]].T * (STEPS // cfg[0]) * 8
        observed = out[:, : cfg[0]].view(-1, 16, cfg[0])
        assert torch.equal(observed, expected.expand_as(observed)), cfg
        us = times[cfg]
        rate = 8192 * STEPS * WAVES / median(us) * 1e-6
        append(args.out, {"config": cfg, "exact_draws": 2, "us": us, "tflops": rate})
    for group in (0, 1, 2):
        choices = [
            r for r in configs if (0 if not r[2] else 1 if r[3] == 4 else 2) == group
        ]
        winner = min(choices, key=lambda c: median(times[c]))
        print(
            group,
            winner,
            8192 * STEPS * WAVES / median(times[winner]) * 1e-6,
            flush=True,
        )


if __name__ == "__main__":
    main()
