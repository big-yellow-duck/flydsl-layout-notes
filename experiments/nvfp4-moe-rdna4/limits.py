"""Can register-only K16 work sustain the full-layer dense FP8 target?"""

import argparse
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from common import RESULTS, append, capture, device, digest, measure
from flydsl._mlir.dialects import llvm
from tune import rows

WAVES = 8192
STEPS = 512


def _decode(word):
    low, high = fx.Uint32(0x3C383000), fx.Uint32(0x4C484440)
    a = fx.Uint32(fx.rocdl.perm_b32(high, low, word & 0x07070707)) | (
        (word & 0x08080808) << 4
    )
    b = fx.Uint32(fx.rocdl.perm_b32(high, low, (word >> 4) & 0x07070707)) | (
        word & fx.Uint32(0x80808080)
    )
    return a, b


def _scale(byte):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.cvt.f32.fp8",
            [byte.ir_value(), fx.Int32(0).ir_value()],
            [],
            [],
        )
    )


@flyc.kernel
def _limit_impl(
    x: fx.Tensor,
    words: fx.Tensor,
    out: fx.Tensor,
    CONFIG: fx.Constexpr,
    STEPS: fx.Constexpr,
):
    M, N, U, TIE, DECODE, SCALE = CONFIG
    lane = fx.thread_idx.x % 32
    x = fx.make_view(fx.get_iter(x), fx.make_layout((M, 16), (16, 1)))
    model = fx.make_view(fx.get_iter(x), fx.make_layout((16, 16), (16, 1)))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread = mma.thr_slice(lane)
    left = thread.make_fragment_A(x)
    right = thread.make_fragment_B(model)
    partial = thread.make_fragment_C(x)
    chunks = fx.flat_divide(x, (1, 8))
    for j in fx.range_constexpr(M // 16):
        fx.copy(
            fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float8E4M3FN),
            fx.slice(chunks, (0, None, lane % 16 + j * 16, lane // 16)),
            fx.slice(left, (None, j, 0)),
        )
    COLS = N // 16
    SLOTS = M // 2
    acc = fx.make_rmem_tensor(COLS * SLOTS, fx.Float32)
    acc.fill(0)
    seed = fx.make_rmem_tensor(COLS * 3, fx.Uint32)
    for j in fx.range_constexpr(COLS):
        for i in fx.range_constexpr(3):
            seed[j * 3 + i] = words[j, lane, i].to(fx.Uint32)
    pair = fx.make_rmem_tensor(2, fx.Uint32)
    for group in range(STEPS // U):
        for off in fx.range_constexpr(U):
            for col in fx.range_constexpr(COLS):
                # Mix a changing seed into each unrolled step. The empty
                # tied operand prevents folding two identical iterations.
                value = fx.Uint32(group + off + col)
                value = fx.Uint32(
                    llvm.inline_asm(
                        fx.Uint32.ir_type,
                        [value.ir_value()],
                        "",
                        "=v,0",
                        has_side_effects=True,
                    )
                )
                bit = value & (seed[col * 3 + 2] >> 5)
                if fx.const_expr(DECODE):
                    pair[0], pair[1] = _decode(seed[col * 3] ^ (bit * 0x11111111))
                else:
                    pair[0] = seed[col * 3 + 1] ^ (bit * 0x04040404)
                    pair[1] = pair[0]
                right.store(pair.load().bitcast(fx.Float8E4M3FN))
                if fx.const_expr(SCALE):
                    partial.fill(0)
                    factor = _scale(seed[col * 3 + 2] ^ (bit * 4))
                else:
                    for j in fx.range_constexpr(SLOTS):
                        partial[j] = acc[col * SLOTS + j]
                fx.gemm(atom, partial, left, right, partial)
                for j in fx.range_constexpr(SLOTS):
                    index = col * SLOTS + j
                    if fx.const_expr(SCALE):
                        acc[index] = fx.Float32(
                            llvm.intr_fma(
                                partial[j].ir_value(),
                                factor.ir_value(),
                                acc[index].ir_value(),
                            )
                        )
                    else:
                        acc[index] = partial[j]
    if fx.const_expr(TIE):
        for group in fx.range_constexpr(COLS * SLOTS // TIE):
            v = fx.make_rmem_tensor(TIE, fx.Float32)
            for i in fx.range_constexpr(TIE):
                v[i] = acc[group * TIE + i]
            data = v.load()
            v.store(
                llvm.inline_asm(data.type, [data], "", "=v,0", has_side_effects=True)
            )
            for i in fx.range_constexpr(TIE):
                acc[group * TIE + i] = v[i]
    # Keep the whole accumulator live while limiting the final output traffic.
    checksum = fx.Float32(0)
    for i in fx.range_constexpr(COLS * SLOTS):
        checksum = checksum + acc[i]
    out[fx.block_idx.x * 128 + fx.thread_idx.x] = checksum


@flyc.jit
def _launch_limit_impl(
    x, words, out, CONFIG: fx.Constexpr, STEPS: fx.Constexpr, stream: fx.Stream
):
    _limit_impl(x, words, out, CONFIG, STEPS).launch(
        grid=(fx.get_scalar(out.shape) // 128, 1, 1), block=(128, 1, 1), stream=stream
    )


def configurations():
    for m, n in (
        (16, 16),
        (32, 16),
        (48, 16),
        (64, 16),
        (96, 16),
        (128, 16),
        (32, 32),
        (48, 32),
        (64, 32),
        (96, 32),
        (32, 64),
        (64, 64),
    ):
        for u in (1, 2, 4):
            for tie in (0, 4, 8):
                yield m, n, u, tie, True, True
            for decode, scale in ((False, False), (False, True), (True, False)):
                yield m, n, u, 8, decode, scale


def arrays(where):
    x = torch.ones((128, 16), device=where).to(torch.float8_e4m3fn)
    words = torch.tensor(
        [0x22222222, 0x38383838, 0x38], dtype=torch.int32, device=where
    ).repeat(4, 32, 1)
    out = torch.empty(WAVES * 32, dtype=torch.float32, device=where)
    return x, words, out


def build(cfg):
    fn = _launch_limit_impl
    fn._mem_cache.clear()
    fn._compile_only(*arrays("cpu"), cfg, STEPS, fx.Stream())
    (entry,) = fn._mem_cache.values()
    meta = entry._ir_text.split('bin = "', 1)[0]
    assert "gfx1201" in meta and not torch.cuda.is_initialized()
    data = {k: int(v) for k, v in re.findall(r"([a-z_]+) = (\d+) : i64", meta)}
    return {
        "config": cfg,
        **{
            k: data[k]
            for k in (
                "vgpr_count",
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            )
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--isa", type=Path, default=RESULTS / "limits-isa.jsonl")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    header = {"driver": digest(__file__), "steps": STEPS, "waves": WAVES}
    if args.out.exists():
        raise ValueError("Choose a new output")
    if args.compile:
        append(args.out, header)
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for r in pool.map(build, configurations()):
                append(args.out, r)
        return
    cases = rows(args.isa)
    assert next(cases) == header
    append(
        args.out,
        header
        | {"device": device(), "isa": digest(args.isa), "rounds": 21, "time_us": 6000},
    )
    x, words, out = arrays("cuda")

    for item in cases:
        if any(
            item[k]
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            )
        ):
            continue
        cfg = tuple(item["config"])
        m, n, _, _, _, scale = cfg
        graph = capture(
            lambda cfg=cfg: _launch_limit_impl(
                x, words, out, cfg, STEPS, fx.Stream(torch.cuda.current_stream())
            )
        )
        assert (out == (52 if scale else 40) * (STEPS // 2) * (m * n // 32)).all()
        times = measure({"loop": graph}, 21, target_us=6000, warmup_us=14000)["loop"]
        rate = WAVES * STEPS * m * n * 32 / median(times) / 1e6
        append(args.out, {"config": cfg, "us": times, "tflops": rate})
        print(cfg, round(rate, 2), flush=True)


if __name__ == "__main__":
    main()
