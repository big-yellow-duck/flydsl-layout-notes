"""Weight-only read comparison for pitch 8256 on the 8060S."""

import argparse
import csv
import os
import signal
import subprocess
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import torch

from hc_gated.dot_lab.ordered_isa import lines
from lab1151.isa import LLVM, inspect_code

from .grid import ROOT, read, records, route, save


@dataclass(frozen=True)
class Read:
    cols: int = 1
    chunks: int = 8
    waves: int = 1
    striped: int = 0
    cache: int = 6


@flyc.kernel
def _hc_down_read(
    b: fx.Tensor,
    y: fx.Tensor,
    J: fx.Constexpr,
    U: fx.Constexpr,
    W: fx.Constexpr,
    S: fx.Constexpr,
    B: fx.Constexpr,
):
    lane = fx.thread_idx.x % 32
    wave = fx.block_idx.x * W + fx.thread_idx.x // 32
    per = 32 // U
    row = wave // per
    off = wave % per
    src = fx.flat_divide(fx.rocdl.make_buffer_tensor(b, max_size=False), (1, 8))
    dst = fx.rocdl.make_buffer_tensor(y, max_size=False)
    load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(B), fx.BFloat16)
    v = fx.make_rmem_tensor(8, fx.BFloat16)
    checksum = fx.Int32(0)
    for u in fx.range_constexpr(U):
        if fx.const_expr(S):
            col = (off + u * per) * 32 + lane
        else:
            col = (off * U + u) * 32 + lane
        for j in fx.range_constexpr(J):
            fx.copy(load, fx.slice(src, (0, None, row * J + j, col)), v)
            words = v.load().bitcast(fx.Int32)
            for i in fx.range_constexpr(4):
                checksum = checksum ^ words[i]
    for bit in fx.range_constexpr(5):
        checksum = checksum ^ fx.Int32(fx.gpu.shuffle_xor(checksum, 1 << bit, 32))
    if lane == 0:
        store = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), fx.Int32)
        out = fx.make_rmem_tensor(1, fx.Int32)
        out[0] = checksum
        fx.copy(store, out, fx.slice(dst, (wave, None)))


@flyc.jit
def _launch(
    b: fx.Tensor,
    y: fx.Tensor,
    J: fx.Constexpr,
    U: fx.Constexpr,
    W: fx.Constexpr,
    S: fx.Constexpr,
    B: fx.Constexpr,
    stream: fx.Stream,
):
    _hc_down_read(b, y, J, U, W, S, B).launch(
        grid=(272 * 32 // (J * U * W), 1, 1), block=(32 * W, 1, 1), stream=stream
    )


def schedules():
    yield "flat_a", Read()
    yield "flat_b", Read()
    for w in (1, 4, 8):
        yield f"flat0_w{w}", Read(waves=w, cache=0)
    for j, w in (
        (1, 4),
        (1, 8),
        (1, 16),
        (2, 4),
        (2, 8),
        (2, 16),
        (4, 8),
        (4, 16),
        (8, 16),
        (8, 32),
    ):
        yield f"j{j}w{w}", Read(j, 32 // w, w, 1, 6)


def compile_kernel(b, p, stream):
    assert b.stride() == (8256, 1) and b.shape == (272, 8192)
    assert (
        272 % p.cols == 0
        and 32 % p.chunks == 0
        and 272 * 32 % (p.chunks * p.cols * p.waves) == 0
    )
    y = b.new_empty((272 * 32 // (p.cols * p.chunks), 1), dtype=torch.int32)
    spec = (p.cols, p.chunks, p.waves, p.striped, p.cache)
    args = [flyc.from_torch_tensor(t, use_32bit_stride=True) for t in (b, y)]
    op = flyc.compile(_launch, *args, *spec, stream, compile_only=True)

    def execute(a, b, x):
        z = b.new_empty(y.shape, dtype=y.dtype)
        op(b, z, *spec, fx.Stream(torch.cuda.current_stream()))
        return z

    return op, execute


def expected(chunks, p):
    # Each chunk contains a whole wave's 256 BF16 elements.
    n = len(chunks)
    u, j = p.chunks, p.cols
    r = chunks.reshape(n, 272 // j, j, 32)
    r = np.bitwise_xor.reduce(r, axis=2)
    r = r.reshape(n, -1, u, 32 // u) if p.striped else r.reshape(n, -1, 32 // u, u)
    return np.bitwise_xor.reduce(r, axis=2 if p.striped else 3).reshape(n, -1)


def inspect():
    assert (
        os.environ["ROCR_VISIBLE_DEVICES"] == ""
        and os.environ["FLYDSL_GPU_ARCH"] == "gfx1151"
    )
    b = torch.empty((272, 8256), dtype=torch.bfloat16)[:, :8192]
    out = []
    for name, p in schedules():
        fn, _ = compile_kernel(b, p, None)
        info = inspect_code(fn)
        asm = lines(
            subprocess.check_output(
                [LLVM / "llvm-objdump", "-d", "-"], input=fn.binaries()["kernels"]
            ).decode()
        )
        assert all(
            not s.startswith(("s_cbranch", "s_branch"))
            or s.startswith("s_cbranch_execz ")
            for s in asm
        )
        assert (
            sum("buffer_load_b128" in s for s in asm)
            == info["loads"]
            == p.cols * p.chunks
        )
        assert info["stores"] == 1 and info["wavefront_size"] == 32
        assert not any(
            info[k]
            for k in (
                "scratch",
                "private_segment_fixed_size",
                "group_segment_fixed_size",
                "vgpr_spill_count",
                "sgpr_spill_count",
            )
        )
        waves = 272 * 32 // (p.cols * p.chunks)
        out.append(
            {
                "name": name,
                **asdict(p),
                **info,
                "wave_count": waves,
                "expected_loads": waves * info["loads"],
                "expected_issue": waves * len(asm),
            }
        )
    records("read_down_isa", out)
    print(len(out), "controls", len({r["digest"] for r in out}), "binaries")


@torch.inference_mode()
def run(args):
    from checkpoint import loaded
    from vllm.config import VllmConfig, set_current_vllm_config

    from hc_gated import bench as harness

    from . import bench

    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    os.environ["FLYDSL_GPU_ARCH"] = "gfx1151"
    if args.profile:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(45)
    digest = sha256()
    for f in (__file__, bench.__file__, harness.__file__, ROOT / "read_installed.json"):
        digest.update(Path(f).read_bytes())
    source = read("read_installed")
    with (ROOT / "read_down_isa.csv").open() as f:
        meta = {r["name"]: r for r in csv.DictReader(f)}
    count = 1 if args.profile else 80
    torch.manual_seed(args.seed)
    with torch.cuda.stream(torch.cuda.Stream()), set_current_vllm_config(VllmConfig()):
        weights = loaded(155, "cuda")[:count]
        data = torch.stack([w.view(torch.int32) for w in weights]).cpu().numpy()
        chunks = np.bitwise_xor.reduce(data.reshape(count, 272, 32, 128), axis=3)
        del data
        group = [(None, w, None) for w in weights]
        graphs = []
        cases = []
        retain = []
        for name, p in schedules():
            fn, invoke = compile_kernel(
                weights[0], p, fx.Stream(torch.cuda.current_stream())
            )
            assert inspect_code(fn)["digest"] == meta[name]["digest"]
            retain.append(fn)
            g, ys = harness.capture(invoke, group)
            for y in ys:
                y.fill_(1234567)
            g.replay()
            assert np.array_equal(
                torch.stack(ys).squeeze(-1).cpu().numpy(), expected(chunks, p)
            )
            cases.append({"name": name, "address": asdict(p)})
            graphs.append((g, ys))
        if args.profile:
            stats = harness.profile(graphs, 0)
        else:
            for m in range(1, 9):
                pairs, gold = bench.inputs(m, weights, 80)
                retain.append(pairs)
                spec = source[route(m)]
                current = bench.capture(pairs, spec)
                stock = current if spec == "stock" else bench.capture(pairs, "stock")
                errors, different = bench.check(pairs, [stock, current], gold)
                cases.append(
                    {
                        "name": f"down{m}",
                        "m": m,
                        "spec": spec,
                        "errors": errors[1],
                        "stock_different": different,
                    }
                )
                graphs.append(current)
            evict = torch.randn(32 << 20, device="cuda")
            stats = harness.trial(graphs, 20, args.seed, evict, count)
        save(
            args.tag,
            {
                "cases": cases,
                "source": digest.hexdigest(),
                "copies": count,
                "seed": args.seed,
                **stats,
            },
        )
        print(args.tag, count, len(cases), "cases", flush=True)
    if args.profile:
        signal.alarm(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag", nargs="?")
    p.add_argument("--seed", type=int)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.tag:
        assert args.seed is not None
        run(args)
    else:
        inspect()
