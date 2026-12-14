"""Measure a sustained FP8 dot ceiling with independent register accumulators."""

import os
import re
import statistics
import tempfile
from pathlib import Path

import torch


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp
        )
        import flydsl.compiler as flyc
        import flydsl.expr as fx
        from solution import _dot4

        @flyc.kernel
        def _probe(
            x: fx.Tensor, out: fx.Tensor, chains: fx.Constexpr, steps: fx.Constexpr
        ):
            tid = fx.block_idx.x * 256 + fx.thread_idx.x
            src = fx.slice(fx.flat_divide(x, (1,)), (None, tid))
            dst = fx.slice(fx.flat_divide(out, (1,)), (None, tid))
            val = fx.make_fragment_like(src)
            fx.copy(fx.make_copy_atom(fx.UniversalCopy(32), fx.Int32), src, val)
            a = fx.Uint32(val[0])
            b = a ^ 0x08080808
            acc = fx.make_rmem_tensor(chains, fx.Float32)
            for i in fx.range_constexpr(chains):
                acc[i] = fx.Float32(i)
            for step in range(steps):
                for j in fx.range_constexpr(8):
                    for i in fx.range_constexpr(chains):
                        acc[i] = _dot4(a, b, acc[i])
            result = fx.make_fragment_like(dst)
            total = fx.Float32(0)
            for i in fx.range_constexpr(chains):
                total += acc[i]
            result[0] = total
            fx.copy(fx.make_copy_atom(fx.UniversalCopy(32), fx.Float32), result, dst)

        @flyc.jit
        def _launch_probe(
            x, out, chains: fx.Constexpr, steps: fx.Constexpr, stream: fx.Stream
        ):
            _probe(x, out, chains, steps).launch(
                grid=(1024, 1, 1), block=(256, 1, 1), stream=stream
            )

        x = torch.full((256 * 1024,), 0x38383838, dtype=torch.int32, device="cuda")
        out = torch.empty_like(x, dtype=torch.float32)
        stream = fx.Stream(torch.cuda.current_stream())
        steps = 128
        measurements = []
        for chains in (4, 8, 16):
            for f in Path(tmp).rglob("*final_isa.s"):
                f.unlink()
            _launch_probe(x, out, chains, steps, stream)
            asm = "\n".join(f.read_text() for f in Path(tmp).rglob("*final_isa.s"))
            assert asm.count("v_dot4_f32_fp8_fp8") >= 8 * chains
            assert not re.search(r"scratch_(load|store)", asm)
            # 0x38 is one, 0x30 is one half. Each dot adds two.
            assert (out == chains * (chains - 1) // 2 + chains * steps * 8 * 2).all()
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            times = []
            for _ in range(35):
                start.record()
                _launch_probe(x, out, chains, steps, stream)
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000)
            us = statistics.median(times[10:])
            rate = x.numel() * steps * 8 * chains * 8 / us / 1e6
            measurements.append(f"{chains},{us:.3f},{rate:.3f}\n")
        (Path(__file__).parent / "results/peak.csv").write_text(
            "chains,us,tflops\n" + "".join(measurements)
        )


if __name__ == "__main__":
    main()
