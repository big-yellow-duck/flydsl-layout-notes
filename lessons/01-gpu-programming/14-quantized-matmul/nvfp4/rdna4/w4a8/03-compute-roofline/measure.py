"""Verify instruction counts and measure four wave32 compute loops on gfx1201."""

import csv
import os
import re
import statistics
import tempfile
from pathlib import Path

import torch


def main():
    waves, steps = 8192, 512
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp
        )
        from solution import MODES, _launch_probe_k16, fx

        stream = fx.Stream(torch.cuda.current_stream())
        a = torch.ones((64, 16), device="cuda").to(torch.float8_e4m3fn)
        out = torch.empty((waves, 64, 16), device="cuda", dtype=torch.float32)
        seeds = torch.tensor(
            [[0x22222222, 0x38383838, 0x38383838, 0x38]] * 32,
            dtype=torch.int32,
            device="cuda",
        )
        for mode in MODES:
            for f in Path(tmp).rglob("*final_isa.s"):
                f.unlink()
            args = (
                a,
                seeds,
                out,
                waves,
                steps,
                mode in ("decode", "both"),
                mode in ("scale", "both"),
                stream,
            )
            _launch_probe_k16(*args)
            assert (out == (52 if args[6] else 40) * (steps // 2)).all()
            asm = next(Path(tmp).rglob("*final_isa.s")).read_text()
            counts = {
                op: asm.count(op)
                for op in (
                    "v_wmma_f32",
                    "v_perm_b32",
                    "v_cvt_f32_fp8",
                    "v_fma_f32",
                    "v_pk_fma_f32",
                    "v_fmac_f32",
                    "v_dual_fmac_f32",
                )
            }
            for key in (
                "vgpr_count",
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
            ):
                counts[key] = int(re.search(r"\." + key + r":\s+(\d+)", asm)[1])
            assert not any(
                counts[k]
                for k in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                )
            )
            assert counts["v_wmma_f32"] >= 4 and not re.search(
                r"scratch_(load|store)", asm
            )
            groups = counts["v_wmma_f32"] // 4
            assert counts["v_perm_b32"] == (2 * groups if args[5] else 0)
            assert counts["v_cvt_f32_fp8"] == (groups if args[6] else 0)
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            times = []
            for _ in range(35):
                start.record()
                _launch_probe_k16(*args)
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000)
            us = statistics.median(times[10:])
            rows.append(
                dict(
                    mode=mode,
                    waves=waves,
                    steps=steps,
                    us=round(us, 3),
                    tflops=round(waves * steps * 64 * 16 * 16 * 2 / us / 1e6, 2),
                    **counts,
                )
            )
    with (Path(__file__).parent / "results/compute.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
