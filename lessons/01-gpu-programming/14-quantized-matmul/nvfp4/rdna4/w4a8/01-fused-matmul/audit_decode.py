"""Check emitted FP8 conversion instructions and spills for all decoder variants."""

import contextlib
import csv
import io
import os
import tempfile
from pathlib import Path

import torch
from tune import fixture, resources
from tune_large import PROJECTIONS, ROOT


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp
        )
        from large_decode import expand

        rows = []
        for n, k in PROJECTIONS:
            (_, panels, raw), _, _ = fixture(1, n, k, 917)
            dense = torch.empty((n, k), device="cuda", dtype=torch.bfloat16)
            for name, inputs in (
                ("raw", raw),
                ("panels", (panels.packed, panels.scales, panels.multiplier)),
            ):
                for threads in (64, 128, 256, 512):
                    for file in Path(tmp).rglob("*final_isa.s"):
                        file.unlink()
                    with contextlib.redirect_stdout(io.StringIO()):
                        expand(inputs, dense, threads)
                    meta = resources(Path(tmp), "v_cvt_f32_fp8")
                    assert not any(
                        meta[key]
                        for key in (
                            "vgpr_spill_count",
                            "sgpr_spill_count",
                            "private_segment_fixed_size",
                            "scratch_ops",
                        )
                    )
                    rows.append(dict(n=n, k=k, layout=name, threads=threads, **meta))
        torch.cuda.synchronize()
        ROOT.mkdir(exist_ok=True)
        with (ROOT / "decoder.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
