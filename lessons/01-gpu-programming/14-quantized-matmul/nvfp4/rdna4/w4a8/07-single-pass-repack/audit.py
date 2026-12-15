"""Verify padded and projection-sized panel bytes and inspect the repacker ISA."""

import csv
import os
import re
import tempfile
from pathlib import Path

import torch


def main():
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp
        )
        from solution import repack_nvfp4_weights

        torch.set_num_threads(4)
        gen = torch.Generator().manual_seed(61)
        records = []
        for n, k in ((17, 48), (65, 144), (5120, 17408), (17408, 5120)):
            packed = torch.randint(256, (n, k // 2), dtype=torch.uint8, generator=gen)
            scales = torch.randint(256, (n, k // 16), dtype=torch.uint8, generator=gen)
            factor = torch.tensor([0.75])
            expected = repack_nvfp4_weights(packed, scales, factor)
            for f in Path(tmp).rglob("*final_isa.s"):
                f.unlink()
            result = repack_nvfp4_weights(packed.cuda(), scales.cuda(), factor.cuda())
            assert torch.equal(expected.packed, result.packed.cpu())
            assert torch.equal(expected.scales, result.scales.cpu())
            assert torch.equal(expected.multiplier, result.multiplier.cpu())
            asm = next(Path(tmp).rglob("*final_isa.s")).read_text()
            counts = {
                field: int(re.search(r"\." + field + r":\s+(\d+)", asm)[1])
                for field in (
                    "vgpr_count",
                    "sgpr_count",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                )
            }
            assert not any(
                counts[field]
                for field in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                )
            )
            assert not re.search(r"scratch_(load|store)", asm)
            records.append(
                dict(
                    n=n,
                    k=k,
                    checked_bytes=expected.packed.numel() + expected.scales.numel(),
                    **counts,
                )
            )
    with (Path(__file__).parent / "audit.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
