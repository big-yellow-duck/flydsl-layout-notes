"""Check all selected R9700 kernels against full dense products and emitted ISA."""

import contextlib
import csv
import io
import os
import tempfile
from pathlib import Path

import torch
from tune import fixture, resources


def main():
    props = torch.cuda.get_device_properties(0)
    if props.gcnArchName.split(":")[0] != "gfx1201":
        raise RuntimeError("Run the R9700 preset audit on gfx1201")
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp
        )
        from solution import PRESETS, default_config, matmul_nvfp4_repacked

        expected = {
            (m, n, k)
            for m in (1, 16, 32, 48, 64, 96, 128, 256, 384, 512, 1024, 2048, 4096, 8192)
            for n, k in ((5120, 17408), (17408, 5120))
        }
        if set(PRESETS) != expected:
            raise RuntimeError("Unexpected R9700 preset coverage")
        rows = []
        cache = {}
        for shape, preset in PRESETS.items():
            m, n, k = shape
            (a, weights, (packed, scales, factor)), out, _ = fixture(m, n, k, 917)
            assert default_config(m, n, k, a.device) == preset
            key = (n, k, preset)
            if key not in cache:
                for f in Path(tmp).rglob("*final_isa.s"):
                    f.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                assert matmul_nvfp4_repacked(a, weights, out=out) is out
            if key not in cache:
                cache[key] = resources(Path(tmp))
            metadata = cache[key]
            assert not any(
                metadata[x]
                for x in (
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                    "private_segment_fixed_size",
                    "scratch_ops",
                )
            )
            # Reconstruct directly from adjacent checkpoint nibbles, in channel bands.
            magnitudes = torch.tensor(
                [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=a.device
            )
            lut = torch.cat((magnitudes, -magnitudes))
            dense_a = a.float()
            for offset in range(0, n, 512):
                part = slice(offset, offset + 512)
                raw = packed[part]
                indices = torch.stack((raw % 16, raw // 16), dim=-1).flatten(1).long()
                dense_b = lut[indices] * scales[part].view(
                    torch.float8_e4m3fn
                ).float().repeat_interleave(16, 1)
                reference = ((dense_a @ dense_b.T) * factor).bfloat16()
                torch.testing.assert_close(out[:, part], reference, rtol=0, atol=0)
            rows.append(dict(m=m, n=n, k=k, checked=m * n, **metadata))
            print(rows[-1], flush=True)
        with (Path(__file__).parent / "results/audit.csv").open("w") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
