"""Launch LDS controls for rocprofv3, with three dispatches per schedule."""

import argparse
import sys
from pathlib import Path

import torch

LESSONS = (
    Path(__file__).resolve().parents[3]
    / "lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", choices=("07", "08", "large"))
    args = parser.parse_args()
    old = args.control != "08"
    folder = "07-single-pass-repack" if old else "08-lds-tuning"
    sys.path[:0] = [str(LESSONS / folder), str(LESSONS / "01-fused-matmul")]
    from solution import NvFp4GemmConfig, matmul_nvfp4_repacked
    from tune import fixture

    large = args.control == "large"
    m, n, k = (512, 5120, 17408) if large else (256, 256, 1024)
    for width in (64,) if large else (64, 128, 32):
        for mode in (
            (None,)
            if old
            else ("swizzle", "padding", "baseline", "pad16", "padding_swizzle")
        ):
            config = NvFp4GemmConfig(
                128,
                64 if width == 128 else 128,
                width,
                2,
                2,
                4,
                left_in_registers=False,
                k_unroll=1,
                **({"lds_mode": mode} if mode else {}),
            )
            print(width, mode or "padding", flush=True)
            (a, weights, _), out, (rr, cc, ref) = fixture(m, n, k, 51)
            for _ in range(3):
                matmul_nvfp4_repacked(a, weights, config=config, out=out)
            torch.testing.assert_close(out[rr[:, None], cc].cpu(), ref, atol=0, rtol=0)
            torch.cuda.synchronize()


if __name__ == "__main__":
    main()
