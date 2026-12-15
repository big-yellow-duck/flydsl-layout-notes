"""Compare static slot cycles and joint geometry changes against tuned controls."""

import csv
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import torch
from screen import compare


def schedules(kernel, m, n, k):
    c = kernel.NvFp4GemmConfig
    configs = {"solution": kernel.PRESETS[m, n, k]}
    for h, w, wm, wn, depth, reg in [
        (64, 64, 2, 2, 32, False),
        (64, 64, 2, 2, 64, True),
        (128, 64, 4, 2, 32, False),
        (128, 128, 2, 2, 32, False),
        (256, 128, 4, 2, 32, False),
        (128, 128, 2, 2, 64, False),
    ]:
        base = c(
            h,
            w,
            depth,
            wm,
            wn,
            4,
            left_in_registers=reg,
            paired_weight_loads=depth == 64,
        )
        for buffers in (1, 2):
            configs[f"{h}x{w}x{depth}_{buffers}"] = replace(base, lds_buffers=buffers)
    return configs


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    with (
        tempfile.TemporaryDirectory() as tmp,
        torch.cuda.stream(torch.cuda.Stream()),
        open(sys.argv[1], "w") as f,
    ):
        os.environ.update(
            FLYDSL_DUMP_IR="1", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=tmp
        )
        import slots

        cache = {}
        writer = csv.DictWriter(f, fieldnames=[], lineterminator="\n")
        for n, k in ((5120, 17408), (17408, 5120)):
            for m in (128, 512, 4096):
                configs = schedules(slots, m, n, k)
                for seed in (617,):
                    compare(
                        {name: slots for name in configs},
                        Path(tmp),
                        m,
                        n,
                        k,
                        seed,
                        cache,
                        writer,
                        f,
                        configs,
                    )


if __name__ == "__main__":
    main()
