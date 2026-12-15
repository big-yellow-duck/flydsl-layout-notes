"""Confirm the retuned cases on seeds that were excluded from tuning."""

import csv
import os
import sys
import tempfile
from pathlib import Path

import torch
from retune import schedules
from screen import compare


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
            for m in (512, 4096):
                pool = schedules(slots, m, n, k)
                names = (
                    ["solution", "128x128x32_1", "128x128x32_2", "128x128x64_1"]
                    if m == 512
                    else ["solution", "256x128x32_1", "256x128x32_2"]
                )
                configs = {name: pool[name] for name in names}
                for seed in (73, 121, 345):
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
