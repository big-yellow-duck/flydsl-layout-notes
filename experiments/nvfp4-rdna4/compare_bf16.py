"""Compare lesson 07 with the large-M BF16 benchmark in isolation."""

import csv
import shutil
import sys
import tempfile
from pathlib import Path

from reproduce import REPO, ROOT, SOURCE, original_wmma


def main():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        original = REPO / SOURCE
        (folder / "solution.py").write_text(original_wmma())
        for name in ("tune.py", "tune_large.py", "large_decode.py", "compare_large.py"):
            shutil.copy(original / name, folder)
        sys.path.insert(0, str(folder))
        import torch
        from compare_large import PROJECTIONS, ROWS, compare
        from solution import PRESETS

        torch.set_num_threads(4)
        with (
            torch.inference_mode(),
            torch.cuda.stream(torch.cuda.Stream()),
            (ROOT / "results/bf16.csv").open("w") as f,
        ):
            writer = None
            for n, k in PROJECTIONS:
                for m in ROWS:
                    config = PRESETS[m if m >= 8192 else 4096, n, k]
                    row = compare([], m, n, k, config=config)
                    # Register counts for these presets are audited separately.
                    del row["vgprs"], row["sgprs"]
                    if writer is None:
                        writer = csv.DictWriter(
                            f, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(
                        n,
                        m,
                        row["wmma"],
                        row["bf16"],
                        row["raw_wmma"],
                        row["raw_bf16"],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
