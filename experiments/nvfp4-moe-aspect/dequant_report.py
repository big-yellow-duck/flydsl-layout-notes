"""Audit both model-shaped decode runs and summarize prepared read costs."""

import hashlib
import sys
from collections import Counter
from statistics import median

from report import HERE, PREPARED, compare, read, samples, saved

FORMAT = HERE.parent / "nvfp4-moe-format"
OWNERSHIP = HERE.parent / "nvfp4-moe-ownership"
sys.path.insert(0, str(OWNERSHIP))

from options import alignment


def main():
    paths = [
        HERE.parents[1]
        / "lessons/01-gpu-programming/17-quantized-moe/nvfp4/format/03-wide-loads/solution.py",
        HERE / "dequant.py",
        PREPARED / "common.py",
        FORMAT / "measure.py",
        OWNERSHIP / "options.py",
    ]
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    cases = []
    device = None
    for name in ("decode", "decode2"):
        doc, _ = read(HERE / "results", name)
        assert doc["sources"] == files
        rows = doc["cases"]
        assert (
            len(rows) == 20
            and len({(r["model"], r["role"], r["pattern"]) for r in rows}) == 20
        )
        if cases:
            assert doc["device"] == device
            assert [{**r, "us": None} for r in cases] == [
                {**r, "us": None} for r in rows
            ]
        device = doc["device"]
        for r in rows:
            panel = alignment(r["k"])
            assert panel == r["choice"]
            samples(r["us"], {"native", "64x64", panel}, 20 if panel == "64x64" else 24)
        cases.extend(rows)
    for role in ("gate", "down", "all"):
        for base in ("native", "64x64"):
            counts = Counter()
            times = []
            for r in cases:
                if role not in (r["role"], "all"):
                    continue
                x, y = r["us"][r["choice"]], r["us"][base]
                counts[compare(x, y)] += 1
                times.append({"selected_us": median(x), "base_us": median(y)})
            print(
                role,
                base,
                f"{saved(times, 'selected', 'base'):+.2f}% saved",
                dict(counts),
            )


if __name__ == "__main__":
    main()
