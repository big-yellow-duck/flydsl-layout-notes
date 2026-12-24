"""Test a 16-row wave only on descriptors that fit it, preserving full tiles."""

import argparse
import tempfile
from pathlib import Path

from full import case
from kernels import ASPECT, Readers, module, replace, specialize
from screen import sources
from sweep import digest, metadata, write
from tail_policy import alternatives, regressions

PRIOR = ASPECT / "results/layers.csv"


class TailReaders(Readers):
    def part(self, panel, window, rows):
        mode = "m32_" + window
        code, fn = specialize(panel, mode)
        name = f"tail{rows}_{window}"
        code = code.replace("_" + mode + "(", "_" + name + "(")
        fn = fn.replace("_" + mode, "_" + name)
        if rows == 16:
            code = replace(code, "    FOLD = ROWS // MMA", "    FOLD = 1")
        start = code.index("    # JOIN is true only on MIXED down.")
        end = code.index("        if fx.const_expr(REBASE):", start)
        condition = "(rows > 0) & (rows <= MMA)" if rows == 16 else "rows > MMA"
        code = (
            code[:start]
            + f"""    rows = fx.Int32(0)
    if tile < total[0]:
        rows = tiles[tile, 2]
    if {condition}:
        expert = tiles[tile, 0]
        first = tiles[tile, 1]
"""
            + code[end:]
        )
        return module(self.folder / (fn + ".py"), code)[fn]

    def __getitem__(self, key):
        panel, mode = key
        if not mode.startswith("tail_"):
            return super().__getitem__(key)
        if key not in self.cache:
            _, window = mode.split("_")
            large = self.part(panel, window, 32)
            small = self.part(panel, window, 16)

            def launch(*args):
                large(*args)
                small(*args)

            self.cache[key] = launch
        return self.cache[key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    doc = {
        "sources": sources("selection.py", "full.py", "tail_policy.py", "tails.py"),
        "device": metadata(),
        "prior_sha256": digest(PRIOR),
        "cases": [],
    }
    with tempfile.TemporaryDirectory() as tmp:
        readers = TailReaders(Path(tmp))
        for h, i, t in regressions(PRIOR):
            doc["cases"].append(case(readers, h, i, t, alternatives(h, i)))
            write(args.output, doc)
