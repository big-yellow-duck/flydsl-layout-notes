"""Vary the work each WMMA wave owns, preserving the lesson's K order."""

import argparse
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ASPECT = HERE.parent / "nvfp4-moe-aspect"
sys.path.insert(0, str(ASPECT))

from options import modes, panels
from panels import MOE, TEST, TOP, TRAIN, E, module, replace, source
from prepare import project, workspace


def specialize(panel, mode):
    tn, tk = (0, 0) if panel == "native" else map(int, panel.split("x"))
    s = source(tn, tk)
    suffix = f"_panel{tn}x{tk}"
    if mode == "dot":
        return s, "_launch_direct_impl" + suffix
    rows, window = mode.split("_")
    steps = int(window[:-1]) // 16
    halves = 2 if window[-1] == "s" else 1
    s = s.replace(suffix + "(", suffix + "_" + mode + "(")
    s = replace(
        s, "STEPS, HALVES = wave_layout(K)", f"STEPS, HALVES = {steps}, {halves}"
    )
    if rows == "m16":
        # Keep lesson 11's 32-row descriptors. Split each into two
        # independently launched waves and skip the empty second half.
        start = s.index(
            "    tile = fx.block_idx.x // (N // MMA)", s.index("def _wave_impl")
        )
        end = s.index("    n_base =", start)
        s = (
            s[:start]
            + """    task = fx.block_idx.x // (N // MMA)
    tile = task // 2
    offset = (task % 2) * MMA
"""
            + s[end:]
        )
        s = replace(s, "    FOLD = ROWS // MMA", "    FOLD = 1")
        start = s.index("    # JOIN is true only on MIXED down.")
        end = s.index("        if fx.const_expr(REBASE):", start)
        # Read the descriptor only for a valid tile. The offset check
        # precedes every access to the activation and route arrays.
        s = (
            s[:start]
            + """    active = fx.Int32(0)
    if tile < total[0]:
        active = tiles[tile, 2]
    if offset < active:
        expert = tiles[tile, 0]
        first = tiles[tile, 1] + offset
        rows = active - offset
"""
            + s[end:]
        )
        s = replace(
            s, "grid=(CAPACITY * (N // MMA),", "grid=(2 * CAPACITY * (N // MMA),"
        )
    return s, "_launch_wave_impl" + suffix + "_" + mode


class Readers:
    def __init__(self, folder):
        self.folder = folder
        self.cache = {}
        self.base = module(folder / "lesson11.py", MOE.read_text())

    def __getitem__(self, key):
        if key not in self.cache:
            code, fn = specialize(*key)
            self.cache[key] = module(self.folder / (fn + ".py"), code)[fn]
        return self.cache[key]


def warm(readers, h, i):
    t = 632
    work = workspace(readers.base, t, h, i)
    work["total"].zero_()
    coeff = torch.zeros(t * TOP, device="cuda")
    ids = coeff.int()
    table = ids.new_empty(E, 256, 4)
    x = coeff.new_empty(t, h, dtype=torch.bfloat16)
    for gate, n, k in [(True, i, h), (False, h, i)]:
        for label in panels(k):
            width = k if label == "native" else int(label.split("x")[1])
            rows = n * (2 if gate else 1) * k // width
            w = ids.new_empty(E, rows, width // 2, dtype=torch.uint8)
            keys = ids.new_empty(E, rows, width // 16, dtype=torch.uint8)
            for mode in modes(k, t):
                project(
                    readers.base,
                    readers[label, mode],
                    t,
                    gate,
                    x if gate else work["activated"],
                    w,
                    keys,
                    table,
                    coeff,
                    ids,
                    work,
                    n,
                    k,
                )
        torch.cuda.synchronize()
        print(h, i, gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optional JIT warmup with no active rows"
    )
    parser.add_argument("index", type=int)
    parser.add_argument("workers", type=int)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        readers = Readers(Path(tmp))
        for h, i in (TRAIN + TEST)[args.index :: args.workers]:
            warm(readers, h, i)
