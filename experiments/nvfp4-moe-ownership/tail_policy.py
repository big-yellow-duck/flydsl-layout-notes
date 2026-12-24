"""Replay the six prior regressions and isolate short descriptors."""

import csv

from options import alignment, default


def regressions(path):
    with path.open() as stream:
        losses = [
            (int(r["h"]), int(r["i"]), int(r["t"]))
            for r in csv.DictReader(stream)
            if r["policy"] == "alignment" and r["vs_square"] == "loss"
        ]
    assert len(losses) == 6 and all(t == 632 for _, _, t in losses)
    return losses


def alternatives(h, i):
    def pair(kind, split):
        result = []
        for role, k in (("gate", h), ("down", i)):
            panel = alignment(k) if kind == "alignment" else kind
            prefix = "tail" if role in split else "m32"
            result.append(f"{panel}/{prefix}_{default(k)}")
        return tuple(result)

    return {
        "native": pair("native", ()),
        "square": pair("64x64", ()),
        "alignment": pair("alignment", ()),
        "gate_tail": pair("alignment", ("gate",)),
        "down_tail": pair("alignment", ("down",)),
        "aligned_tail": pair("alignment", ("gate", "down")),
        "native_tail": pair("native", ("gate", "down")),
    }
