"""Freeze one screened candidate per shape with a matched scalar control."""

import argparse
from collections import defaultdict

from .report import comparisons, read
from .targets import controls, write


def scalar(key, cfg):
    """Use a public scalar kernel and preserve the order of all workgroups."""
    _, m, n, _, _ = key.split("/")
    omit = {"kernel", "width", "exchange", "fast_rne"}
    spec = {k: v for k, v in cfg.items() if k not in omit}
    for k, default in (
        ("store_cache", 3),
        ("left_cache_modifier", 0),
        ("group_n", 0),
        ("specialize", 0),
    ):
        if spec.get(k, default) == default:
            spec.pop(k, None)
    if spec["schedule"] >= 5 or spec.keys() & {
        "store_cache",
        "left_cache_modifier",
        "group_n",
    }:
        kernel = "pipeline"
        if "group_n" not in spec:
            if spec["group_m"] > 0:
                spec["group_n"] = int(n) // spec["group_tile_n"]
            else:
                spec["group_n"] = -spec["group_m"]
                spec["group_m"] = -(int(m) // spec["group_tile_m"])
    elif "specialize" in spec:
        kernel = "fixed"
    else:
        kernel = "prefetch"
    return {"kernel": kernel, **spec}


def ranked(tags):
    cases = defaultdict(list)
    for name in tags:
        for row in read(name):
            key = row["route"]
            assert all(c in row["specs"] for c in controls(key))
            for i, cfg in enumerate(row["specs"]):
                if not isinstance(cfg, dict) or cfg["kernel"] != "epilogue":
                    continue
                if cfg.get("fast_rne", 0):
                    continue
                score = comparisons(row, i)["score"]
                cases[key].append((score, name, cfg))
    for rows in cases.values():
        rows.sort(key=lambda item: item[0], reverse=True)
    return cases


def freeze(tags, exchanges=False):
    out = {}
    for key, best in ranked(tags).items():
        if exchanges:
            best = [item for item in best if item[0] >= 0.05 and item[2]["width"] == 22]
            if not best:
                continue
        score, name, winner = best[0]
        print(key, name, "screen minimum savings", round(100 * score, 2), winner)
        refs = controls(key)
        matched = scalar(key, winner)
        if matched not in refs:
            refs.insert(0, matched)
        out[key] = [winner, *refs]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("screens", nargs="+")
    parser.add_argument("--exchanges", action="store_true")
    args = parser.parse_args()
    write(args.name, freeze(args.screens, args.exchanges))
