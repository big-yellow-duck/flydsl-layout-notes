"""Freeze a short list from previous screens, without reusing their timings as holds."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from statistics import median

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent))
from lab1100.pair_plan import PAIRS, packed
from lab1100.rdna_linear.paired import prepare

R = LAB / "runs"
F = R / "dec31_pairs"
MS = (16, 24, 32, 40, 48, 56, 64, 128, 256, 512)
INPUTS = (
    "scan",
    "rerun",
    "wide",
    "extra",
    "extra_rerun",
    "playoff",
    "pad_scan",
    "pad_rerun",
    "tail_scan",
    "tail_rerun",
    "upper_scan",
    "upper_rerun",
    "dot_scan",
    "dot_rerun",
)


def accepted(family, key, spec):
    shape = tuple(map(int, key.split("/")[1:]))
    if "uniform_tail" in spec["config"]:
        return False
    if spec["order"] not in ((0, 1) if family == "qsa" else (0, 1, 2)):
        return False
    try:
        prepare(shape, spec)
    except (ValueError, TypeError, KeyError):
        return False
    return True


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with path.open("x") as out:
        print(json.dumps(obj, sort_keys=True, indent=2), file=out)


def prior(family):
    """Include published finalists plus candidates that led independent screens."""
    base = "dual" if family == "gdn" else family
    scores = defaultdict(lambda: defaultdict(list))
    seen = defaultdict(dict)
    for filename in INPUTS:
        src = R / f"{base}_{filename}.jsonl"
        if not src.is_file():
            continue
        for row in map(json.loads, src.read_text().splitlines()):
            if row["shape"][0] not in MS:
                continue
            key = row["key"]
            offset = 2 + int(row["aa"])
            timers = [list(map(median, row[mode])) for mode in ("read", "warm")]
            for i, spec in enumerate(row["specs"], offset):
                gain = min(1 - t[i] / min(t[:offset]) for t in timers)
                code = packed(spec)
                scores[key][code].append(gain)
                seen[key][code] = spec
    expected = {
        f"gfx1151/{m}/{n}/{b}/2048/2112/2112" for m in MS for n, b in PAIRS[family]
    }
    assert expected == set(scores)
    # Include the frozen finalists, even where the initial screen looked weak.
    primaries = {}
    for suffix in ("final", "pad_final", "upper_final", "tail_final"):
        path = R / (base + "_" + suffix + ".json")
        if path.is_file():
            primaries.update(read(path))
    plan = {}
    for key, rows in sorted(scores.items()):
        unique = set()
        variants = []
        groups = Counter()

        ranked = sorted(
            rows,
            key=lambda code, scores=rows: (
                0.8 * median(scores[code]) + 0.2 * min(scores[code])
            ),
            reverse=True,
        )
        for s in chain(primaries.get(key, []), (seen[key][code] for code in ranked)):
            if packed(s) in unique or not accepted(family, key, s):
                continue
            cfg = s["config"]
            kind = (cfg["kernel"], "auxiliary" in cfg)
            if groups[kind] >= 4:
                continue
            groups[kind] += 1
            unique.add(packed(s))
            variants.append(s)
            if len(variants) >= 8:
                break
        assert variants
        plan[key] = variants
    return plan


def ordered(family):
    """Pre-screened native wave reductions for M=1 or sub-cap TP2, M=2..5."""
    rows = read(R / "order_pairs" / (family + "_ordered.json"))
    out = {}
    for key, (spec,) in rows.items():
        if not accepted(family, key, spec):
            # QSA order 3/4 is not enabled for gfx1151 in the package.
            spec = dict(spec, order=1)
        assert accepted(family, key, spec) and spec["config"]["reduction"] == 4
        out[key] = [spec]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prior", "ordered"))
    a = p.parse_args()
    combined = {}
    for family in PAIRS:
        rows = globals()[a.mode](family)
        combined.update(rows)
        print(family, len(rows), sum(map(len, rows.values())))
    write(F / f"{a.mode}.json", combined)


if __name__ == "__main__":
    main()
