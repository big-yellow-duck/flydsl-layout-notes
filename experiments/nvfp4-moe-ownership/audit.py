"""Check exact input coverage, hashes, derived policies and interleaved samples."""

import argparse
import csv
import hashlib
import io
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from options import modes, panels, stock
from selection import choices, fit
from tail_policy import alternatives, regressions

HERE = Path(__file__).resolve().parent
ASPECT = HERE.parent / "nvfp4-moe-aspect"
sys.path.insert(0, str(ASPECT))

from report import LESSON, PREPARED, TEST, TRAIN, compare, read, samples, saved

PRIOR = ASPECT / "results/layers.csv"


def verify(doc, full=False, tails=False):
    paths = [
        LESSON,
        PREPARED / "readers.py",
        PREPARED / "common.py",
        *(ASPECT / f for f in ("panels.py", "prepare.py", "sweep.py")),
        *(HERE / f for f in ("options.py", "kernels.py", "screen.py")),
    ]
    if full:
        paths.extend([HERE / "selection.py", HERE / "full.py"])
    if tails:
        paths.extend([HERE / "tail_policy.py", HERE / "tails.py"])
        assert doc["prior_sha256"] == hashlib.sha256(PRIOR.read_bytes()).hexdigest()
    assert doc["sources"] == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }
    keys = [(c["h"], c["i"], c["t"]) for c in doc["cases"]]
    assert len(set(keys)) == len(keys)
    expected = (
        set(regressions(PRIOR))
        if tails
        else {(h, i, t) for h, i in TRAIN | TEST for t in (8, 632)}
    )
    assert set(keys) == expected


def info(c):
    h, i, t = c["h"], c["i"], c["t"]
    return {"split": "test" if (h, i) in TEST else "train", "h": h, "i": i, "t": t}


def stages(screen):
    assert screen["seed"] == 611
    for c in screen["cases"]:
        t = c["t"]
        if t == 632:
            assert 0 < c["split_tiles"] <= c["tiles"] <= 632 * 8
        for role, k in (("gate", c["h"]), ("down", c["i"])):
            labels = [p + "/" + m for p in panels(k) for m in modes(k, t)]
            count = len(labels)
            values = c[role]
            samples(values, labels, count * ((18 + count - 1) // count))
            for label, v in values.items():
                panel, mode = label.split("/")
                base = values[panel + "/" + stock(k, t)]
                wide = values[panel + "/" + mode.replace("m16_", "m32_")]
                yield {
                    **info(c),
                    "role": role,
                    "k": k,
                    "panel": panel,
                    "reader": mode,
                    "median_us": median(v),
                    "default_us": median(base),
                    "vs_default": compare(v, base),
                    "m32_us": median(wide),
                    "vs_m32": compare(v, wide),
                }


def layers(full, fitted):
    physical = {}
    for c in full["cases"]:
        h, i, t = c["h"], c["i"], c["t"]
        assert c["seed"] == 1672
        expected = choices(fitted, h, i, t) if fitted else alternatives(h, i)
        assert c["choices"] == {n: list(pair) for n, pair in expected.items()}
        unique = {}
        reuse = {n: unique.setdefault(pair, n) for n, pair in expected.items()}
        assert reuse == c["reuse"]
        names = [*unique.values(), "11"]
        count = len(names)
        samples(c["steady"], names, 2 * count * ((10 + count - 1) // count))
        samples(c["single"], names, 2 * count)
        for name, (gate, down) in expected.items():
            panels_used = [key.split("/")[0] for key in (gate, down)]
            assert physical.setdefault((name, h, i), panels_used) == panels_used
            key = reuse[name]
            v = c["steady"][key]
            row = {
                **info(c),
                "policy": name,
                "gate": gate,
                "down": down,
                "graph": key,
                "median_us": median(v),
            }
            for other in ("square", "alignment", "native", "joint_panel", "11"):
                if other == "joint_panel" and not fitted:
                    continue
                base = c["steady"][reuse.get(other, other)]
                row[other + "_us"] = median(base)
                row["vs_" + other] = compare(v, base)
            single = c["single"]
            row["single_us"] = median(single[key])
            row["single_11_us"] = median(single["11"])
            row["single_vs_11"] = compare(single[key], single["11"])
            yield row


def summary(rows):
    for split in ("train", "test", "all"):
        print(split, "steady latency saved vs square, alignment, native and stock")
        for name in dict.fromkeys(r["policy"] for r in rows):
            part = [
                r
                for r in rows
                if r["policy"] == name and (split == "all" or r["split"] == split)
            ]
            print(
                f"{name:14}",
                *(
                    f"{saved(part, 'median', b):+6.2f}%"
                    for b in ("square", "alignment", "native", "11")
                ),
                "vs square",
                dict(Counter(r["vs_square"] for r in part)),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    screen, sha = read(args.results, "screen")
    full, _ = read(args.results, "full")
    assert full["screen_sha256"] == sha and full["device"] == screen["device"]
    tails, _ = read(args.results, "tails")
    assert tails["device"] == screen["device"]
    verify(tails, True, True)
    verify(screen)
    verify(full, True)
    stage = list(stages(screen))
    layer = list(layers(full, fit(screen["cases"], TRAIN)))
    tail_rows = list(layers(tails, None))
    for file, rows in (
        ("stages.csv", stage),
        ("layers.csv", layer),
        ("tails.csv", tail_rows),
    ):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.5f}" if isinstance(v, float) else v for k, v in row.items()}
            )
        path = args.results / file
        if args.write:
            path.write_text(stream.getvalue())
        else:
            assert path.read_text() == stream.getvalue(), path
    summary(layer)
    for name in dict.fromkeys(r["policy"] for r in tail_rows):
        part = [r for r in tail_rows if r["policy"] == name]
        ref = "native" if name.startswith("native") else "alignment"
        print(
            name,
            f"{saved(part, 'median', ref):+.2f}% vs {ref}",
            dict(Counter(r["vs_" + ref] for r in part)),
        )
    print(
        "Verified",
        len(stage),
        "projection variants and",
        len(full["cases"]),
        "layer cases and",
        len(tails["cases"]),
        "tail cases",
    )


if __name__ == "__main__":
    main()
