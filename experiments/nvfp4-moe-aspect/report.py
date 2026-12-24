"""Audit the saved benchmarks and regenerate per-case comparisons without a GPU."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

from policy import CANDIDATES, calibrate, choose, fit, legal

HERE = Path(__file__).resolve().parent
PREPARED = HERE.parent / "nvfp4-moe-prepared"
LESSON = (
    HERE.parents[1]
    / "lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16/11-integrated-dispatch/solution.py"
)
TRAIN = {(h, i) for h in (1536, 2048, 2304) for i in (512, 768, 1024, 1152)}
TEST = {(2560, 640), (2816, 704), (3072, 1536), (1792, 896), (1920, 960), (2048, 640)}


def read(folder, name):
    path = folder / f"{name}.json"
    raw = (
        path.read_bytes()
        if path.exists()
        else gzip.decompress(path.with_suffix(".json.gz").read_bytes())
    )
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def check(doc, shapes, full=False):
    paths = [
        LESSON,
        PREPARED / "readers.py",
        PREPARED / "common.py",
        HERE / "panels.py",
        HERE / "prepare.py",
        HERE / "sweep.py",
    ]
    if full:
        paths += [HERE / "policy.py", HERE / "layer_check.py"]
    assert doc["sources"] == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }
    keys = [(c["h"], c["i"], c["t"]) for c in doc["cases"]]
    assert len(keys) == len(set(keys))
    assert set(keys) == {(h, i, t) for h, i in shapes for t in (8, 632)}


def samples(data, names, rounds):
    assert data.keys() == set(names)
    for values in data.values():
        assert len(values) == rounds and all(v > 0 and isfinite(v) for v in values)


def compare(values, baseline):
    if values is baseline:
        return "same"
    wins = sum(x < y for x, y in zip(values, baseline, strict=True))
    losses = sum(x > y for x, y in zip(values, baseline, strict=True))
    if median(values) < median(baseline) and 2 * wins > len(values):
        return "win"
    return (
        "loss"
        if median(values) > median(baseline) and 2 * losses > len(values)
        else "unclear"
    )


def stages(doc, rules, tuned):
    for c in doc["cases"]:
        h, i, t = c["h"], c["i"], c["t"]
        assert c["seed"] == 611 and c["schedule"] == ("STRIPS" if t == 8 else "MEDIUM")
        layouts = choose(h, i, rules, tuned)
        for j, (r, (role, n, k)) in enumerate(
            zip(c["projections"], [("gate", 2 * i, h), ("down", h, i)], strict=True)
        ):
            assert (r["role"], r["n"], r["k"]) == (role, n, k)
            us = r["us"]
            samples(us, [p for p in CANDIDATES if legal(p, n, k) == p], 2 * len(us))
            best = min(us, key=lambda p: median(us[p]))
            yield dict(
                split=doc["split"],
                h=h,
                i=i,
                t=t,
                role=role,
                n=n,
                k=k,
                ratio=n / k,
                active=c["active"],
                best=best,
                best_us=median(us[best]),
                **{name: pair[j] for name, pair in layouts.items()},
                **{name + "_us": median(us[pair[j]]) for name, pair in layouts.items()},
            )


def layers(doc, rules, tuned):
    for c in doc["cases"]:
        h, i, t = c["h"], c["i"], c["t"]
        assert c["seed"] == 1672
        layouts = choose(h, i, rules, tuned)
        assert c["choices"] == {p: list(pair) for p, pair in layouts.items()}
        unique = {}
        aliases = {
            name: unique.setdefault(pair, name) for name, pair in layouts.items()
        }
        assert aliases == c["reuse"]
        count = len(unique) + 1
        samples(
            c["steady"],
            [*unique.values(), "11"],
            2 * count * ((10 + count - 1) // count),
        )
        samples(c["single"], [*unique.values(), "11"], 2 * count)
        samples(c["setup"], unique.values(), 6)
        steady = c["steady"]
        for name, (gate, down) in layouts.items():
            key = aliases[name]
            values = steady[key]
            delta = median(steady["11"]) - median(values)
            setup = median(c["setup"][key])
            wins = compare(values, steady["11"])
            yield {
                "split": "test" if (h, i) in TEST else "train",
                "h": h,
                "i": i,
                "t": t,
                "policy": name,
                "gate": gate,
                "down": down,
                "graph": key,
                "steady_us": median(values),
                "square_us": median(steady["square"]),
                "native_us": median(steady["native"]),
                "stock_us": median(steady["11"]),
                "vs_square": compare(values, steady["square"]),
                "vs_native": compare(values, steady["native"]),
                "vs_stock": wins,
                "setup_us": setup,
                "estimated_calls_to_beat_stock": int(setup / delta) + 1
                if wins == "win"
                else "",
                "single_us": median(c["single"][key]),
                "single_stock_us": median(c["single"]["11"]),
                "single_vs_stock": compare(c["single"][key], c["single"]["11"]),
            }


def saved(rows, candidate, baseline):
    return 100 * (
        1 - geometric_mean(r[candidate + "_us"] / r[baseline + "_us"] for r in rows)
    )


def summary(rows, baseline, name, layer):
    chosen = [r for r in rows if r["policy"] == name] if layer else rows
    key = "steady" if layer else name
    return " ".join(
        f"{saved(part, key, baseline):+6.2f}%"
        for part in [chosen] + [[r for r in chosen if r["t"] == t] for t in (8, 632)]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    train, sha1 = read(args.results, "train")
    test, sha2 = read(args.results, "test")
    full, _ = read(args.results, "full")
    assert train["split"] == "train" and test["split"] == "test"
    assert full["sweeps"] == {"train.json": sha1, "test.json": sha2}
    assert train["device"] == test["device"] == full["device"]
    check(train, TRAIN)
    check(test, TEST)
    check(full, TRAIN | TEST, True)
    rules = fit(train["cases"])
    tuned = calibrate(train["cases"] + test["cases"])
    print("Fitted on training projections", rules)
    stage = list(stages(train, rules, tuned)) + list(stages(test, rules, tuned))
    layer = list(layers(full, rules, tuned))
    for name, rows in (("stages", stage), ("layers", layer)):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.5f}" if isinstance(v, float) else v for k, v in row.items()}
            )
        path = args.results / f"{name}.csv"
        if args.write:
            path.write_text(stream.getvalue())
        else:
            assert path.read_text() == stream.getvalue(), path

    for split in ("train", "test"):
        s = [r for r in stage if r["split"] == split]
        l = [r for r in layer if r["split"] == split]
        print(
            split,
            "latency saved vs 64x64 (all, T8, T632) for stages and layers, then layers vs cached native",
        )
        for name in full["cases"][0]["choices"]:
            print(
                f"{name:10}",
                summary(s, "square", name, False),
                summary(l, "square", name, True),
                summary(l, "native", name, True),
            )
    print("Valid", len(stage), "stages and", len(full["cases"]), "full cases")


if __name__ == "__main__":
    main()
