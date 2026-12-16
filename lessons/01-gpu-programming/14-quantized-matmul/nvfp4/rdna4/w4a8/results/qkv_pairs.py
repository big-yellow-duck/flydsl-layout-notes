"""Recompute the fused QKV comparison and update the RDNA 4 model catalog."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from catalog import HERE, TOKENS
from hints import VERSIONS, paired, roofs
from pair_shapes import audited, controls, examples, models
from short import write_csv

NAME = "qkv-pairs"


def collect(folder, backend):
    def records(pattern):
        return [
            json.loads(line)
            for file in sorted(folder.glob(pattern))
            for line in file.read_text().splitlines()
        ]

    return {
        "trials": records("pairs-?.jsonl"),
        "isa": records("isa*.jsonl"),
        "controls": records("control*.jsonl"),
        "sha256": {
            name: hashlib.sha256((backend / name).read_bytes()).hexdigest()
            for name in (
                "rdna4/activation.py",
                "rdna4/config.py",
                "rdna4/wmma.py",
                "rdna4_flydsl.py",
            )
        },
    }


def aggregate(version, rows, devices, confirm=False):
    m, n, k = (rows[0][s] for s in ("m", "n", "k"))
    assert len(rows) == (8 if confirm or (n, k) in models else 4)
    assert {(r["gpu"], r["reverse"]) for r in rows} == {
        (g, c) for g in range(2) for c in (True, False)
    }
    assert len({(r["gpu"], r["seed"]) for r in rows}) == len(rows)
    assert len({r["seed"] for r in rows}) == len(rows) // 2
    stats = defaultdict(list)
    for r in rows:
        assert r["exact"] and not r["delta"] and max(r["relative_l2"]) < 0.005
        assert r["previous"] == r["config"] and r["config"][1] == 32
        assert r["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
        ideal, fused = roofs(m, n, k, devices[str(r["gpu"])])
        stats["paired_change_pct"].append(100 * (paired(r) - 1))
        for label in ("previous", "after"):
            times = r[label + "_layer"]
            assert len(times) == 13 and min(times) > 0
            t = median(times)
            stats[label + "_us"].append(t)
            stats[label + "_fused_pct"].append(100 * fused / t)
            stats[label + "_ideal_pct"].append(100 * ideal / t)
    return dict(
        flydsl=version,
        n=n,
        k=k,
        m=m,
        trials=len(rows),
        faster=sum(x < 0 for x in stats["paired_change_pct"]),
        **{key: median(values) for key, values in stats.items()},
    )


def main():
    def read(name):
        with gzip.open(HERE / f"gfx1201-vllm-{name}.json.gz", "rt") as f:
            return json.load(f)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    parser.add_argument("--backend", type=Path)
    args = parser.parse_args()
    if bool(args.data) != bool(args.backend):
        parser.error("--data and --backend must be provided together")
    runs = (
        {v: collect(d, args.backend) for v, d in zip(VERSIONS, args.data)}
        if args.data
        else read(NAME)
    )
    prior = read("kv-reads")
    assert set(runs) == set(VERSIONS)
    devices = read("initial")["devices"]
    with (HERE / "gfx1201-vllm-kv-reads-catalog.csv").open() as f:
        catalog = list(csv.DictReader(f))
    results = []
    for version, run in sorted(runs.items()):
        assert {
            key
            for key, sha in run["sha256"].items()
            if prior[version]["sha256"][key] != sha
        } == {"rdna4/activation.py"}
        for name, shapes in (("isa", audited), ("controls", controls)):
            assert {(r["n"], r["k"]) for r in run[name]} == set(shapes())
            assert len(run[name]) == len(set(shapes()))
        assert not any(
            r[key]
            for r in run["isa"] + run["controls"]
            for key in (
                "sgpr_spill_count",
                "vgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        )
        groups = defaultdict(list)
        for r in run["trials"]:
            groups[r["n"], r["k"], r["m"]].append(r)
        assert set(groups) == {
            (n, k, m)
            for n, k in examples()
            for m in (range(9, 17) if (n, k) in models else (9, 12, 16))
        }
        for (n, k, m), rows in sorted(groups.items()):
            entry = aggregate(version, rows, devices)
            results.append(entry)
            if (n, k) in models and m in TOKENS:
                (item,) = [
                    r
                    for r in catalog
                    if r["flydsl"] == version
                    and (int(r["n"]), int(r["k"]), int(r["m"])) == (n, k, m)
                ]
                item.update(
                    layer_us=entry["after_us"],
                    ideal_pct=entry["after_ideal_pct"],
                    fused_pct=entry["after_fused_pct"],
                    source=NAME,
                )
        assert (
            sum(r["flydsl"] == version and r["source"] == NAME for r in catalog) == 12
        )
    assert len(catalog) == 798
    if args.data:
        (HERE / f"gfx1201-vllm-{NAME}.json.gz").write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    # Keep the exploratory timings separate from the final selector.
    for name, suffix in (("trials", "-screen"), ("confirm", "-confirm")):
        exploratory = []
        for version, run in sorted(read(NAME + "-search")["boundaries"].items()):
            groups = defaultdict(list)
            for r in run[name]:
                groups[r["n"], r["k"], r["m"]].append(r)
            assert len(groups) == (135 if name == "trials" else 39)
            for _, rows in sorted(groups.items()):
                exploratory.append(
                    aggregate(version, rows, devices, confirm=name == "confirm")
                )
        write_csv(NAME, suffix, exploratory)
    write_csv(NAME, "", results)
    write_csv(NAME, "-catalog", catalog)


if __name__ == "__main__":
    main()
