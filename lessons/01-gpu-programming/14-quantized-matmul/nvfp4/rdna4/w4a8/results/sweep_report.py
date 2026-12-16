"""Check and summarize a fresh layer-only run of the RDNA 3 shape catalog."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import geometric_mean, median

from catalog import HERE, PROJECTIONS, TOKENS
from hints import VERSIONS, roofs
from short import write_csv


def read_archive(name):
    with gzip.open(HERE / f"gfx1201-vllm-{name}.json.gz", "rt") as f:
        return json.load(f)


def collect(folder, backend):
    return {
        "rows": [
            json.loads(line)
            for gpu in (0, 1)
            for line in (folder / f"layer-{gpu}.jsonl").read_text().splitlines()
        ],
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


def summarize(version, run, devices, baseline):
    items = run["rows"]
    assert len(items) == 399
    assert {(r["m"], r["n"], r["k"], r["shard"]) for r in items} == {
        (m, n, k, j % 2) for j, (n, k) in enumerate(PROJECTIONS) for m in TOKENS
    }
    results = []
    for r in sorted(items, key=lambda x: (x["m"], x["n"], x["k"])):
        m, n, k, gpu = (r[s] for s in ("m", "n", "k", "shard"))
        assert 0 <= r["relative_l2"] < 0.005
        assert (
            r["rotation"] % 2 == 0 and r["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
        )
        assert len(r["times"]) == 13 and min(r["times"]) > 0
        ideal, fused = roofs(m, n, k, devices[str(gpu)])
        us = median(r["times"])
        prior = baseline[version, m, n, k]
        results.append(
            {
                "flydsl": version,
                "projection": PROJECTIONS[n, k],
                "m": m,
                "n": n,
                "k": k,
                "gpu": gpu,
                "layer_us": us,
                "ideal_pct": 100 * ideal / us,
                "fused_pct": 100 * fused / us,
                "us_to_85_fused": max(0, us - fused / 0.85),
                "us_to_85_ideal": max(0, us - ideal / 0.85),
                "draft_us": prior,
                "change_from_draft_pct": 100 * (us / prior - 1),
                "relative_l2": r["relative_l2"],
            }
        )
    return results


def summary(rows):
    for v in VERSIONS:
        for group, lo, hi in (
            ("1–8", 1, 8),
            ("9–16", 9, 16),
            ("32", 32, 32),
            ("64", 64, 64),
            ("128", 128, 128),
            ("256–8192", 256, 8192),
            ("All", 1, 8192),
        ):
            sample = [r for r in rows if r["flydsl"] == v and lo <= r["m"] <= hi]
            ideal = [r["ideal_pct"] for r in sample]
            fused = [r["fused_pct"] for r in sample]
            change = geometric_mean(r["layer_us"] / r["draft_us"] for r in sample) - 1
            print(
                f"| {v} | {group} | {len(sample)} | {change:+.2%} | {median(ideal):.1f}% | {median(fused):.1f}% | {sum(x >= 85 for x in ideal)} | {sum(x >= 85 for x in fused)} | {sum(x >= 95 for x in fused)} |"
            )
        misses = Counter(
            r["projection"] for r in rows if r["flydsl"] == v and r["fused_pct"] < 85
        )
        print("Most frequent misses", misses.most_common(4))
    print("Maximum sampled relative L2", max(r["relative_l2"] for r in rows))


def check_compilations(rows):
    assert len(rows) == len(TOKENS) * len(PROJECTIONS)
    assert {(r["m"], r["n"], r["k"]) for r in rows} == {
        (m, n, k) for m in TOKENS for n, k in PROJECTIONS
    }
    builds = [b for row in rows for b in row["compiled"]]
    assert builds
    for t in builds:
        assert t["sgpr_count"] > 0 and t["vgpr_count"] > 0
        assert not any(
            t[key]
            for key in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        )
    print(len(builds), "spill-free builds", Counter(t["kernel"] for t in builds))


def check_warm(run):
    control = {
        (r["m"], r["n"], r["k"]): r
        for r in run["rows"]
        if r["m"] <= 16 and (r["n"], r["k"]) in list(PROJECTIONS)[:2]
    }
    for row in run["warm"]:
        key = row["m"], row["n"], row["k"]
        prior = control.pop(key)
        assert all(row[k] == prior[k] for k in prior if k != "times")
        assert len(row["times"]) == 13 and min(row["times"]) > 0
        if row["m"] == 2:
            print(key, median(prior["times"]), median(row["times"]))
    assert not control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    parser.add_argument("--backend", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--peaks", action="store_true")
    mode.add_argument("--fragment", action="store_true")
    args = parser.parse_args()
    if bool(args.data) != bool(args.backend):
        parser.error("--data and --backend must be provided together")
    source = "peaks" if args.peaks else "qkv-pairs"
    if args.fragment:
        source = "fragment-scale"
    name = source + "-full"
    runs = (
        {v: collect(folder, args.backend) for v, folder in zip(VERSIONS, args.data)}
        if args.data
        else read_archive(name)
    )
    devices = read_archive("initial")["devices"]
    paired = read_archive(source)
    with (HERE / "gfx1201-vllm-mixed.csv").open() as f:
        draft = {
            (r["flydsl"], int(r["m"]), int(r["n"]), int(r["k"])): float(r["before_us"])
            for r in csv.DictReader(f)
        }
    results = []
    for version in VERSIONS:
        assert runs[version]["sha256"] == paired[version]["sha256"]
        if args.peaks or args.fragment:
            if args.data:
                folder = args.data[VERSIONS.index(version)]
                runs[version]["audit"] = [
                    json.loads(line)
                    for file in sorted(folder.glob("isa-*.jsonl"))
                    for line in file.read_text().splitlines()
                ]
                runs[version]["warm"] = [
                    json.loads(line)
                    for file in sorted(folder.glob("warm-*.jsonl"))
                    for line in file.read_text().splitlines()
                ]
            check_compilations(runs[version]["audit"])
            check_warm(runs[version])
        results.extend(summarize(version, runs[version], devices, draft))
    if args.data:
        (HERE / f"gfx1201-vllm-{name}.json.gz").write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    write_csv(name, "", results)
    if args.peaks or args.fragment:
        from arrival_results import budgets

        budgets(results, devices, name)
    summary(results)


if __name__ == "__main__":
    main()
