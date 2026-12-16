"""Regenerate the WMMA comparisons and update the full selector catalog."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from catalog import HERE
from hints import VERSIONS, paired, roofs
from short import write_csv
from sweep_report import summary
from wave_shapes import cases, covered, neighbors, primary, skip_barrier, spread_rows

NAME = "waves"


def archive(name):
    with gzip.open(HERE / f"gfx1201-vllm-{name}.json.gz", "rt") as f:
        return json.load(f)


def collect(folder, backend):
    def records(pattern):
        return [
            json.loads(line)
            for f in sorted(folder.glob(pattern))
            for line in f.read_text().splitlines()
        ]

    return {
        "drain": records("drain-?.jsonl"),
        "spread": records("spread-?.jsonl"),
        "tiles": records("isa*.jsonl"),
        "short": records("spread[0-9]*.jsonl"),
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


def audit(run, baseline):
    assert {
        name
        for name, value in run["sha256"].items()
        if baseline["sha256"][name] != value
    } == {"rdna4/activation.py", "rdna4/wmma.py"}
    assert len(run["tiles"]) == len({(n, k) for _, n, k in cases()})
    assert {(m, r["n"], r["k"]) for r in run["tiles"] for m in r["sizes"]} == set(
        cases()
    )
    assert len(run["short"]) == len(set(covered()))
    assert {(r["n"], r["k"]) for r in run["short"]} == set(covered())
    reports = list(run["short"])
    for r in run["tiles"]:
        assert r["before"]["barriers"] == r["after"]["barriers"] + skip_barrier(
            r["n"], r["k"]
        )
        reports.extend([r["before"], r["after"]])
    for r in reports:
        assert not any(
            r[name]
            for name in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        )


def aggregate(version, tag, key, rows, devices):
    m, n, k = key
    full = primary(n, k) if tag == "spread" else (n, k) == (6144, 4096)
    trials = range(4 if full else 1)
    assert len(rows) == len(trials) * 2
    assert {(r["gpu"], r["trial"]) for r in rows} == {
        (g, i) for g in range(2) for i in trials
    }
    assert {r["reverse"] for r in rows} == {True, False}
    stats = defaultdict(list)
    for r in rows:
        assert (
            r["rotation"] % 2 == 0 and r["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
        )
        assert r["config"] == r["previous"] and max(r["relative_l2"]) < 0.005
        if tag == "spread":
            assert r["exact"] and not r["delta"] and r["config"][1:] == [32, 8]
        ideal, fused = roofs(m, n, k, devices[str(r["gpu"])])
        stats["paired_change_pct"].append(100 * (paired(r) - 1))
        for name in ("previous", "after"):
            times = r[name + "_layer"]
            assert len(times) == 13 and min(times) > 0
            us = median(times)
            if name == "after":
                stats["us_to_85_ideal"].append(max(0, us - ideal / 0.85))
                stats["us_to_85_fused"].append(max(0, us - fused / 0.85))
            stats[name + "_us"].append(us)
            stats[name + "_ideal_pct"].append(100 * ideal / us)
            stats[name + "_fused_pct"].append(100 * fused / us)
    return dict(
        flydsl=version,
        path=tag,
        changed=skip_barrier(n, k) if tag == "drain" else spread_rows(n, k),
        m=m,
        n=n,
        k=k,
        trials=len(rows),
        relative_l2=max(r["relative_l2"][1] for r in rows),
        wins=sum(x < 0 for x in stats["paired_change_pct"]),
        **{k: median(v) for k, v in stats.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    parser.add_argument("--backend", type=Path)
    args = parser.parse_args()
    if bool(args.data) != bool(args.backend):
        parser.error("--data and --backend must be provided together")
    runs = (
        {v: collect(d, args.backend) for v, d in zip(VERSIONS, args.data)}
        if args.data
        else archive(NAME)
    )
    baseline = archive("qkv-pairs-full")
    devices = archive("initial")["devices"]
    with (HERE / "gfx1201-vllm-qkv-pairs-full.csv").open() as f:
        catalog = []
        for r in csv.DictReader(f):
            row = {
                key: float(value)
                for key, value in r.items()
                if key not in ("projection", "flydsl", "gpu", "m", "n", "k")
            }
            catalog.append(
                dict(
                    flydsl=r["flydsl"],
                    projection=r["projection"],
                    m=int(r["m"]),
                    n=int(r["n"]),
                    k=int(r["k"]),
                    gpu=r["gpu"],
                    **row,
                    source="qkv-pairs-full",
                )
            )
    lookup = {(r["flydsl"], r["m"], r["n"], r["k"]): r for r in catalog}
    assert len(lookup) == len(catalog) == 798
    results = []
    for v in VERSIONS:
        run = runs[v]
        audit(run, baseline[v])
        for tag in ("drain", "spread"):
            groups = defaultdict(list)
            for r in run[tag]:
                groups[r["m"], r["n"], r["k"]].append(r)
            expected = (
                set(cases())
                if tag == "drain"
                else {(m, n, k) for n, k in neighbors() for m in range(5, 9)}
            )
            assert set(groups) == expected
            points = []
            for key, rows in sorted(groups.items()):
                result = aggregate(v, tag, key, rows, devices)
                results.append(result)
                if not result["changed"]:
                    continue
                points.append(1 + result["paired_change_pct"] / 100)
                item = lookup.get((v, *key))
                if item is None:
                    continue
                us = result["after_us"]
                item.update(
                    gpu="both",
                    layer_us=us,
                    us_to_85_ideal=result["us_to_85_ideal"],
                    us_to_85_fused=result["us_to_85_fused"],
                    change_from_draft_pct=100 * (us / item["draft_us"] - 1),
                    relative_l2=result["relative_l2"],
                    ideal_pct=result["after_ideal_pct"],
                    fused_pct=result["after_fused_pct"],
                    source=tag,
                )
            print(
                v,
                tag,
                len(points),
                sum(x < 1 for x in points),
                f"{geometric_mean(points) - 1:+.2%}",
            )
        assert (
            sum(r["flydsl"] == v and r["source"] != "qkv-pairs-full" for r in catalog)
            == 13
        )
    if args.data:
        (HERE / f"gfx1201-vllm-{NAME}.json.gz").write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    write_csv(NAME, "", results)
    write_csv(NAME, "-catalog", catalog)
    summary(catalog)


if __name__ == "__main__":
    main()
