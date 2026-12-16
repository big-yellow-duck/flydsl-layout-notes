"""Verify the paired dot and split-K measurements and refresh catalog coverage."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from arrival_shapes import SPLITS, dots, splits
from catalog import HERE
from hints import VERSIONS, paired, roofs
from short import write_csv
from sweep_report import summary
from wave_results import archive

NAME = "arrivals"
PATHS = {0: "split", 1: "single", 16: "panel"}


def collect(folder, backend):
    def read(pattern):
        return [
            json.loads(line)
            for path in sorted(folder.glob(pattern))
            for line in path.read_text().splitlines()
        ]

    return {
        "isa": read("isa*.jsonl"),
        "pairs": read("pairs-?.jsonl"),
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


def audit(data, control):
    assert {p for p, d in data["sha256"].items() if control["sha256"][p] != d} == {
        "rdna4/activation.py",
        "rdna4/config.py",
        "rdna4/wmma.py",
    }
    expected = {(n, k, c): sizes for n, k, c, sizes in [*splits(), *dots(full=True)]}
    assert len(data["isa"]) == len(expected)
    for r in data["isa"]:
        assert expected.pop((r["n"], r["k"], r["columns"])) == r["sizes"]
        assert bool(r["atomics"]) == (r["columns"] == 0)
        assert bool(r["packed_max"]) == (r["columns"] > 0)
        assert not any(
            r[key]
            for key in (
                "sgpr_spill_count",
                "vgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        )


def aggregate(version, key, rows, devices):
    m, n, k, c = key
    count = 4 if (n, k) == (96, 5120) else 2 if (n, k) in SPLITS else 1
    assert len(rows) == 2 * count
    assert {(r["gpu"], r["trial"]) for r in rows} == {
        (gpu, trial) for gpu in range(2) for trial in range(count)
    }
    stats = defaultdict(list)
    for r in rows:
        assert (
            r["rotation"] % 2 == 0 and r["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
        )
        assert r["config"] == r["previous"] and max(r["relative_l2"]) < 0.005
        if c:
            assert r["exact"] and not r["delta"] and r["config"][:2] == [16, c]
        else:
            assert r["config"]["group_tile_m"] == 48 and r["config"]["split_k"] in (
                2,
                4,
            )
        ideal, fused = roofs(m, n, k, devices[str(r["gpu"])])
        for tag in ("previous", "after"):
            ts = r[f"{tag}_layer"]
            assert len(ts) == 13 and min(ts) > 0
            us = median(ts)
            stats[tag + "_us"].append(us)
            stats[tag + "_ideal_pct"].append(100 * ideal / us)
            stats[tag + "_fused_pct"].append(100 * fused / us)
            if tag == "after":
                stats["us_to_85_ideal"].append(max(0, us - ideal / 0.85))
                stats["us_to_85_fused"].append(max(0, us - fused / 0.85))
        stats["paired_change_pct"].append(100 * (paired(r) - 1))
    for trial in range(count):
        group = [r for r in rows if r["trial"] == trial]
        assert {r["reverse"] for r in group} == {True, False}
        assert len({r["seed"] for r in group}) == 1
    return dict(
        flydsl=version,
        path=PATHS[c],
        m=m,
        n=n,
        k=k,
        trials=len(rows),
        wins=sum(t < 0 for t in stats["paired_change_pct"]),
        relative_l2=max(r["relative_l2"][1] for r in rows),
        **{p: median(x) for p, x in stats.items()},
    )


def current_catalog():
    with (HERE / "gfx1201-vllm-waves-catalog.csv").open() as file:
        rows = list(csv.DictReader(file))
    index = {}
    for row in rows:
        for p in ("m", "n", "k"):
            row[p] = int(row[p])
        for p in ("layer_us", "draft_us", "relative_l2", "ideal_pct", "fused_pct"):
            row[p] = float(row[p])
        index[row["flydsl"], row["m"], row["n"], row["k"]] = row
    assert len(rows) == len(index) == 798
    return index


def budgets(catalog, devices, name=NAME):
    rate = max(
        float(t["tflops"])
        for gpu in devices.values()
        for t in gpu["loops"]
        if t["mode"] == "both"
    )
    node_us = median(json.loads((HERE / "launch.json").read_text())["486"])
    rows = []
    for item in catalog:
        m, n, k = (item[key] for key in ("m", "n", "k"))
        work = 2 * m * n * k
        size = n * k * 9 // 16 + 4 + 2 * m * (n + k)
        target = max(size / 640e3, work / 383e6) / 0.85
        math_us = work / (rate * 1e6)
        if item["ideal_pct"] >= 85:
            status = "reached"
        elif target < node_us:
            status = "dispatch"
        elif target < math_us:
            status = "compute"
        else:
            status = "remaining"
        rows.append(
            {
                "flydsl": item["flydsl"],
                "projection": item["projection"],
                "m": m,
                "n": n,
                "k": k,
                "category": status,
                "layer_us": item["layer_us"],
                "target_us": target,
                "graph_control_us": node_us,
                "decode_compute_us": math_us,
                "ideal_pct": item["ideal_pct"],
                "fused_pct": item["fused_pct"],
                "us_to_85_ideal": item["us_to_85_ideal"],
                "us_to_85_fused": item["us_to_85_fused"],
            }
        )
    rows.sort(key=lambda r: (r["flydsl"], r["category"], -float(r["us_to_85_fused"])))
    write_csv(name, "-budgets", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    parser.add_argument("--backend", type=Path)
    args = parser.parse_args()
    if bool(args.data) != bool(args.backend):
        parser.error("--data and --backend must be provided together")
    runs = (
        {v: collect(p, args.backend) for v, p in zip(VERSIONS, args.data)}
        if args.data
        else archive(NAME)
    )
    devices = archive("initial")["devices"]
    control = archive("waves")
    catalog = current_catalog()
    results = []
    for v in VERSIONS:
        run = runs[v]
        audit(run, control[v])
        groups = defaultdict(list)
        for r in run["pairs"]:
            groups[r["m"], r["n"], r["k"], r["columns"]].append(r)
        assert set(groups) == {
            (m, n, k, c) for n, k, c, sizes in [*splits(), *dots()] for m in sizes
        }
        changed = []
        for key, rows in sorted(groups.items()):
            result = aggregate(v, key, rows, devices)
            results.append(result)
            item = catalog.get((v, *key[:3]))
            if item is None:
                continue
            changed.append(key[:3])
            us = result["after_us"]
            item.update(
                gpu="both",
                layer_us=us,
                ideal_pct=result["after_ideal_pct"],
                fused_pct=result["after_fused_pct"],
                us_to_85_ideal=result["us_to_85_ideal"],
                us_to_85_fused=result["us_to_85_fused"],
                relative_l2=result["relative_l2"],
                change_from_draft_pct=100 * (us / item["draft_us"] - 1),
                source=result["path"],
            )
        assert changed == [(1, 96, 5120), (9, 96, 5120)]
        for mode in PATHS.values():
            ratios = [
                1 + r["paired_change_pct"] / 100
                for r in results
                if r["flydsl"] == v and r["path"] == mode
            ]
            print(
                v,
                mode,
                sum(x < 1 for x in ratios),
                len(ratios),
                f"{geometric_mean(ratios) - 1:+.2%}",
            )
    if args.data:
        (HERE / f"gfx1201-vllm-{NAME}.json.gz").write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    write_csv(NAME, "", results)
    write_csv(NAME, "-catalog", list(catalog.values()))
    budgets(catalog.values(), devices)
    summary(list(catalog.values()))


if __name__ == "__main__":
    main()
