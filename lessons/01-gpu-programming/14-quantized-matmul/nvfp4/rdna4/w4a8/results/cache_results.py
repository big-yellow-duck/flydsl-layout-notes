"""Check the weight cache trials and rebuild the paired tables and full catalog."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from arrival_results import budgets
from cache_shapes import cases, fused_hint
from catalog import HERE, PROJECTIONS, TOKENS
from hints import VERSIONS, paired, roofs
from short import write_csv
from sweep_report import summary
from wave_results import archive

NAME = "cache"


def collect(folder, backend):
    def read(pattern):
        return [
            json.loads(line)
            for f in sorted(folder.glob(pattern))
            for line in f.read_text().splitlines()
        ]

    return {
        "isa": read("isa*.jsonl"),
        "pairs": read("pairs-?.jsonl"),
        "sha256": {
            name: hashlib.sha256((backend / name).read_bytes()).hexdigest()
            for name in (
                "rdna4/config.py",
                "rdna4/activation.py",
                "rdna4/wmma.py",
                "rdna4_flydsl.py",
            )
        },
    }


def hint(r):
    m, n, k = (r[x] for x in ("m", "n", "k"))
    a = r["activation"]
    if a and a[1]:
        return fused_hint(m, n, k, a)
    new = r["schedule"]
    old = r["previous"]
    if old == new:
        return None
    assert {key for key in old if old[key] != new[key]} == {"right_cache_modifier"}
    return new["right_cache_modifier"]


def validate(d, prior):
    assert {k for k, v in prior["sha256"].items() if d["sha256"][k] != v} == {
        "rdna4/config.py",
        "rdna4/activation.py",
    }
    audited = {}
    for r in d["isa"]:
        assert r["hint"] in (1, 3, 5) and r["loads"] > 0
        assert not any(
            r[key]
            for key in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        )
        for m in r["sizes"]:
            key = (m, r["n"], r["k"])
            assert key not in audited
            audited[key] = r
    groups = defaultdict(list)
    for r in d["pairs"]:
        m, n, k = (r[x] for x in ("m", "n", "k"))
        key = (m, n, k)
        if hint(r) is not None:
            meta = audited[key]
            assert meta["hint"] == hint(r)
            if meta["activation"]:
                assert meta["activation"] == r["activation"]
            else:
                assert meta["schedule"] == r["schedule"]
        else:
            assert key not in audited
        assert (
            r["rotation"] % 2 == 0 and r["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
        )
        assert r["exact"] and 0 <= r["relative_l2"] < 0.005
        for tag in ("previous", "after"):
            values = r[tag + "_layer"]
            assert len(values) == 13 and min(values) > 0
        groups[key].append(r)
    assert set(groups) == {(m, n, k) for n, k, sizes in cases() for m in sizes}
    for a, b in groups.values():
        assert (
            a["seed"] == b["seed"]
            and a["reverse"] != b["reverse"]
            and {a["gpu"], b["gpu"]} == {0, 1}
        )
        assert (a["activation"], a["schedule"], a["previous"]) == (
            b["activation"],
            b["schedule"],
            b["previous"],
        )
    return groups


def combine(v, key, rows, devices):
    m, n, k = key
    mode = hint(rows[0])
    act = rows[0]["activation"]
    kind = (
        "control"
        if mode is None
        else "fused"
        if act and act[1]
        else "register"
        if rows[0]["schedule"]["right_in_registers"]
        else "LDS"
    )
    stats = defaultdict(list)
    for r in rows:
        ideal, fused = roofs(m, n, k, devices[str(r["gpu"])])
        for tag in ("previous", "after"):
            us = median(r[tag + "_layer"])
            stats[tag + "_us"].append(us)
            stats[tag + "_ideal_pct"].append(100 * ideal / us)
            stats[tag + "_fused_pct"].append(100 * fused / us)
            if tag == "after":
                stats["us_to_85_ideal"].append(max(0, us - ideal / 0.85))
                stats["us_to_85_fused"].append(max(0, us - fused / 0.85))
        stats["paired_change_pct"].append((paired(r) - 1) * 100)
    return dict(
        flydsl=v,
        projection=PROJECTIONS[n, k],
        m=m,
        n=n,
        k=k,
        path=kind,
        hint=mode,
        wins=sum(x < 0 for x in stats["paired_change_pct"]),
        relative_l2=max(r["relative_l2"] for r in rows),
        **{k: median(t) for k, t in stats.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs=2, type=Path, metavar=("DIR041", "DIR055"))
    parser.add_argument("--backend", type=Path)
    args = parser.parse_args()
    if bool(args.data) != bool(args.backend):
        parser.error("--data and --backend must be used together")
    runs = (
        {v: collect(folder, args.backend) for v, folder in zip(VERSIONS, args.data)}
        if args.data
        else archive(NAME)
    )
    devices = archive("initial")["devices"]
    prior = archive("arrivals")
    with (HERE / "gfx1201-vllm-arrivals-catalog.csv").open() as f:
        baseline = {
            (r["flydsl"], int(r["m"]), int(r["n"]), int(r["k"])): float(r["draft_us"])
            for r in csv.DictReader(f)
        }
    pairs = []
    catalog = []
    for v in VERSIONS:
        groups = validate(runs[v], prior[v])
        for key, rows in sorted(groups.items()):
            m, n, k = key
            r = combine(v, key, rows, devices)
            pairs.append(r)
            if m not in TOKENS:
                continue
            draft = baseline[v, m, n, k]
            us = r["after_us"]
            catalog.append(
                {
                    "flydsl": v,
                    "projection": r["projection"],
                    "m": m,
                    "n": n,
                    "k": k,
                    "gpu": "both",
                    "layer_us": us,
                    "ideal_pct": r["after_ideal_pct"],
                    "fused_pct": r["after_fused_pct"],
                    "us_to_85_fused": r["us_to_85_fused"],
                    "us_to_85_ideal": r["us_to_85_ideal"],
                    "draft_us": draft,
                    "change_from_draft_pct": 100 * (us / draft - 1),
                    "relative_l2": r["relative_l2"],
                    "source": NAME,
                }
            )
        for path in ("control", "LDS", "register", "fused", "changed"):
            ts = [
                1 + r["paired_change_pct"] / 100
                for r in pairs
                if r["flydsl"] == v
                and (
                    r["path"] == path or (path == "changed" and r["path"] != "control")
                )
            ]
            if ts:
                print(
                    v,
                    path,
                    sum(x < 1 for x in ts),
                    len(ts),
                    f"{geometric_mean(ts) - 1:+.2%}",
                )
    assert len(catalog) == len(baseline) == 798
    if args.data:
        (HERE / f"gfx1201-vllm-{NAME}.json.gz").write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    write_csv(NAME, "", pairs)
    write_csv(NAME, "-catalog", catalog)
    budgets(catalog, devices, NAME)
    summary(catalog)


if __name__ == "__main__":
    main()
