"""Verify RDNA 4 prefill trials and refresh the two-input model catalog."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

from arrival_results import budgets
from cache_results import collect
from catalog import HERE, PROJECTIONS, TOKENS
from hints import VERSIONS, paired, roofs
from pipeline_shapes import cases, rotation
from short import write_csv
from sweep_report import summary
from wave_results import archive

NAME = "pipeline"


def load(folder, backend):
    d = collect(folder, backend)
    d["overlap"] = json.loads((folder / "overlap.jsonl").read_text())
    return d


def validate(d, prev):
    assert {p for p, h in d["sha256"].items() if prev["sha256"][p] != h} == {
        "rdna4/activation.py",
        "rdna4/config.py",
    }
    mixed = d["overlap"]
    for name in ("isa", "short_isa", "tall_isa"):
        assert mixed[name]["lu_loads"] > 0
    for r in [*d["isa"], *(mixed[k] for k in ("isa", "short_isa", "tall_isa"))]:
        assert not any(
            r[k]
            for k in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "scratch_ops",
                "private_segment_fixed_size",
            )
        )
    assert len(mixed["checks"]) == 114
    assert all(0 <= r["relative_l2"] < 0.005 for r in mixed["checks"])
    assert len(d["isa"]) == 22
    assert sum(bool(r["width"]) for r in d["isa"]) == 18
    audited = {}
    for r in d["isa"]:
        assert r["loads"] > 0
        assert r["hint"] == ("TH_LOAD_NT_HT" if r["width"] else "TH_LOAD_RT_NT")
        for key in r["shapes"]:
            assert tuple(key) not in audited
            audited[tuple(key)] = r
    groups = defaultdict(list)
    for r in d["pairs"]:
        m, n, k = (r["m"], r["n"], r["k"])
        assert (
            r["rotation"] % 2 == 0 and r["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
        )
        assert r["inputs"] == (rotation(m, k, r["rotation"]) if r["fresh"] else 2)
        assert r["exact"] and 0 <= r["relative_l2"] < 0.005
        assert r["activation"] == r["previous_activation"]
        assert r["chunks"] == r["previous_chunks"]
        if r["chunks"]:
            assert sum(r["chunks"]) == m and min(r["chunks"]) > 0
        diff = {p for p, x in r["schedule"].items() if x != r["previous"][p]}
        assert diff <= {"left_cache_modifier", "right_cache_modifier"}
        assert bool(diff) == ((n, k) == (576, 7168) and 16 < m <= 128)
        if diff:
            assert r["schedule"]["left_cache_modifier"] == (5 if m < 48 else 0)
            assert r["schedule"]["right_cache_modifier"] == 5
            assert audited[m, n, k]["tile"] == r["schedule"]
        if n == 96:
            assert r["stream"] == (
                448 <= m <= 455 or 513 <= m <= 1280 or 2048 < m < 2688
            )
        if r["stream"] != r["previous_stream"]:
            assert audited[m, n, k]["width"] == r["activation"][0] and r["stream"]
        for t in ("previous_layer", "after_layer"):
            assert len(r[t]) == 13 and min(r[t]) > 0
        groups[m, n, k, r["fresh"]].append(r)
    assert set(groups) == {
        (m, n, k, fresh) for n, k, ms in cases() for m in ms for fresh in (False, True)
    }
    for a, b in groups.values():
        assert (
            a["seed"] == b["seed"]
            and a["reverse"] != b["reverse"]
            and {a["gpu"], b["gpu"]} == {0, 1}
        )
        assert all(
            a[k] == b[k]
            for k in ("schedule", "previous", "chunks", "activation", "inputs")
        )
    return groups


def combine(v, key, rows, devices):
    m, n, k, fresh = key
    r = rows[0]
    path = (
        "mixed"
        if r["chunks"]
        else "wmma"
        if r["schedule"] != r["previous"]
        else "conversion"
        if r["stream"] != r["previous_stream"]
        else "control"
    )
    stats = defaultdict(list)
    for t in rows:
        ideal, fused = roofs(m, n, k, devices[str(t["gpu"])])
        for tag in ("previous", "after"):
            us = median(t[tag + "_layer"])
            stats[tag + "_us"].append(us)
            stats[tag + "_ideal_pct"].append(100 * ideal / us)
            stats[tag + "_fused_pct"].append(100 * fused / us)
            if tag == "after":
                stats["us_to_85_ideal"].append(max(0, us - ideal / 0.85))
                stats["us_to_85_fused"].append(max(0, us - fused / 0.85))
        stats["paired_change_pct"].append(100 * (paired(t) - 1))
    return dict(
        flydsl=v,
        projection=PROJECTIONS[n, k],
        m=m,
        n=n,
        k=k,
        path=path,
        pattern="rotating" if fresh else "two",
        inputs=r["inputs"],
        layers=r["rotation"],
        wins=sum(x < 0 for x in stats["paired_change_pct"]),
        relative_l2=max(t["relative_l2"] for t in rows),
        **{p: median(a) for p, a in stats.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    parser.add_argument("--backend", type=Path)
    args = parser.parse_args()
    if bool(args.data) != bool(args.backend):
        parser.error("provide both --backend and --data")
    runs = (
        {v: load(folder, args.backend) for v, folder in zip(VERSIONS, args.data)}
        if args.data
        else archive(NAME)
    )
    devices = archive("initial")["devices"]
    prev = archive("cache")
    catalog = []
    with (HERE / "gfx1201-vllm-cache-catalog.csv").open() as file:
        for r in csv.DictReader(file):
            for p in ("m", "n", "k"):
                r[p] = int(r[p])
            for p in (
                "layer_us",
                "ideal_pct",
                "fused_pct",
                "us_to_85_fused",
                "us_to_85_ideal",
                "draft_us",
                "change_from_draft_pct",
                "relative_l2",
            ):
                r[p] = float(r[p])
            catalog.append(r)
    baseline = {(r["flydsl"], r["m"], r["n"], r["k"]): r for r in catalog}
    assert len(baseline) == len(catalog) == 798
    pairs = []
    for v in VERSIONS:
        for key, rows in sorted(validate(runs[v], prev[v]).items()):
            r = combine(v, key, rows, devices)
            pairs.append(r)
            m, n, k, fresh = key
            if m in TOKENS and not fresh and r["path"] != "control":
                b = baseline[v, m, n, k]
                b.update(
                    layer_us=r["after_us"],
                    ideal_pct=r["after_ideal_pct"],
                    fused_pct=r["after_fused_pct"],
                    us_to_85_ideal=r["us_to_85_ideal"],
                    us_to_85_fused=r["us_to_85_fused"],
                    change_from_draft_pct=100 * (r["after_us"] / b["draft_us"] - 1),
                    relative_l2=r["relative_l2"],
                    source=NAME,
                )
        assert sum(r["source"] == NAME and r["flydsl"] == v for r in catalog) == 25
        for path in ("conversion", "wmma", "mixed", "control", "changed"):
            for pattern in ("two", "rotating"):
                values = [
                    1 + r["paired_change_pct"] / 100
                    for r in pairs
                    if r["flydsl"] == v
                    and (
                        r["path"] == path
                        or (path == "changed" and r["path"] != "control")
                    )
                    and r["pattern"] == pattern
                ]
                if values:
                    print(
                        v,
                        path,
                        pattern,
                        sum(x < 1 for x in values),
                        len(values),
                        f"{geometric_mean(values) - 1:+.2%}",
                    )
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
