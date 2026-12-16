"""Verify the 64- and 80-row WMMA results and rebuild the roofline tables."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

import band_shapes
import panel_shapes
from arrival_results import budgets
from cache_results import collect
from catalog import HERE, PROJECTIONS, TOKENS
from hints import VERSIONS, paired, roofs
from short import write_csv
from sweep_report import summary
from wave_results import archive


def changes(m, n, k):
    # In this test grid the 2048-column tiles use four K partitions.
    return 64 < m <= 80 and n >= 2048 and (n != 2048 or k % 512 == 0)


def validate(d, prev, *, band=False):
    shapes = band_shapes if band else panel_shapes
    audit_cases = shapes.cases if band else shapes.audit_cases
    changed = band_shapes.changes if band else changes
    assert {p for p, h in d["sha256"].items() if prev["sha256"][p] != h} == {
        "rdna4/config.py",
        "rdna4/wmma.py",
    }
    audited = {}
    for r in d["isa"]:
        assert not any(
            r[key]
            for key in (
                "vgpr_spill_count",
                "sgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        )
        assert r["loads"] > 0
        n, k = r["n"], r["k"]
        tile = r["schedule"]
        assert (
            r["hint"]
            == tile["right_cache_modifier"]
            == (1 if band or (n <= 8192 and k <= 8192) else 5)
        )
        assert [
            tile[key]
            for key in (
                "group_tile_m",
                "group_tile_n",
                "stage_k",
                "waves_per_group_m",
                "waves_per_group_n",
            )
        ] == [64 if band else 80, 64, 128, 1, 4]
        assert k % (128 * tile["split_k"]) == 0
        for m in r["sizes"]:
            assert (m, n, k) not in audited
            audited[m, n, k] = tile
    assert set(audited) == {
        (m, n, k) for n, k, ms in audit_cases() for m in ms if changed(m, n, k)
    }
    groups = defaultdict(list)
    for r in d["pairs"]:
        m, n, k = r["m"], r["n"], r["k"]
        assert (
            r["rotation"] % 2 == 0 and r["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
        )
        assert r["exact"] and 0 <= r["relative_l2"] < 0.005
        assert r["schedule"]["split_k"] == r["previous"]["split_k"]
        assert (r["schedule"] != r["previous"]) == changed(m, n, k)
        if changed(m, n, k):
            assert audited[m, n, k] == r["schedule"]
            assert r["previous"]["group_tile_m"] == (64 if band else 96)
            assert r["previous"]["waves_per_group_m"] == 2
            assert r["previous"]["waves_per_group_n"] == 2
        for t in ("previous_layer", "after_layer"):
            assert len(r[t]) == 13 and min(r[t]) > 0
        groups[m, n, k].append(r)
    assert set(groups) == {(m, n, k) for n, k, ms in shapes.cases() for m in ms}
    for a, b in groups.values():
        assert a["reverse"] != b["reverse"] and {a["gpu"], b["gpu"]} == {0, 1}
        assert all(
            a[x] == b[x]
            for x in ("schedule", "previous", "seed", "rotation", "activation")
        )
    return groups


def combine(v, key, rows, devices):
    m, n, k = key
    r = rows[0]
    path = (
        ("model" if (n, k) in PROJECTIONS else "boundary")
        if r["previous"] != r["schedule"]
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
        projection=PROJECTIONS.get((n, k), "boundary"),
        m=m,
        n=n,
        k=k,
        path=path,
        layers=r["rotation"],
        wins=sum(x < 0 for x in stats["paired_change_pct"]),
        relative_l2=max(t["relative_l2"] for t in rows),
        **{p: median(a) for p, a in stats.items()},
    )


def refresh_catalog(pairs, devices, *, name, previous, changed):
    suffix = "" if previous.endswith("-full") else "-catalog"
    with (HERE / f"gfx1201-vllm-{previous}{suffix}.csv").open() as f:
        catalog = list(csv.DictReader(f))
    for r in catalog:
        r.setdefault("source", previous)
        for key in ("m", "n", "k"):
            r[key] = int(r[key])
        for key in (
            "layer_us",
            "draft_us",
            "ideal_pct",
            "fused_pct",
            "relative_l2",
            "us_to_85_ideal",
            "us_to_85_fused",
            "change_from_draft_pct",
        ):
            r[key] = float(r[key])
    index = {(r["flydsl"], r["m"], r["n"], r["k"]): r for r in catalog}
    assert len(index) == len(catalog) == 798
    for p in pairs:
        if p["path"] == "model" and p["m"] in TOKENS:
            key = (p["flydsl"], p["m"], p["n"], p["k"])
            r = index[key]
            if "gpu" in r:
                r["gpu"] = "both"
            r.update(
                layer_us=p["after_us"],
                ideal_pct=p["after_ideal_pct"],
                fused_pct=p["after_fused_pct"],
                us_to_85_ideal=p["us_to_85_ideal"],
                us_to_85_fused=p["us_to_85_fused"],
                relative_l2=p["relative_l2"],
                source=name,
                change_from_draft_pct=100 * (p["after_us"] / r["draft_us"] - 1),
            )
    assert {k for k, r in index.items() if r["source"] == name} == {
        (v, *key) for v in VERSIONS for key in changed
    }
    write_csv(name, "-catalog", catalog)
    budgets(catalog, devices, name)
    summary(catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    parser.add_argument("--backend", type=Path)
    parser.add_argument(
        "--band",
        action="store_true",
        help="verify the subsequent 64-row sweep and refresh its catalog",
    )
    args = parser.parse_args()
    name = "band" if args.band else "panel"
    if bool(args.data) != bool(args.backend):
        parser.error("provide both --backend and --data")
    runs = (
        {v: collect(folder, args.backend) for v, folder in zip(VERSIONS, args.data)}
        if args.data
        else archive(name)
    )
    devices = archive("initial")["devices"]
    prev = archive("panel" if args.band else "pipeline")
    pairs = []
    for v in VERSIONS:
        for key, rows in sorted(validate(runs[v], prev[v], band=args.band).items()):
            pairs.append(combine(v, key, rows, devices))
        for path in ("model", "boundary", "control"):
            values = [
                1 + r["paired_change_pct"] / 100
                for r in pairs
                if r["flydsl"] == v and r["path"] == path
            ]
            print(
                v,
                path,
                sum(x < 1 for x in values),
                len(values),
                f"{geometric_mean(values) - 1:+.2%}",
            )
    if args.data:
        (HERE / f"gfx1201-vllm-{name}.json.gz").write_bytes(
            gzip.compress(json.dumps(runs, separators=(",", ":")).encode(), mtime=0)
        )
    write_csv(name, "", pairs)
    if args.band:
        refresh_catalog(
            pairs, devices, name=name, previous="pipeline", changed={(64, 14336, 5120)}
        )


if __name__ == "__main__":
    main()
