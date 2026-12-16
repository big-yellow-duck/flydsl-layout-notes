"""Rebuild the DeepSeek KV-A comparison and 399-case catalog from paired samples."""

import csv
import gzip
import json
from collections import defaultdict
from statistics import median

from catalog import HERE, TOKENS
from hints import roofs

STEM = "gfx1201-vllm-kv-reads"


def write(suffix, rows):
    with (HERE / f"{STEM}{suffix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


def summarize(records, devices):
    stats = defaultdict(list)
    for r in records:
        assert r["exact"] and r["rotation"] == 58
        prev, after = r["previous"], r["after"]
        assert len(prev) == len(after) == 11
        ideal, fused = roofs(r["m"], r["n"], r["k"], devices[str(r["gpu"])])
        for name, t in [("previous", median(prev)), ("after", median(after))]:
            stats[name + "_us"].append(t)
            stats[name + "_fused_pct"].append(100 * fused / t)
            stats[name + "_ideal_pct"].append(100 * ideal / t)
        stats["paired_change_pct"].append(
            100 * (median(y / x for x, y in zip(prev, after)) - 1)
        )
    return dict(
        trials=len(records),
        faster=sum(v < 0 for v in stats["paired_change_pct"]),
        **{k: median(v) for k, v in stats.items()},
    )


def main():
    def load(name):
        with gzip.open(HERE / name, "rt") as f:
            return json.load(f)

    data = load(f"{STEM}.json.gz")
    devices = load("gfx1201-vllm-initial.json.gz")["devices"]
    with (HERE / "gfx1201-vllm-packed-max-catalog.csv").open() as f:
        catalog = list(csv.DictReader(f))
    results = []
    repeats = []
    for version, run in sorted(data.items()):
        for meta in run["activation"] + [
            v for k, v in run["overlap"].items() if k.endswith("isa")
        ]:
            assert not any(
                meta[key]
                for key in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "private_segment_fixed_size",
                    "scratch_ops",
                )
            )
        assert max(c["relative_l2"] for c in run["overlap"]["checks"]) < 0.005
        retry = defaultdict(list)
        for row in run["confirm"]:
            retry[row["m"]].append(row)
        for m, records in sorted(retry.items()):
            assert len(records) == 8
            repeats.append(dict(flydsl=version, m=m, **summarize(records, devices)))
        grouped = defaultdict(list)
        for row in run["trials"]:
            grouped[row["m"]].append(row)
        for m, rows in sorted(grouped.items()):
            first = rows[0]
            summary = summarize(rows, devices)
            results.append(
                dict(
                    flydsl=version,
                    m=m,
                    previous_rows="+".join(map(str, first["previous_rows"])) or m,
                    rows="+".join(map(str, first["rows"])) or m,
                    previous_width=first["previous_width"],
                    width=first["width"],
                    **summary,
                )
            )
            if m in TOKENS:
                assert {(r["gpu"], r["reverse"]) for r in rows} == {
                    (g, c) for g in (0, 1) for c in (False, True)
                }
                (item,) = [
                    r
                    for r in catalog
                    if r["flydsl"] == version
                    and (int(r["m"]), int(r["n"]), int(r["k"])) == (m, 576, 7168)
                ]
                item.update(
                    layer_us=summary["after_us"],
                    ideal_pct=summary["after_ideal_pct"],
                    fused_pct=summary["after_fused_pct"],
                    source="kv-reads",
                )
    assert len(catalog) == 798
    write("", results)
    write("-confirm", repeats)
    write("-catalog", catalog)


if __name__ == "__main__":
    main()
