"""Check the audit trail and compare independent width winners by median latency."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def load(prefix, phase):
    with (ROOT / f"{prefix}_{phase}.csv").open() as src:
        return list(csv.DictReader(src))


def key(row):
    return int(row["bits"]), row["tag"]


def summarize(prefix):
    audit = load(prefix, "isa")
    safe = {
        key(row)
        for row in audit
        if all(
            int(row[col]) == 0
            for col in (
                "sgpr_spill_count",
                "vgpr_spill_count",
                "private_segment_fixed_size",
                "scratch_ops",
            )
        )
    }
    assert all((int(row["b128"]) > 0) == (int(row["bits"]) == 128) for row in audit)
    screen = load(prefix, "screen")
    confirmed = load(prefix, "confirm")
    for m in sorted({int(row["m"]) for row in screen}):
        pool = [row for row in screen if int(row["m"]) == m]
        assert {key(row) for row in pool} == safe
        (baseline,) = [key(row) for row in pool if int(row["baseline"])]
        tags = {baseline[1]}
        for width in (64, 128):
            for field in ("raw", "prepared"):
                ranked = sorted(
                    [r for r in pool if int(r["bits"]) == width],
                    key=lambda r: float(r[field]),
                )
                tags.update(r["tag"] for r in ranked[:2])
        finalist_keys = {k for k in safe if k[1] in tags}
        groups = defaultdict(dict)
        for row in confirmed:
            if int(row["m"]) == m:
                assert row["seed"] not in groups[key(row)]
                groups[key(row)][row["seed"]] = row
        assert set(groups) == finalist_keys
        seeds = set(groups[baseline])
        assert len(seeds) == (5 if prefix.endswith("_256") else 3)
        assert all(set(group) == seeds for group in groups.values())
        for field in ("prepared", "raw"):
            times = {
                k: median(float(row[field]) for row in group.values())
                for k, group in groups.items()
            }
            narrow, wide = [
                min((k for k in groups if k[0] == width), key=times.get)
                for width in (64, 128)
            ]
            wins = sum(
                float(groups[wide][seed][field]) < float(groups[narrow][seed][field])
                for seed in seeds
            )
            yield {
                "sweep": prefix,
                "m": m,
                "metric": field,
                "baseline_us": times[baseline],
                "tag64": narrow[1],
                "us64": times[narrow],
                "tag128": wide[1],
                "us128": times[wide],
                "saving_pct": round(100 * (1 - times[wide] / times[narrow]), 2),
                "wins128": wins,
                "seeds": len(seeds),
                "same_tile_us64": times.get((64, wide[1]), ""),
                "vs_baseline_pct": round(100 * (1 - times[wide] / times[baseline]), 2),
            }


if __name__ == "__main__":
    rows = [
        r
        for prefix in ("down", "gate", "down_256", "gate_256")
        for r in summarize(prefix)
    ]
    with (ROOT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
