"""Test weight streaming and multi-wave grouping at fixed M8 K16 order."""

import argparse
import csv
import json
from itertools import product
from statistics import median
from unittest.mock import patch

from . import search
from .grid import BASE, LARGE, key, write

DEST = BASE / "stream"


def grid():
    DEST.mkdir(exist_ok=True)
    profiles = []
    # K=2048. Each wave owns a 16-column tile and starts at tile 8*col
    # modulo 128 regardless of the number of waves sharing its workgroup.
    for bk, waves, cache, move, order in product(
        (64, 128), (1, 2, 4, 8), (0, 6), range(4), (0, 1)
    ):
        if waves == 1 and cache == 0:
            continue  # covered in pipeline/pool.json
        profiles.append(
            {
                "kernel": "xlane",
                "tile_m": 16,
                "tile_n": 16,
                "stage_k": bk,
                "waves": waves,
                "move": move,
                "pack": 2,
                "cache": cache,
                "rotate": 128 // bk,
                "schedule": order,
                "store_cache": 3,
            }
        )
    write(DEST / "grid.json", {key(s, 8): profiles for s in LARGE})


def prune():
    plan = json.loads((DEST / "grid.json").read_text())
    pool = {name: [] for name in plan}
    seen = set()
    with (DEST / "grid.csv").open() as f:
        for row in csv.DictReader(f):
            name = row["key"]
            spec = json.loads(row["spec"])
            assert spec == plan[name].pop(0) and row["part"] == "0"
            assert int(row["wavefront_size"]) == 32 and int(row["wmma"]) > 0
            if any(
                int(row[k])
                for k in (
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                    "scratch",
                    "private_segment_fixed_size",
                )
            ):
                continue
            tag = name, row["digest"]
            if tag not in seen:
                seen.add(tag)
                pool[name].append(spec)
    assert not any(plan.values()) and all(pool.values())
    write(DEST / "pool.json", pool)
    print(
        "distinct spill-free schedules by shape", {k: len(v) for k, v in pool.items()}
    )


def nominate():
    pool = json.loads((DEST / "pool.json").read_text())
    with patch.object(search, "BASE", DEST):
        search.read(pool, "screen", single=True)
    roof = json.loads((BASE.parents[1] / "dec31_pairs/roofline.json").read_text())
    ranked = {k: [] for k in pool}
    for r in map(json.loads, (DEST / "screen.jsonl").read_text().splitlines()):
        name = r["key"]
        m, n, k, _ = map(int, name.split("/")[1:])
        for i, spec in enumerate(r["specs"], 3):
            if r["changes"][i]:
                continue
            read = median(r["times"]["read"][i])
            ratios = [
                median(t[i]) / min(map(median, t[:3])) for t in r["times"].values()
            ]
            pct = (
                100 * 2 * (m * n + m * k + n * k) / (read * 1000 * roof["read"]["run1"])
            )
            ranked[name].append((max(ratios), read, pct, spec))
    finalists = {}
    for name, rows in ranked.items():
        rows.sort(key=lambda x: x[:2])
        print(
            name,
            len(rows),
            "exact;",
            [(round(t, 2), round(p, 2)) for _, t, p, _ in rows[:3]],
        )
        if rows:
            finalists[name] = [s for _, _, _, s in rows[:3]]
    assert finalists
    write(DEST / "short.json", finalists)


if __name__ == "__main__":
    actions = {f.__name__: f for f in (grid, prune, nominate)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
