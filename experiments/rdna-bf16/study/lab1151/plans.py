"""Produce explicit, replayable candidate sets from measured screening results."""

from pathlib import Path
import json, sys
from collections import defaultdict

root = Path(__file__).resolve().parent
runs = root / "runs"


def rows(tags):
    for tag in tags:
        for line in (runs / (tag + ".jsonl")).read_text().splitlines():
            yield json.loads(line)


def dump(name, data):
    (runs / (name + ".json")).write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(name, len(data), sum(map(len, data.values())))


def rotation():
    data = defaultdict(list)
    for row in rows(["decode_pilot", "resident_pilot"]):
        m = row["m"]
        if row["id"] not in (109, 24, 110, 4, 115, 112, 155, 126, 128) or m > 8:
            continue
        ranked = sorted(
            [c for c in row["results"] if isinstance(c["spec"], dict)],
            key=lambda c: c["us"],
        )
        options = data[row["route"]]
        for family in ["resident", "dot", "prefetch"]:
            group = [c for c in ranked if c["spec"]["kernel"] == family]
            if not group:
                continue
            for choice in group[: (2 if family == "resident" else 1)]:
                if choice["spec"] not in options:
                    options.append(choice["spec"])
            if family == "prefetch":
                c = next(
                    (
                        q["spec"]
                        for q in group
                        if q["spec"]["right_cache_modifier"] == 6
                        and q["spec"]["group_tile_n"] in (32, 64)
                    ),
                    None,
                )
                if c and c not in options:
                    options.append(c)
    for row in rows(["p0"]):
        if row["route"] not in data:
            continue
        ranked = sorted(
            [c for c in row["results"] if isinstance(c["spec"], dict)],
            key=lambda c: c["us"],
        )
        pool = data[row["route"]]
        for spec in [q["spec"] for q in ranked[:2]]:
            if spec not in pool:
                pool.append(spec)
    dump("rotation", data)


if __name__ == "__main__":
    rotation()
