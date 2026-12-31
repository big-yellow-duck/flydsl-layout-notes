"""Transfer the eight-way M traversal to other promising long-prefill keys."""

import argparse
import csv
import json
from collections import Counter
from statistics import median

from .grid import LAB, RESULTS, preflight, runs
from .report import read

PLAN = runs / "vector_plus_grid.json"
WINNER = "gfx1151/512/8192/256/256"
CFG = {"kernel": "vector_store", "group_m": 8, "store_cache": 3, "permute_load": False}


def build():
    (winning,) = json.loads((LAB / "warm_passed.json").read_bytes())[WINNER]
    assert winning["width"] == 54 and winning["group_m"] == 8
    grid = {}
    for record in map(json.loads, RESULTS.read_text().splitlines()):
        key = record["route"]
        rows = record["results"]
        assert [d["spec"] for d in rows[:2]] == ["vllm", "torch"]
        m, k = record["m"], record["k"]
        if m % 512:
            continue
        best = min(d["us"] for d in rows[:2])
        specs = []
        if k <= 1024 or record["id"] in (109, 110, 117, 120):
            specs.append(CFG)
        for d in rows[2:]:
            s = d["spec"]
            if not isinstance(s, dict) or s["kernel"] != "vector_store":
                continue
            if m % (8 * s.get("group_tile_m", 64)):
                continue
            if d["us"] > best * (1.04 if k <= 1536 else 1.015):
                continue
            spec = s | {"group_m": 8}
            if spec not in specs:
                specs.append(spec)
        if specs:
            grid[key] = specs
    assert grid[WINNER][0] == CFG
    print(len(grid), "keys,", sum(map(len, grid.values())), "signatures")
    return grid


def verify(grid):
    lookup = {(key, tuple(sorted(s.items()))) for key, ss in grid.items() for s in ss}
    with (LAB / "plus.csv").open() as f:
        rows = list(csv.DictReader(f))
    (trial,) = [r for r in read("warm_choice_isa") if r["idx"] == 0]
    winners = 0
    for r in rows:
        s = json.loads(r["spec"])
        lookup.remove((r["key"], tuple(sorted(s.items()))))
        assert not any(
            int(r[q])
            for q in (
                "scratch",
                "private_segment_fixed_size",
                "vgpr_spill_count",
                "sgpr_spill_count",
            )
        )
        if r["key"] == WINNER and s == CFG:
            assert r["digest"] == trial["stats"]["digest"]
            winners += 1
    assert not lookup and winners == 1
    print(
        "No scratch,",
        len({r["digest"] for r in rows}),
        "binaries. HC M512 matches held ISA",
        trial["stats"]["digest"],
    )


def check_screen(grid):
    count = Counter()
    rows = [
        json.loads(s) for s in (runs / "vector_plus.jsonl").read_text().splitlines()
    ]
    assert len(rows) == len(grid)
    assert set(grid) == {r["route"] for r in rows}
    max_err = 0.0
    for row in rows:
        key = row["route"]
        assert (row["count"], row["rounds"], row["seed"]) == (1, 5, 845981)
        assert tuple(map(int, key.split("/")[1:])) == tuple(
            row[q] for q in ("m", "n", "k", "stride")
        )
        for d in row["results"]:
            assert d["group"] == 0 and len(d["samples"]) == row["rounds"]
            assert min(d["samples"]) > 0 and median(d["samples"]) == d["us"]
        refs = row["results"][:2]
        assert [r["spec"] for r in refs] == ["vllm", "torch"]
        vs = [d for d in row["results"][2:] if d["spec"]["kernel"] == "vector_store"]
        assert [v["spec"] for v in vs] == grid[key]
        best = min(v["us"] for v in vs)
        for ref in refs:
            count[ref["spec"]] += best < ref["us"] * 0.98
        count["both"] += best < min(ref["us"] for ref in refs) * 0.98
        max_err = max(max_err, *(v["rel_l2"] for v in vs))
    assert max_err < 0.003
    print("Discovery gains over 2%", dict(count), "sampled FP32 max rel L2", max_err)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--screen", action="store_true")
    a = p.parse_args()
    gs = build()
    if a.write:
        preflight(gs)
        with PLAN.open("x") as f:
            print(json.dumps(gs, sort_keys=True, separators=(",", ":")), file=f)
    assert json.loads(PLAN.read_bytes()) == gs
    if a.verify:
        verify(gs)
    if a.screen:
        check_screen(gs)
