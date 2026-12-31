"""Event-screen nominees for evicted HC accesses on the local APU.

Use only the already packaged split and WMMA paths. The large tiles include
M traversal groups that reuse B before the next column tile. Screen winners
must still pass an independent confirmation and the full layer rotation.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path
from statistics import median

from hc_gated.plans import parse, route_key
from hc_gated.review import comparison, packed, samples, save

BASE = Path(__file__).resolve().parent / "runs/dec31_hc"
SCREEN = BASE / "screen"


def split(tile, unroll, *, waves=2, row=False, early=False, act=False, cache=0):
    return {
        "kernel": "split",
        "tile_m": tile,
        "waves_k": waves,
        "unroll": unroll,
        "contiguous": True,
        "row_first": row,
        "early_x": early,
        "silu": act,
        "cache": cache,
    }


def wmma(tile, n, stage, wm, wn, group=1, *, early=False, schedule=0, cache=0):
    return {
        "kernel": "wmma",
        "tile_m": tile,
        "channels": n,
        "stage_k": stage,
        "waves_m": wm,
        "waves_n": wn,
        "group_m": group,
        "early_x": early,
        "schedule": schedule,
        "silu": False,
        "cache": cache,
    }


def options(m):
    if m <= 32:
        for n in (1, 2, 4, 8):
            yield split(16, n, act=True)
            yield split(16, n, row=True, act=True)
        for n in (2, 4):
            yield split(16, n, early=True, act=True)
            yield split(16, n)
        yield split(16, 1, waves=8, early=True, act=True)
        if m > 16:
            for n in (2, 4, 8):
                yield split(32, n, act=True)
                yield split(32, n, early=True)
        return
    if m <= 64:
        for n in (1, 2, 4, 8):
            yield split(32, n, row=True)
            yield split(32, n, row=True, act=True)
            yield split(16, n, row=True, act=True)
        for n in (2, 4):
            yield split(32, n, row=True, early=True)
            yield split(32, n, row=True, cache=6)
        if m <= 48:
            yield split(48, 8)
            yield split(48, 4)
            yield wmma(48, 32, 32, 1, 2, early=True, schedule=1)
        yield wmma(64, 32, 32, 4, 2, early=True, schedule=1, cache=1)
        yield wmma(32, 32, 128, 2, 2, 2, schedule=1, cache=3)
        yield wmma(32, 32, 64, 2, 2, 2, early=True)
        yield wmma(32, 32, 64, 1, 2, 2, early=True)
        return
    for tile, n, wm, wn in (
        (128, 32, 4, 2),
        (128, 16, 4, 1),
        (64, 32, 2, 2),
        (64, 32, 4, 2),
        (64, 64, 2, 4),
    ):
        group = m // tile
        for early, stage in itertools.product((False, True), (64, 32)):
            height = 32 * wm * wn // (stage // 8)
            if tile % height or (4 * n) % height:
                continue
            yield wmma(tile, n, stage, wm, wn, group, early=early)
    for tile, wm in ((128, 4), (64, 2)):
        yield wmma(tile, 32, 64, wm, 2, m // tile, early=True, cache=6)


def prepare():
    previous = json.loads((BASE / "initial/graph_plan.json").read_text())
    plan = {}
    for m in (16, 32, 40, 48, 56, 64, 128, 256, 512):
        for pitch in (256,) if m <= 32 else (256, 272) if m <= 64 else (272,):
            key = route_key("gfx1151", m, pitch)
            candidates = {packed(s): s for s in (previous[key], *options(m))}
            plan[key] = list(candidates.values())
            assert len(candidates) <= 24
    path = SCREEN / "grid.json"
    if path.exists():
        assert plan == json.loads(path.read_text())
    else:
        save(path, plan)
    print(len(plan), "keys,", sum(map(len, plan.values())), "probes")


def rank(vector=False):
    location, name = (
        (BASE / "vector", "clean.json") if vector else (SCREEN, "grid.json")
    )
    grid = json.loads((location / name).read_text())
    tested = set()
    result = []
    nominees = {}
    for r in samples([location / "events.jsonl"]):
        key = r["key"]
        assert r["clock"] == "hip_event_per_replay" and r["actual"]
        assert key not in tested and grid[key] == r["specs"]
        assert not r["aa"] and not r["rotate"]
        tested.add(key)
        _, m, pitch = parse(key)
        rows = []
        for j, config in enumerate(r["specs"], 2):
            gains = {
                mode: min(comparison(r, mode, j, ctl)[0] * 100 for ctl in (0, 1))
                for mode in ("read", "warm")
            }
            rows.append(
                {
                    "key": key,
                    "m": m,
                    "pitch": pitch,
                    "kernel": config["kernel"],
                    "read_us": median(r["times"]["read"][j]),
                    "warm_us": median(r["times"]["warm"][j]),
                    "min_read_pct": gains["read"],
                    "min_warm_pct": gains["warm"],
                    "min_saved_pct": min(gains.values()),
                    "config": packed(config),
                }
            )
        rows.sort(key=lambda x: x["min_saved_pct"], reverse=True)
        first = rows[0]
        if first["min_saved_pct"] >= 1.0:
            nominees[key] = json.loads(first["config"])
        print(key, round(first["min_saved_pct"], 1), first["config"])
        result.extend(rows)
    assert tested == grid.keys()
    save(location / "nominees.json", nominees)
    with (location / "events.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=result[0])
        out.writeheader()
        out.writerows(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "rank", "vector"))
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    else:
        rank(action == "vector")
