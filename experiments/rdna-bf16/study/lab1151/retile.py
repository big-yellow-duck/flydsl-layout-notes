"""Compile selected Inkling head variants before any APU timing."""

import csv, json, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def recipes(m, k):
    # Keep one M tile for displaced weights at small M. Split across
    # several groups for wide matrices when A or C can be reused.
    if m <= 32:
        tiles = [
            (32, 32, 1, 2),
            (32, 32, 2, 2),
            (32, 64, 1, 2),
            (32, 64, 2, 2),
            (32, 64, 2, 4),
            (32, 128, 2, 4),
            (32, 128, 1, 4),
            (32, 96, 2, 3),
            (32, 48, 1, 3),
        ]
    elif m <= 64:
        tiles = [
            (64, 32, 2, 2),
            (64, 64, 2, 2),
            (64, 64, 4, 2),
            (64, 64, 2, 4),
            (64, 96, 2, 3),
            (64, 128, 2, 4),
            (64, 128, 4, 2),
            (64, 128, 4, 4),
        ]
    else:
        tiles = [
            (64, 128, 2, 4),
            (128, 64, 4, 2),
            (128, 64, 2, 2),
            (128, 128, 2, 4),
            (128, 128, 4, 2),
            (128, 128, 4, 4),
            (128, 96, 4, 3),
            (128, 128, 2, 2),
        ]
    for bm, bn, wm, wn in tiles:
        for bk in (64, 128, 256):
            for direct, st, order, rot, ca, cc in [
                (0, 1, 0, 1, 6, 3),
                (0, 1, 1, 1, 6, 3),
                (0, 1, 0, 0, 6, 0),
                (0, 2, 1, 0, 6, 3),
                (0, 2, 0, 1, 6, 3),
                (0, 2, 1, 1, 6, 6),
                (1, 1, 1, 1, 6, 3),
                (1, 1, 0, 1, 6, 3),
                (1, 1, 4, 1, 6, 3),
                (1, 1, 0, 3, 6, 0),
                (1, 2, 0, 1, 6, 3),
                (1, 1, 1, 0, 6, 6),
                (0, 1, 3, 1, 6, 3),
                (0, 1, 1, 3, 3, 0),
                (0, 1, 1, 1, 1, 3),
                (0, 2, 2, 0, 0, 3),
                (0, 2, 1, 1, 0, 3),
                (0, 2, 1, 0, 0, 6),
            ]:
                threads = 32 * wm * wn
                nr = threads // (bk // 8)
                if k % (st * bk) or not nr or threads % (bk // 8) or bm % nr or bn % nr:
                    continue
                if ((bm + bn) * bk * st if not direct else (bn * bk * st + 8)) > 32768:
                    continue
                if m >= 256 and ca == 6 and direct == 1:
                    continue
                if m <= 64 and ca == 0:
                    continue
                if m >= 128 and bk == 256 and min(bm, bn) >= 128:
                    continue
                yield dict(
                    kernel="capped_wmma",
                    group_tile_m=bm,
                    group_tile_n=bn,
                    stage_k=bk,
                    waves_m=wm,
                    waves_n=wn,
                    pad=-1,
                    schedule=order,
                    direct=direct,
                    rotate=rot,
                    group_m=4 if m <= 256 else 2,
                    stages=st,
                    right_cache_modifier=ca,
                    store_cache=cc,
                )


def packed(spec):
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def create():
    plan = {}
    for k in [2304, 4608]:
        for m in [32, 64, 128, 256, 512]:
            n = 100512
            plan[f"gfx1151/{m}/{n}/{k}/{k}"] = list(recipes(m, k))
    print(len(plan), sum(map(len, plan.values())))
    (RUNS / "head_raw.json").write_text(packed(plan))


def prune():
    groups = defaultdict(list)
    with (RUNS / "isa_heads.csv").open() as f:
        for r in csv.DictReader(f):
            groups[r["key"], r["spec"]].append(r)
    plan = {}
    for key, rows in json.loads((RUNS / "head_raw.json").read_text()).items():
        m = int(key.split("/")[1])
        seen = set()
        buckets = defaultdict(list)
        for spec in rows:
            blocks = groups[key, packed(spec)]
            assert len(blocks) == 1
            b = blocks[0]
            if any(
                int(b[f])
                for f in (
                    "private_segment_fixed_size",
                    "scratch",
                    "sgpr_spill_count",
                    "vgpr_spill_count",
                )
            ):
                continue
            if b["digest"] in seen:
                continue
            seen.add(b["digest"])
            # Retain multiple schedules for every A/B geometry and memory path.
            key0 = tuple(
                spec[f]
                for f in (
                    "group_tile_m",
                    "group_tile_n",
                    "waves_m",
                    "waves_n",
                    "direct",
                    "stage_k",
                )
            )
            cost = (int(b["instructions"]) / int(b["wmma"]), int(b["vgpr_count"]))
            buckets[key0].append((cost, spec))
        keep = []
        for group in buckets.values():
            group.sort(key=lambda e: e[0])
            keep.extend(v[1] for v in group[: 3 if m <= 128 else 2])
            for _, v in group[2:]:
                if v["rotate"] and not any(
                    z["rotate"] and z["stage_k"] == v["stage_k"] for z in keep
                ):
                    keep.append(v)
        plan[key] = keep
        print(key, len(rows), len(seen), len(keep))
    (RUNS / "head_short.json").write_text(packed(plan))


if __name__ == "__main__":
    prune() if "--prune" in sys.argv else create()
