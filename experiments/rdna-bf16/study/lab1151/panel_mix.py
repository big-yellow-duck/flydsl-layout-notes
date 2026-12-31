"""Compare the strongest prefill schedules outside their original M and K.

Keep control timing local to each bounded graph pool. Only fresh, disjoint
trials in improve.py and broad.py may publish a choice.
"""

import argparse
import csv
import json
from collections import defaultdict
from statistics import median

from panels import make
from plans import dump, rows, runs
from prepare import dims, shapes


# The top schedules from pipe, quad_order and ahead. Exercise different
# cache policies and block traversal for bandwidth-intensive output slabs.
def candidates(m, n, k):
    for bm, bn, bk, wm, wn, stages, sched in (
        (64, 256, 64, 2, 4, 1, 9),
        (128, 128, 32, 2, 2, 1, 5),
        (128, 128, 64, 2, 4, 2, 8),
        (128, 128, 64, 4, 2, 2, 8),
        (128, 128, 64, 4, 2, 2, 12),
        (128, 128, 64, 4, 2, 2, 15),
        (128, 128, 64, 2, 4, 2, 11),
        (128, 96, 32, 2, 2, 2, 15),
        (64, 128, 64, 2, 2, 2, 13),
    ):
        if m % bm or k % (stages * bk):
            continue
        if bn == 96 and n % 96 and n > 50000:
            continue
        for gm, gn, b, c in (
            (-8, 8, 1, 3),
            (8, 8, 0, 3),
            (-4, -8, 0, 0),
            (-4, 32, 3, 3),
            (16, 4, 6, 0),
            (4, 16, 0, 3),
        ):
            yield dict(
                make(bm, bn, bk, wm, wn, stages, gm, gn, sched, 0, b, c),
                kernel="pipeline",
            )
    if m % 128 == 0 and k % 64 == 0:
        for wm, wn in [(2, 4), (4, 2)]:
            for order in (1, 2, 4):
                for gm, bc in ((-4, 3), (8, 1)):
                    yield dict(
                        kernel="quadrant",
                        group_tile_m=128,
                        group_tile_n=128,
                        stage_k=64,
                        waves_m=wm,
                        waves_n=wn,
                        stages=1,
                        group_m=gm,
                        right_cache_modifier=bc,
                        left_cache_modifier=0,
                        store_cache=3,
                        rotate=0,
                        schedule=order,
                        prefetch=0,
                        specialize=0,
                    )


def raw():
    result = {}
    for sid, ms in [
        (109, [256, 512, 1024, 1856, 2048, 4096, 6336, 8192]),
        (110, [512, 1856, 2048, 6336]),
        (119, [512, 2048]),
        (120, [512, 2048]),
        (126, [512, 1856, 2048]),
        (141, [512, 1856, 2048]),
        (4, [256, 512, 1024]),
        (5, [512, 1856]),
        (10, [512]),
        (12, [512]),
        (14, [512]),
        (18, [256]),
        (128, [512]),
        (143, [512]),
    ]:
        n, k = (int(shapes[sid][d]) for d in ("n", "k"))
        for m in ms:
            key = f"gfx1151/{m}/{n}/{k}/{k + 64 if k % 1024 == 0 else k}"
            result[key] = list(candidates(m, n, k))
    return result


def packed(spec):
    return json.dumps(spec, separators=(",", ":"), sort_keys=True)


def prune(name):
    table = json.loads((runs / (name + "_raw.json")).read_bytes())
    sm = defaultdict(list)
    with (runs / ("isa_" + name + ".csv")).open() as source:
        for r in csv.DictReader(source):
            sm[r["key"], r["spec"]].append(r)
    data = defaultdict(list)
    for k, options in table.items():
        seen = set()
        for cfg in options:
            meta = sm.pop((k, packed(cfg)))
            assert meta and all(
                int(r["wmma"]) and r["wavefront_size"] == "32" for r in meta
            )
            if any(
                int(r[flag])
                for r in meta
                for flag in (
                    "scratch",
                    "private_segment_fixed_size",
                    "vgpr_spill_count",
                    "sgpr_spill_count",
                )
            ):
                continue
            digests = tuple(r["digest"] for r in meta)
            if digests not in seen:
                data[k].append(cfg)
                seen.add(digests)
        assert data[k]
    assert not sm
    return data


def rank(row):
    controls = {v["group"]: v["us"] for v in row["results"] if v["spec"] == "vllm"}
    result = {}
    for v in row["results"]:
        if isinstance(v["spec"], dict) and v["spec"]["kernel"] in (
            "pipeline",
            "quadrant",
        ):
            assert v["rel_l2"] < 0.003
            result[packed(v["spec"])] = v["us"] / controls[v["group"]]
    return result


def transfer():
    groups = defaultdict(list)
    covered = set()
    for x in rows(["panel_mix"]):
        covered.add(x["route"])
        groups[x["n"] > 50000].append((x, rank(x)))
    assert covered == set(json.loads((runs / "panel_mix_grid.json").read_bytes()))
    result = {}
    for i in rows(["long", "longhead", "p0large"]):
        key = i["route"]
        m, n, k, _ = dims(key)
        if m < 256 or n < 2048 or k < 2048 or key in covered:
            continue
        if n > 50000 and m > 2048:
            continue
        if n <= 50000 and m > 4096 and n * k > 70_000_000:
            continue
        if i["id"] not in (
            4,
            5,
            10,
            11,
            12,
            13,
            127,
            128,
            142,
            143,
            109,
            110,
            118,
            119,
            120,
            126,
            141,
        ) and m not in (512, 2048):
            continue
        allowed = {packed(c) for c in candidates(m, n, k)}

        def distance(sample, m=m, n=n, k=k):
            v = sample[0]

            def ratio(left, right):
                return max(left / right, right / left) - 1

            return (
                ratio(m, v["m"])
                + ratio(k, v["k"])
                + 0.3 * ratio(n, v["n"])
                + 2 * ((n % 128 == 0) != (v["n"] % 128 == 0))
            )

        nearest = sorted(groups[n > 50000], key=distance)[:4]

        def score(spec, nearest=nearest):
            q = [times[spec] for _, times in nearest if spec in times]
            if len(q) < 2:
                return 10
            return 0.5 * (q[0] + median(q))

        existing = {
            packed(q["spec"]) for q in i["results"] if isinstance(q["spec"], dict)
        }
        picked = []
        for candidate in sorted(allowed - existing, key=lambda s: (score(s), s)):
            if score(candidate) > 1.01:
                break
            c = json.loads(candidate)
            if any(
                (b["kernel"], b["group_tile_m"], b["waves_m"], b["schedule"])
                == (c["kernel"], c["group_tile_m"], c["waves_m"], c["schedule"])
                for b in picked
            ):
                continue
            picked.append(c)
            if len(picked) == (2 if n > 50000 and m >= 1024 else 4):
                break
        if picked:
            result[key] = picked
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("mix", "transfer"))
    p.add_argument("--prune", action="store_true")
    a = p.parse_args()
    name = "panel_" + a.stage
    if a.prune:
        dump(name + "_grid", prune(name))
    else:
        dump(name + "_raw", (raw if a.stage == "mix" else transfer)())
