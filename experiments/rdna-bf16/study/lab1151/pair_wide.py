"""Challenge dual-output tiles after lifting the auxiliary width constraint."""

import argparse, json, sys
from pathlib import Path
from itertools import product

LAB = Path(__file__).resolve().parent
RUNS = LAB / "runs"
sys.path.insert(0, str(LAB.parent))

from lab1100.pair_plan import matrix, dump, freeze, packed


def load(name):
    return json.loads((RUNS / (name + ".json")).read_bytes())


def wide_tiles(m, aux):
    for bm, bn in product((16, 32, 64, 128), (64, 128)):
        if bm > 2 * m or (bm < min(64, m // 2) and bn == 64):
            continue
        if bn <= aux and aux != 640 or (aux == 640 and bn != 128):
            continue
        for wm, wn in ((1, 2), (1, 4), (2, 2), (2, 4), (4, 2), (4, 4)):
            if bm % (16 * wm) or bn % (16 * wn):
                continue
            if (bm // wm) * (bn // wn) > 4096 or (bm // wm) < 16 or (bn // wn) < 16:
                continue
            if bm // wm == 16 and bn // wn == 16:
                continue
            for bk in (32, 64, 128):
                if (
                    (bm + bn) * bk > 32768
                    or (bm % (256 * wm * wn // bk))
                    or (bn % (256 * wm * wn // bk))
                ):
                    continue
                yield (bm, bn, bk, wm, wn)


def generate(base):
    from lab1100.rdna_linear.paired import prepare

    jobs = {}
    smoke = {}
    plans = load(base + "_search")
    prior = load("qgraphs")
    for key, entries in plans.items():
        shape = tuple(map(int, key.split("/")[1:]))
        m, n, aux, k, p, _ = shape
        if m < 16:
            continue
        near = set(prepare(shape, entry) for entry in entries)
        fresh = {}

        def append(s, orders=(0, 1)):
            for order in orders:
                v = {"order": order, "config": s}
                try:
                    plan = prepare(shape, v)
                except (TypeError, ValueError, KeyError):
                    continue
                if plan in near:
                    continue
                fresh[plan] = v

        for spec in prior.get(f"gfx1151/{m}/{n}/{k}/{p}", []):
            s = spec.copy()
            if s["kernel"] in ("panel", "fixed"):
                if s.get("store_cache", 3) != 3:
                    continue
                s["kernel"] = "pipeline"
                for field in ("store_cache", "group_n", "specialize"):
                    s.pop(field, None)
            append(s, (0, 1, 2) if base == "dual" else (0, 1))
        for tile in wide_tiles(m, aux):
            bm, bn, bk, wm, wn = tile
            # Two issue sequences and read-through/cache-bypass variants.
            append(matrix(tile, order=0))
            append(matrix(tile, order=1), (0, 1, 2) if base == "dual" else (0, 1))
            if bm <= 64:
                append(matrix(tile, direct=1, rot=1), (1,))
                append(matrix(tile, order=1, direct=1, rot=3, right=6), (0,))
            if bm >= 64:
                append(matrix(tile, order=1, right=0), (1,))
                append(matrix(tile, order=5, right=3), (0,))
                if (bm + bn) * bk <= 16384:
                    append(matrix(tile, order=1, stages=2))
            if bm >= 128 and (wm, wn) == (2, 2) and bk == 32:
                append(matrix(tile, order=1, right=6, left=3))
        assert fresh, key
        jobs[key] = list(fresh.values())
        if m in (16, 128, 512):
            step = max(1, len(fresh) // 8)
            smoke[key] = jobs[key][::step]
    print("candidates", sum(map(len, jobs.values())))
    dump(RUNS / (base + "_wide_plan.json"), jobs)
    dump(RUNS / (base + "_wide_pilot.json"), smoke)


def compare(base):
    candidates = freeze([RUNS / (base + "_wide.jsonl")], keep=4)
    assert candidates.keys() == load(base + "_wide_plan").keys()
    prior = freeze([RUNS / (base + "_rerun.jsonl")], keep=2)
    for key, vs in candidates.items():
        vs.extend(prior[key])
        assert len(set(map(packed, vs))) == len(vs)
    dump(RUNS / (base + "_playoff.json"), candidates)


def merge(base):
    stage = freeze([RUNS / (base + "_playoff.jsonl")])
    assert stage.keys() == load(base + "_playoff").keys()
    original = freeze([RUNS / (base + "_rerun.jsonl")])
    assert original.keys() == load(base + "_search").keys()
    dump(RUNS / (base + "_initial.json"), original)
    print("changed", sum(original[k] != v for k, v in stage.items()))
    original.update(stage)
    dump(RUNS / (base + "_final.json"), original)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["generate", "compare", "merge"])
    p.add_argument("base", choices=["dual", "qsa"])
    args = p.parse_args()
    globals()[args.mode](args.base)
