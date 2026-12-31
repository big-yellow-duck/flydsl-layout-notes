"""Derive paired grids from shared candidates and measured gfx1151 dot layouts."""

from pathlib import Path
import json, sys
from collections import Counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from lab1100.pair_plan import dump, make_plan, PAIRS
from lab1100.rdna_linear.paired import prepare

RUNS = ROOT / "runs"


def add_measured(jobs, family):
    for filename in ["stripe", "p0", "p0large", "pipe", "panels", "fixed", "packs"]:
        path = RUNS / (filename + ".jsonl")
        if not path.is_file():
            continue
        for row in map(json.loads, path.read_text().splitlines()):
            if row["id"] not in (24, 109, 119, 110, 117):
                continue
            m = row["m"]
            best = [
                v["spec"]
                for v in sorted(row["results"], key=lambda s: s.get("us", 1e9))
                if isinstance(v["spec"], dict)
            ][:10]
            for n, aux in PAIRS[family]:
                key = f"gfx1151/{m}/{n}/{aux}/2048/2112/2112"
                if key not in jobs:
                    continue
                for cfg in best:
                    cfg = cfg.copy()
                    kind = cfg["kernel"]
                    if kind == "packed" and cfg["waves"] in [2, 4, 8] and cfg["fold"]:
                        # Dynamic and fixed-K packed wave dot with folded LDS reduction.
                        cfg = {
                            "kernel": "stripe",
                            "hot": 0,
                            "hot_cache": 0,
                            "store_cache": 0,
                            "parallel": 0,
                            **{
                                k: cfg[k]
                                for k in ("waves", "chains", "cols", "rotate", "cache")
                            },
                        }
                    elif kind in ("pipeline", "fixed", "panel"):
                        if cfg.get("store_cache", 3) != 3:
                            continue
                        cfg["kernel"] = "pipeline"
                        for k in ("specialize", "group_n", "store_cache"):
                            cfg.pop(k, None)
                    elif kind not in (
                        "stripe",
                        "mixed",
                        "wmma_schedule",
                        "prefetch",
                        "stream",
                    ):
                        continue
                    for order in (0, 1, 2):
                        jobs[key].append({"order": order, "config": cfg})


def build(family="gdn"):
    prefix = "dual" if family == "gdn" else "qsa"
    jobs = make_plan("gfx1151", 2112, family=family)
    add_measured(jobs, family)
    skip = Counter()
    for key, values in jobs.items():
        shape = tuple(map(int, key.split("/")[1:]))
        unique = {}
        for val in values:
            try:
                plan = prepare(shape, val)
            except (ValueError, TypeError, KeyError) as e:
                skip[str(e)] += 1
                continue
            unique[plan] = val
        assert unique, key
        jobs[key] = list(unique.values())
    print("filtered", skip.most_common(5))
    print("total", sum(len(v) for v in jobs.values()))
    dump(RUNS / (prefix + "_search.json"), jobs)
    sample = {}
    for i, m in enumerate((1, 4, 64, 512)):
        n, a = list(PAIRS[family])[i % 2]
        key = f"gfx1151/{m}/{n}/{a}/2048/2112/2112"
        sample[key] = jobs[key][:: max(1, len(jobs[key]) // 6)]
    dump(RUNS / (prefix + "_test.json"), sample)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "gdn")
