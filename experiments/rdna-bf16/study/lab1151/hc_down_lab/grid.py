"""Collect shape-155 controls for real-activation comparisons on gfx1151."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent / "runs"
SMALL = (1, 3, 4, 5)
PREFILL = (512, 1024)
TAGS = (
    "addons",
    "transfer",
    "packs",
    "stripe",
    "fixed",
    "p0",
    "p0large",
    "spread",
    "oblong",
    "cross",
    "hc_tiles",
    "hc_long",
    "oblong_pilot",
    "decode_pilot",
)


def route(m):
    return f"gfx1151/{m}/272/8192/8256"


def read(tag):
    return json.loads((ROOT / (tag + ".json")).read_bytes())


def save(tag, plan):
    if (ROOT / (tag + ".json")).exists():
        if read(tag) != plan:
            raise FileExistsError(f"{tag} differs from the existing plan")
        return
    with (ROOT / (tag + ".json")).open("x") as f:
        print(json.dumps(plan, indent=1, sort_keys=True), file=f)


def records(tag, rows):
    with (ROOT / (tag + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def asym_controls():
    """Keep the M partition, scheduling and block size fixed on each side."""
    table = read("asym_grid")
    plans = {}
    for m in PREFILL:
        controls = {}
        for role, bn, t in (
            ("current", 64, 80 if m == 512 else 16),
            ("candidate", 96 if m == 512 else 64, 80),
        ):
            (controls[role],) = [
                spec
                for spec in table[route(m)]
                if spec["kernel"] == "asym_down"
                and tuple(
                    spec[k]
                    for k in (
                        "group_tile_m",
                        "group_tile_n",
                        "waves_m",
                        "waves_n",
                        "stage_k",
                        "stages",
                        "schedule",
                        "order",
                        "rotate",
                        "remainder",
                    )
                )
                == (
                    64,
                    bn,
                    2,
                    2,
                    64,
                    2 if m == 512 else 1,
                    5 if m == 512 else 1,
                    1,
                    0,
                    t,
                )
            ]
        plans[route(m)] = controls
    save("asym_traffic", plans)
    return plans


def outcomes(ms=SMALL + PREFILL):
    chosen = defaultdict(list)
    for tag in TAGS:
        for l in (RUNS / (tag + ".jsonl")).open():
            if "/272/8192/8256" not in l:
                continue
            r = json.loads(l)
            m = r["m"]
            if m not in ms:
                continue
            assert r["id"] == 155 and r["route"] == route(m)
            controls = {t["group"]: t for t in r["results"] if t["spec"] == "vllm"}
            for t in r["results"]:
                s = t["spec"]
                if not isinstance(s, dict) or t["rel_l2"] >= 0.003:
                    continue
                ctl = controls[t["group"]]
                score = 100 * min(
                    1 - t["us"] / ctl["us"],
                    median(
                        1 - a / b
                        for a, b in zip(t["samples"], ctl["samples"], strict=True)
                    ),
                )
                chosen[m].append((score, tag, ctl["us"], t["us"], s))
    return chosen


def main():
    trials = outcomes()
    controls = {}
    for line in (RUNS / "qg_a.jsonl").open():
        r = json.loads(line)
        if r.get("id") == 155 and r["m"] in SMALL:
            controls[r["m"]] = r["specs"][1]
    trace = []
    for name, ms, budgets in (
        (
            "low",
            SMALL,
            {"row_dot": 5, "packed": 4, "stripe": 5, "dot": 3, "split_dot": 3},
        ),
        (
            "high",
            PREFILL,
            {
                "fixed": 2,
                "pipeline": 4,
                "prefetch": 3,
                "spread": 2,
                "split_k": 2,
                "panel": 2,
                "wmma_schedule": 2,
            },
        ),
    ):
        grid = {}
        for m in ms:
            pool = []
            if m in controls:
                pool.append(controls[m])
            counts = defaultdict(int)
            for score, tag, a, b, s in sorted(trials[m], key=lambda v: -v[0]):
                k = s["kernel"]
                if s in pool or counts[k] >= budgets.get(k, 0):
                    continue
                counts[k] += 1
                pool.append(s)
                trace.append(
                    {
                        "m": m,
                        "source": tag,
                        "stock_us": a,
                        "candidate_us": b,
                        "discovery_pct": score,
                        "spec": json.dumps(s, sort_keys=True),
                    }
                )
            assert pool
            grid[route(m)] = pool
            print(m, len(pool), dict(counts))
        save(name + "_grid", grid)
    records("discovery", trace)


if __name__ == "__main__":
    main()
