"""Test the eager head counts left between graph buckets on the 8060S.

A continuous batch may lose any subset of its requests before the next
generation step. Graph replay can pad that step while LogitsProcessor still
receives the exact number of selected positions. Never round its selector key.
"""

from collections import defaultdict
from itertools import product
import argparse
import json
from plans import runs, rows, dump
from addons import prune
from prepare import shapes

IDS = (4, 5, 12, 13)
BASE = set(range(1, 9)) | {16, 32, 64}
EXTRA = {9, 15, 17, 24, 31, 33, 40}
ANCHORS = {
    4: (10, 13, 16, 20, 28, 36, 48, 60),
    5: (12, 15, 22, 30, 42, 56),
    12: (10, 13, 16, 20, 28, 36, 48, 60),
    13: (12, 15, 22, 30, 42, 56),
}
TAGS = (
    "p0",
    "p0large",
    "heads",
    "head_band",
    "pipe",
    "addons",
    "transfer",
    "special",
    "oblong",
    "stripe",
    "capture_extra",
)
TILED = {"stream", "fixed", "prefetch", "pipeline", "panel", "stage_a", "wmma_schedule"}
DOT = {"packed", "stripe", "row_dot"}


def key(sid, m, pad):
    n, k = (int(shapes[sid][i]) for i in ("n", "k"))
    return f"gfx1151/{m}/{n}/{k}/{k + pad}"


def targets():
    for sid, pad in product(IDS, (0, 64)):
        fixed = BASE | (EXTRA if sid in (4, 5) else set())
        for m in sorted(set(range(9, 64)) - fixed):
            yield key(sid, m, pad), sid, m, pad


def options(tags):
    choices = defaultdict(list)
    for r in rows(tags):
        if r["id"] not in IDS or not 9 <= r["m"] <= 64:
            continue
        controls = {v["group"]: v["us"] for v in r["results"] if v["spec"] == "vllm"}
        group = (r["id"], r["stride"] - r["k"])
        for trial in r["results"]:
            config = trial["spec"]
            if not isinstance(config, dict) or config["kernel"] not in TILED | DOT:
                continue
            assert trial["rel_l2"] < 0.003
            q = trial["us"] / controls[trial["group"]]
            choices[group].append((q, r["m"], config))
    return choices


def top(entries, m, count):
    picked = []
    ranks = []
    for q, other, v in entries:
        k = v["kernel"]
        if k in DOT and m > 16:
            continue
        if other <= 16 and m > 16 and v.get("group_tile_m", v.get("tile_m", 0)) < m:
            continue
        # Favor schedules tested at the same tile count. The exact M will
        # still receive independent evicted and hot measurements.
        tile = v.get("group_tile_m", v.get("tile_m", max(m, other)))
        jump = abs((m - 1) // tile - (other - 1) // tile)
        ranks.append((q + abs(m - other) * 0.002 + jump * 0.08, v))
    for _, v in sorted(ranks, key=lambda p: p[0]):
        if v not in picked:
            picked.append(v)
            if len(picked) == count:
                break
    assert picked
    return picked


def dots(k):
    for w in (2, 4, 5, 8, 10):
        if k % (w * 256):
            continue
        if w in (2, 4, 8):
            for j, chains, fold in ((1, 1, 0), (1, 2, 0), (1, 1, 1), (2, 1, 0)):
                yield dict(
                    kernel="packed",
                    fixed_k=1,
                    cols=j,
                    waves=w,
                    cache=6,
                    chains=chains,
                    fold=fold,
                )
            for j, h in ((1, 0), (1, 1), (2, 0)):
                yield dict(kernel="stripe", waves=w, cols=j, hot=h, cache=6, parallel=1)
        for j, mode in ((1, 0), (1, 1), (2, 2)):
            yield dict(
                kernel="row_dot",
                waves=w,
                cols=j,
                lanes=32,
                unroll=1,
                cache=6,
                reduction=mode,
            )


def anchor():
    old = options(TAGS)
    plan = {}
    for sid, pad in product(IDS, (0, 64)):
        k = int(shapes[sid]["k"])
        for m in ANCHORS[sid]:
            items = top(old[sid, pad], m, 8 if m > 16 else 4)
            if m <= 16:
                items.extend(dots(k))
            plan[key(sid, m, pad)] = list(
                {json.dumps(v, sort_keys=True): v for v in items}.values()
            )
    dump("width_anchor_raw", plan)


def exact():
    sampled = options(["width_anchor"])
    plan = {}
    for k, sid, m, pad in targets():
        plan[k] = top(sampled[sid, pad], m, 3)
    assert len(plan) == 396
    dump("width_exact_raw", plan)


def graph_plan():
    """Fill every missing M in 1..64 without retuning a covered graph size."""
    initial = json.loads((runs / "hwx.json").read_bytes())
    assert initial.keys() == {k for k, *_ in targets()}
    extra = json.loads((runs / "hvx.json").read_bytes())
    assert initial.keys().isdisjoint(extra)
    other = set()
    for tag in ("gvx", "gwide"):
        other.update(json.loads((runs / (tag + ".json")).read_bytes()))
    plan = {
        name: [spec] for name, spec in (initial | extra).items() if name not in other
    }
    all_keys = {
        key(sid, m, pad) for sid, pad in product(IDS, (0, 64)) for m in range(1, 65)
    }
    base = {k for k in all_keys if int(k.split("/")[1]) in BASE}
    assert not (plan.keys() & base)
    assert plan.keys() == all_keys - base - other
    return plan


def finish():
    plan = {}
    expected = {k for k, *_ in targets()}
    for r in rows(["width_exact"]):
        k = r["route"]
        assert k in expected and k not in plan
        values = r["results"]
        control = {v["group"]: v["us"] for v in values if v["spec"] == "vllm"}
        winner = min(
            (v for v in values if isinstance(v["spec"], dict)),
            key=lambda v: v["us"] / control[v["group"]],
        )
        assert winner["rel_l2"] < 0.003
        plan[k] = winner["spec"]
    assert plan.keys() == expected
    dump("hwx", plan)
    dump(
        "width_manifest",
        {"groups": [dict(mode="eager", plan="hwx", runs=["hwx_a", "hwx_b"])]},
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument(
        "action", choices=("anchor", "exact", "finish", "anchor_prune", "exact_prune")
    )
    task = a.parse_args().action
    if task.endswith("_prune"):
        tag = "width_" + task[:-6]
        prune(tag)
        raw, grid = [
            json.loads((runs / f"{tag}_{s}.json").read_bytes()) for s in ("raw", "grid")
        ]
        assert raw.keys() == grid.keys(), raw.keys() - grid.keys()
    else:
        globals()[task]()
