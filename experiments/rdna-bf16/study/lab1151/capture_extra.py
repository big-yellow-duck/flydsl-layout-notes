"""Cover the intermediate rows seen by full graphs on the real scheduler trace.

Qwen4 projections see padded graph sizes. Logits can instead see the number of
requested positions after gathering hidden states. Confirm those separately.
"""

import argparse, json
from collections import defaultdict
from random import Random
from plans import rows, runs, root, dump
from prepare import shapes
from specialize import narrow, packed
from transfer import tile_grid, choose
from panels import make
from addons import prune

DENSE = (23, 24, 93, 109, 110, 111, 112, 114, 115, 116, 117, 118, 119, 120, 154, 155)
HEADS = (4, 5)
SIZES = (24, 40)
LOGITS = (9, 15, 17, 24, 31, 33, 40)
TAGS = (
    "p0",
    "p0large",
    "dense",
    "pipe",
    "spread",
    "oblong",
    "fixed",
    "addons",
    "cross",
)
UPPER_JOBS = (("gwide", "graph"), ("ewide", "eager"))
JOBS = (("gvx", "graph"), ("evx", "eager"), ("hvx", "eager"))


def cases(upper=False):
    for sid in DENSE + HEADS:
        n, k = (int(shapes[sid][s]) for s in ("n", "k"))
        for pitch in [k, k + 64] if sid in HEADS else [k + 64 * (k % 1024 == 0)]:
            for m in (48, 56) if upper else (LOGITS if sid in HEADS else SIZES):
                yield f"gfx1151/{m}/{n}/{k}/{pitch}", sid, m, n, k, pitch


def prior_pool():
    options = defaultdict(list)
    for tag in TAGS:
        for r in rows([tag]):
            if r["id"] not in DENSE + HEADS or r["m"] not in (16, 32, 64):
                continue
            ref = {v["group"]: v["us"] for v in r["results"] if v["spec"] == "vllm"}
            configs = [
                v
                for v in r["results"]
                if isinstance(v["spec"], dict)
                and v["spec"]["kernel"]
                in (
                    "stream",
                    "prefetch",
                    "panel",
                    "pipeline",
                    "fixed",
                    "spread",
                    "local_k",
                    "stage_a",
                    "split_k",
                    "wmma_schedule",
                )
            ]
            for v in sorted(configs, key=lambda q: q["us"] / ref[q["group"]])[:3]:
                options[r["id"], r["stride"], r["m"]].append(v["spec"])
    return options


def generate(upper=False):
    options = prior_pool()
    table = {}
    for key, sid, m, n, k, p in cases(upper):
        plan = []
        for q in (16, 32) if m <= 24 else (32, 64):
            plan.extend(options[sid, p, q])
        extra = list(narrow(m, n, k))
        rng = Random(315271 + m + sid)
        if extra:
            plan.extend(rng.sample(extra, min(len(extra), 50)))
        if n >= 64:
            plan.extend(choose(tile_grid(m, n, k), set(), {"stage_a": 6}))
        for bm, bn, bk, wm, wn in [
            (16, 32, 128, 1, 2),
            (16, 64, 128, 1, 4),
            (32, 32, 128, 2, 2),
            (32, 64, 64, 2, 2),
            (32, 128, 64, 2, 2),
            (48, 64, 128, 1, 4),
            (48, 64, 64, 1, 2),
            (64, 64, 64, 2, 2),
            (64, 128, 64, 2, 2),
        ]:
            if bm > max(m * 2, 32) or bn > max(n, 64):
                continue
            for order, bc, gm, st in [(1, 6, -4, 1), (0, 1, 8, 2)]:
                if k % (bk * st) or (bm + bn) * bk * st > 32768:
                    continue
                spec = make(bm, bn, bk, wm, wn, st, gm, 8, order, 0, bc, 3)
                plan.append(dict(spec, specialize=1))
        table[key] = list({packed(c): c for c in plan}.values())
    dump("capture_wide_raw" if upper else "capture_extra_raw", table)


def nominate(upper=False):
    expected = {r[0]: r[1:] for r in cases(upper)}
    graph, eager, head = {}, {}, {}
    for r in rows(["capture_wide" if upper else "capture_extra"]):
        key = r["route"]
        sid, m, *_ = expected.pop(key)
        assert sid == r["id"] and m == r["m"]
        ctrl = {v["group"]: v["us"] for v in r["results"] if v["spec"] == "vllm"}
        options = [v for v in r["results"] if isinstance(v["spec"], dict)]
        best = min(options, key=lambda v: v["us"] / ctrl[v["group"]])
        assert best["rel_l2"] < 0.003
        if upper or m in SIZES:
            graph[key] = [best["spec"]]
        (eager if sid in DENSE else head)[key] = best["spec"]
    assert not expected
    jobs = UPPER_JOBS if upper else JOBS
    blocks = (graph, eager) if upper else (graph, eager, head)
    for (tag, _), plan in zip(jobs, blocks, strict=True):
        dump(tag, plan)


def append():
    base = root / "final.json"
    output = json.loads(base.read_bytes())
    before = {g["plan"] for g in output["groups"]}
    jobs = list(JOBS)
    if (runs / "ewide_b.jsonl").is_file():
        jobs.extend(UPPER_JOBS)
    if (runs / "width_results/results.csv").is_file():
        from decode_widths import targets

        expected = {k for k, *_ in targets()}
        assert expected == json.loads((runs / "hwx.json").read_bytes()).keys()
        assert not expected.intersection(json.loads((runs / "hvx.json").read_bytes()))
        jobs.append(("hwx", "eager"))
    if (runs / "graphs_only").is_file():
        jobs = [item for item in (*JOBS, *UPPER_JOBS) if item[1] == "graph"]
        from decode_widths import graph_plan

        assert json.loads((runs / "gwx.json").read_bytes()) == graph_plan()
        jobs.append(("gwx", "graph"))
    for tag, mode in jobs:
        assert tag not in before
        prefix = tag
        if (runs / "graphs_only").exists() and tag in ("gwide", "gvx"):
            from graph_priority import UPDATES

            prefix = UPDATES[tag][0]
        for part in "ab":
            assert (runs / f"{prefix}_{part}.jsonl").is_file()
        output["groups"].append(
            dict(
                plan=tag, mode=mode, runs=[f"{prefix}_a", f"{prefix}_b"], caller="vllm"
            )
        )
    base.with_name("base_grid.json").write_bytes(base.read_bytes())
    temp = base.with_suffix(".tmp")
    temp.write_text(json.dumps(output, indent=2) + "\n")
    temp.replace(base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("plan", "prune", "nominate", "append"))
    parser.add_argument("--upper", action="store_true")
    args = parser.parse_args()
    step = args.step
    if step == "prune":
        prune("capture_wide" if args.upper else "capture_extra")
    else:
        if step == "append":
            append()
        else:
            {"plan": generate, "nominate": nominate}[step](args.upper)
