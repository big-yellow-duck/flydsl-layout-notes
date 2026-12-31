"""Nominate exactly one program per route using discovery data only.

Graph confirmations never re-rank their own candidates. A measured incumbent
is added as a separate control during evaluation. Only the frozen program can
become active when the two independent confirmations agree.
"""

import argparse, json, statistics as stats
from collections import defaultdict
from plans import root, runs, rows, dump
from prepare import shapes, dims, indices
from rank import assess, prior


def rank_trials(tags, caller):
    options = defaultdict(list)
    for tag in tags:
        if not tag:
            continue
        for r in rows([tag]):
            if r["specs"][0] != caller:
                continue
            assert r["duplicate"]
            for i, spec in enumerate(r["specs"]):
                if not isinstance(spec, dict):
                    continue
                a = assess(r, i, caller)
                # Weight the streaming regime higher once the warm constraint is met.
                s = a["stream"]
                w = a["warm"]
                score = 0.8 * s["saved"] + 0.2 * min(0.20, w["saved"])
                conf = min(s["paired"], w["paired"], w["saved"], s["saved"])
                options[r["route"]].append(
                    dict(
                        tag=tag, spec=spec, score=score, confidence=conf, **{"audit": a}
                    )
                )
    return options


def sort_by(trial):
    return (trial["audit"]["passed"], trial["confidence"] >= 0.01, trial["score"])


def freeze(tags, caller, threshold, exclude, heads, dense):
    omit = set()
    for tag in exclude:
        omit.update(json.loads((runs / (tag + ".json")).read_text()))
    pool = rank_trials(tags, caller)
    out = {}
    for key, choices in pool.items():
        if key in omit:
            continue
        m, n, k, s = dims(key)
        sid = indices[n, k]
        is_head = shapes[sid]["kind"] == "head"
        if heads and (not is_head or m > 128):
            continue
        if dense and (is_head or m < 16):
            continue
        top = max(choices, key=sort_by)
        if not top["audit"]["passed"] and top["confidence"] < threshold:
            continue
        out[key] = top["spec"] if (heads or dense) else [top["spec"]]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("tags", nargs="+")
    p.add_argument("--caller", choices=("vllm", "torch", "mm"), default="vllm")
    p.add_argument("--threshold", type=float, default=0.005)
    p.add_argument("--except-plans", nargs="+", default=[])
    p.add_argument("--heads", action="store_true")
    p.add_argument("--dense", action="store_true")
    a = p.parse_args()
    result = freeze(a.tags, a.caller, a.threshold, a.except_plans, a.heads, a.dense)
    dump(a.name, result)
