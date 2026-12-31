"""Freeze the paired WMMA schedules before either independent holdout run."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parents[1] / "runs/dec31/native4"


def load(path):
    return json.loads(path.read_bytes())


def save(path, content):
    text = json.dumps(content, sort_keys=True, indent=2) + "\n"
    if path.exists():
        assert path.read_text() == text, path
    else:
        with path.open("x") as f:
            f.write(text)


def read(path, plan):
    seen = {k: [] for k in plan}
    rows = {}
    common = set()
    for line in path.read_text().splitlines():
        r = json.loads(line)
        k = r["key"]
        assert r["clock"] == "hip_event_per_replay" and not r["hold"]
        assert len(seen[k]) == r["offset"] and r["changes"][:2] == [[0, 0, 0]] * 2
        assert r["rank"] == (r["tp"] - 1 if r["reverse"] else 0)
        assert (r["m"], r["tp"]) == tuple(map(int, k.split("/")))
        assert len(r["orders"]) == r["rounds"] >= 6
        assert all(
            sorted(order) == list(range(len(r["specs"]) + 3)) for order in r["orders"]
        )
        common.add(
            (
                r["seed"],
                r["source"],
                r["control_sha"],
                r["activation"],
                r["layers"],
                r["reverse"],
                r["weights"],
                r["input_sha"] is not None,
            )
        )
        for j, s in enumerate(r["specs"]):
            i = r["offset"] + j
            seen[k].append(s)
            exact = not any(r["changes"][3 + j]) and r["errors"][3 + j] == 0
            ratios = []
            for times in r["times"].values():
                med = list(map(median, times))
                assert len(med) == 3 + len(r["specs"])
                ratios.append(med[3 + j] / min(med[:3]))
            rows[k, i] = (exact, ratios)
    assert seen == plan and len(common) == 1
    return rows, common.pop()


def ranking(plan, paths):
    passes = [read(p, plan) for p in paths]
    assert len({x[1][0] for x in passes}) == len(paths)
    assert all(x[1][1:3] == passes[0][1][1:3] for x in passes)
    assert {x[1][3] for x in passes} == {"compiled", "hip"}
    assert {x[1][5] for x in passes} == {True, False}
    out = {}
    for key, specs in plan.items():
        ranked = []
        for j, spec in enumerate(specs):
            outcomes = [trial[key, j] for trial, _ in passes]
            if not all(ok for ok, _ in outcomes):
                continue
            ratios = [v for _, values in outcomes for v in values]
            ranked.append(((mean(ratios) + max(ratios)) * 0.5, max(ratios), j, spec))
        out[key] = sorted(ranked)
        print(
            key,
            "exact",
            len(ranked),
            "/",
            len(specs),
            "best minimum savings",
            round((1 - out[key][0][1]) * 100, 1) if ranked else "none",
        )
    return out


def nominate(base):
    plan = load(base / "screen.json")
    ranked = ranking(plan, [base / f"search{i}.jsonl" for i in range(2)])
    combined = {}
    for key, scores in ranked.items():
        m, tp = map(int, key.split("/"))
        assert scores
        choices = []
        for stage, other in (("up", "down"), ("down", "up")):
            top = [s[stage] for _, _, _, s in scores if s[other] == plan[key][0][other]]
            assert top
            choices.append(top[:3])
        joint = [{"up": a, "down": b} for a, b in product(*choices)]
        for target in (6, 7, 8) if m == 8 else (m,):
            combined[f"{target}/{tp}"] = joint
    assert set(combined) == {f"{m}/{t}" for m in (6, 7, 8, 16) for t in (1, 2)}
    return combined


def freeze(base):
    plan = load(base / "joint.json")
    ranked = ranking(plan, [base / f"joint{i}.jsonl" for i in range(4)])
    return {
        key: [scores[0][3]]
        for key, scores in ranked.items()
        if scores and scores[0][1] < 1
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["nominate", "freeze"])
    p.add_argument("--base", type=Path, default=BASE)
    a = p.parse_args()
    if a.action == "nominate":
        path = a.base / "joint_raw.json"
        out = nominate(a.base)
    else:
        path = a.base / "hold.json"
        out = freeze(a.base)
    assert out
    save(path, out)
    print(
        path.name,
        len(out),
        sum(map(len, out.values())),
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    main()
