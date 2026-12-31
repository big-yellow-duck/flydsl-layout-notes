"""Select exact projected GEMMs for a second pass and freeze before qualification."""

import argparse
import json
import math
from statistics import mean, median

from .grid import ALL, BASE, KEPT, LARGE, key, write


def read(plan, label, *, single, synthetic=False):
    results = {}
    seen = {k: [] for k in plan}
    flags = set()
    with (BASE / f"{label}.jsonl").open() as f:
        for row in map(json.loads, f):
            name = row["key"]
            assert name == key(row["id"], row["m"])
            assert row["offset"] == len(seen[name])
            assert row["clock"] == "hip_event_per_replay" and not row["hold"]
            assert (row["input_sha"] is None) == synthetic
            assert row["weights"] == "checkpoint"
            assert (
                row["layers"] == 1
                if single or row["id"] in (120, 154)
                else row["layers"] > 1
            )
            assert len(row["orders"]) == row["rounds"] >= 6
            count = 3 + len(row["specs"])
            assert len(row["changes"]) == len(row["errors"]) == count and row[
                "changes"
            ][:2] == [0, 0]
            assert all(0 <= e < 0.007 for e in row["errors"])
            assert all(sorted(order) == list(range(count)) for order in row["orders"])
            assert set(row["times"]) == (
                {"read", "warm"} if row["layers"] == 1 else {"rotate"}
            )
            flags.add((row["seed"], row["source"], row["reverse"]))
            for j, spec in enumerate(row["specs"]):
                i = len(seen[name])
                seen[name].append(spec)
                ratio = []
                for ts in row["times"].values():
                    assert len(ts) == count and all(
                        len(t) == row["rounds"]
                        and all(0 < x and math.isfinite(x) for x in t)
                        for t in ts
                    )
                    values = list(map(median, ts))
                    ratio.append(values[j + 3] / min(values[:2]))
                results[name, i] = (row["changes"][j + 3], ratio)
    assert seen == plan and len(flags) == 1
    return results, flags.pop()


def rank(plan, batches):
    assert len({b[1][0] for b in batches}) == len(batches)
    if len(batches) > 1:
        assert {b[1][2] for b in batches} == {False, True}
        assert len({b[1][1] for b in batches}) == 1
    for name, specs in plan.items():
        board = []
        for i, spec in enumerate(specs):
            samples = [data[name, i] for data, _ in batches]
            if any(c for c, _ in samples):
                continue
            ratios = [v for _, rat in samples for v in rat]
            board.append((max(ratios) * 0.6 + mean(ratios) * 0.4, max(ratios), i, spec))
        board.sort()
        print(
            name,
            len(board),
            "of",
            len(specs),
            "exact, min gain",
            round((1 - board[0][1]) * 100, 2) if board else None,
        )
        yield name, board


def nominate():
    plan = json.loads((BASE / "pool.json").read_bytes())
    data = read(plan, "screen", single=True, synthetic=True)
    out = {}
    for name, board in rank(plan, [data]):
        (sid,) = [s for s in ALL if key(s, 8) == name]
        if not board:
            continue
        # Try the strongest schedules and one from each other load path.
        finalists = [e[-1] for e in board[:4]]
        classes = {s["direct"] for s in finalists}
        for score, _, _, s in board[4:]:
            if s["direct"] not in classes and score <= board[0][0] * 1.12:
                finalists.append(s)
                classes.add(s["direct"])
        for m in KEPT:
            if m < 6 and sid not in LARGE:
                continue
            out[key(sid, m)] = finalists
    assert out
    return out


def freeze():
    plan = json.loads((BASE / "short.json").read_bytes())
    passes = [
        read(plan, "checkpoint", single=False),
        read(plan, "weight0", single=True),
    ]
    out = {}
    for name, board in rank(plan, passes):
        if board and board[0][1] < 1:
            out[name] = [board[0][-1]]
    assert out
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["nominate", "freeze"])
    args = p.parse_args()
    plans = nominate() if args.action == "nominate" else freeze()
    f = BASE / ("short.json" if args.action == "nominate" else "hold.json")
    write(f, plans)
    print(f.name, len(plans), "keys", sum(map(len, plans.values())), "schedules")
