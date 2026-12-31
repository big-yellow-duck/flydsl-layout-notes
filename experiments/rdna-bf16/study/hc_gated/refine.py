"""Time close finalists on both activation pitches, with held-out dot variants."""

import argparse, json
from pathlib import Path
from .review import rank, parse, shortlist, save, packed


def prepare(inputs, clean, dot, keep=5):
    picks = rank(inputs)
    assert picks.keys() == clean.keys()
    for k, v in picks.items():
        assert {packed(z) for score, z in v} == {packed(z) for z in clean[k]}, k
    plan = shortlist(picks, keep)
    for k, options in dot.items():
        assert k in plan
        unique = {packed(v): v for v in plan[k] + options}
        plan[k] = list(unique.values())
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--clean", type=Path, required=True)
    p.add_argument("--dot", type=Path, required=True)
    p.add_argument("--screen", nargs="+", type=Path, required=True)
    a = p.parse_args()
    plan = prepare(
        a.screen, json.loads(a.clean.read_bytes()), json.loads(a.dot.read_bytes())
    )
    save(a.out, plan)
    print(len(plan), sum(map(len, plan.values())))
