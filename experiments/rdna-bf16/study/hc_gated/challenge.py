"""Choose a replacement only when a direct race favors it on both boards.

These are nominations. A separate pair of full runs against the updated
independent controls and a distinct layer rotation determine approval.
"""

import argparse
import json
from pathlib import Path
from .review import rank, packed, dual, comparison, save


def choose(paths, plan, base, installed):
    paired = dual(paths)
    ranked = rank(paths)
    assert set(ranked) == set(plan) <= set(base)
    changes = {}
    for key, records in paired.items():
        prior = base[key]
        assert records[0]["specs"] == plan[key] and prior in plan[key]
        previous = 2 + plan[key].index(prior)
        trial = prior
        for score, spec in ranked[key]:
            if spec == prior:
                break
            idx = 2 + plan[key].index(spec)
            if key in installed:
                assert installed[key] == prior
                beats = []
                for r in records:
                    for mode in ("read", "warm"):
                        gain, wins, weak = comparison(r, mode, idx, previous)
                        beats.append(
                            gain >= 0.01 and wins >= 0.75 * r["rounds"] and weak > 0
                        )
                if not all(beats):
                    continue
            trial = spec
            break
        if trial != prior:
            changes[key] = trial
    return changes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--installed", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--screen", nargs=2, type=Path, required=True)
    args = p.parse_args()
    prior = json.loads(args.base.read_bytes())
    updates = choose(
        args.screen,
        json.loads(args.plan.read_bytes()),
        prior,
        json.loads(args.installed.read_bytes()),
    )
    save(args.out, {**prior, **updates})
    for k, v in updates.items():
        print(k, packed(v))
