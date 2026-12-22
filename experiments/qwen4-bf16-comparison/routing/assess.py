"""Rebuild the first queue and the independent, smaller, complete-answer batches."""

import argparse
from pathlib import Path

from fixtures import save_cases
from full_analysis import process
from loads import actual
from phase_profiles import build
from verify_study import verify

GROUPS = {
    "queue1": (["full-queue-1"], 176),
    "small": (["full-08", "full-16", "full-32"], 56),
}


def assess(name):
    tags, n = GROUPS[name]
    source = Path("runs/full")
    out = Path("results") / name
    process(source, out, tags=tags)
    build(source, out)
    actual(out)
    verify(paired=False, stats=out, expected=n)
    save_cases(source, out, Path("replays") / name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="*", choices=list(GROUPS), default=list(GROUPS))
    args = p.parse_args()
    for name in args.groups:
        assess(name)
