"""Additional independent campaigns applying the same native-order tests."""

import argparse
import json
from collections import Counter
from unittest.mock import patch

from . import search
from .grid import BASE, SIZES, key, write


def canonical():
    """Confirm low-M candidates with BF16 QSA inputs and all layer weights."""
    runs = BASE.parents[1]
    allowed = json.loads((runs / "canonical_grid.json").read_bytes())
    short = {}
    for r in map(json.loads, (runs / "canonical.jsonl").read_text().splitlines()):
        sid, m = r["id"], r["m"]
        if sid not in SIZES or (sid == 111 and m in (1, 2, 4)):
            continue
        name = key(sid, m)
        assert name == r["route"] and 1 <= m <= 5
        scores = sorted(
            (a for a in r["results"] if isinstance(a["spec"], dict)),
            key=lambda a: a["us"],
        )
        assert len(scores) == len(allowed[name]) and all(
            a["spec"] in allowed[name] for a in scores
        )
        # Keep the quickest combinations and the best from every additional
        # column grouping. Discard the pilot timings after nomination.
        keep = [v["spec"] for v in scores[:5]]
        for v in scores[5:]:
            if v["spec"]["cols"] not in {s["cols"] for s in keep}:
                keep.append(v["spec"])
        assert all(v["reduction"] in (3, 4) and v["kernel"] == "row_dot" for v in keep)
        short[name] = keep
    assert len(short) == 40, len(short)
    return short


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["canonical", "freeze"])
    p.add_argument("name")
    a = p.parse_args()
    dest = BASE / a.name
    dest.mkdir(exist_ok=True, parents=True)
    if a.action == "freeze":
        with patch.object(search, "BASE", dest):
            plan = search.freeze()
        file = "hold.json"
    else:
        plan = canonical()
        file = "short.json"
    write(dest / file, plan)
    print(
        file,
        len(plan),
        "keys",
        sum(map(len, plan.values())),
        Counter(k.split("/")[1] for k in plan),
    )


if __name__ == "__main__":
    main()
