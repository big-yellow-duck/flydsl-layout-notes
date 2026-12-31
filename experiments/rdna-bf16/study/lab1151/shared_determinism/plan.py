"""Recreate the isolated test candidates from the existing APU screening data.

This script does not tune or publish production routes. Each ordered pair is
the first existing exact-at-both-stages candidate. M8 transfers M4's launch
parameters, for a fixed-order comparison outside the native wvSplitK domain.
"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


def generate():
    base = RUNS / "shared/gfx1151"
    d = [defaultdict(dict) for _ in range(2)]
    for i, groups in enumerate(d):
        for r in map(json.loads, (base / f"sm_scan{i}.jsonl").read_text().splitlines()):
            times = r["times"]["rotate"]
            assert r["tp"] == 1 and r["mode"] == "screen" and max(r["errors"]) < 0.008
            assert r["reverse"] == bool(i) and len(times) == len(r["specs"]) + 2
            for t, c in zip(times[2:], r["specs"], strict=True):
                groups[r["key"]][json.dumps(c, sort_keys=True)] = median(t) / min(
                    map(median, times[:2])
                )
    assert d[0].keys() == d[1].keys()

    def pick(k):
        assert d[0][k].keys() == d[1][k].keys()
        return json.loads(
            min(d[0][k], key=lambda spec: max(d[0][k][spec], d[1][k][spec]))
        )

    ordered = json.loads(
        (RUNS / "shared_ordered/tp1/ordered_grid/joint.json").read_bytes()
    )
    plan = {}
    for m in [1, 2, 4, 5, 8]:
        cfg = ordered[f"gfx1151/{4 if m == 8 else m}/shared"][0]
        assert all(m % s["rows"] == 0 for s in cfg.values())
        assert cfg["up"]["k_chunk"] == 16 and cfg["down"]["k_chunk"] == 8
        raw = {k: pick(f"gfx1151/{m}/{k}") for k in ["up", "down"]}
        plan[str(m)] = {"ordered": cfg, "throughput": raw}
    return plan


if __name__ == "__main__":
    assert generate() == json.loads((HERE / "plan.json").read_bytes())
    print("Five candidate schedules verified")
