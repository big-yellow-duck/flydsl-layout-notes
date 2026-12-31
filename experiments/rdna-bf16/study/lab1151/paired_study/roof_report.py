"""Audit the local roof calibration and flag the held-back rate for each proxy."""

import argparse
import itertools
import json
import math
from statistics import median

from review import F, csv_out, packed, save


def report(prefix):
    data = list(map(json.loads, (F / f"{prefix}.jsonl").read_text().splitlines()))
    assert len(data) == 66 and len({r["seed"] for r in data}) == 2
    assert len({packed(r["source_sha256"]) for r in data}) == 1
    table = {}
    for r in data:
        key = packed(r["key"])
        assert "gfx1151" in r["device"] and r["clock"] == "hip_event_per_replay"
        assert len(r["times"]) == 25 and all(0 < t < math.inf for t in r["times"])
        us = median(r["times"])
        if r["kind"] == "square":
            n = int(r["key"].removeprefix("square"))
            assert n in (2048, 3072, 4096, 6144, 8192)
            assert r["flops"] == 2 * n**3 and r["sampled_fp32_error"] < 0.003
            assert r["tflops"] == r["flops"] / us / 1e6 and r["reps"] == 2
        else:
            assert r["bytes"] == 2**30 * (2 if r["kind"] == "copy" else 1)
            assert r["gbs"] == r["bytes"] / us / 1000 and r["reps"] == 3
        assert (r["run"], key) not in table
        table[r["run"], key] = r
    read = [packed(k) for k in itertools.product((4, 8, 16), (1, 4, 8), (0, 3, 6))]
    for i in (0, 1):
        for step in range(25):
            assert sorted(
                table[i, k]["order"][step] for k in read + [packed("copy")]
            ) == list(range(28))
    rows = []
    summary = {}
    for kind in ("read", "copy", "square"):
        candidates = []
        for (i, key), r in table.items():
            if i or r["kind"] != kind:
                continue
            other = table[1, key]
            assert r["seed"] != other["seed"] and r["kind"] == other["kind"]
            unit = "tflops" if kind == "square" else "gbs"
            row = {
                "kind": kind,
                "key": key,
                "unit": unit,
                "run0_us": median(r["times"]),
                "run1_us": median(other["times"]),
                "run0": r[unit],
                "run1": other[unit],
                "lower": min(r[unit], other[unit]),
            }
            rows.append(row)
            candidates.append(row)
        # Selection uses run 0 alone. Report the held-out number explicitly.
        best = max(candidates, key=lambda r: r["run0"])
        print(
            kind,
            best["key"],
            best["unit"],
            round(best["run0"], 3),
            round(best["run1"], 3),
        )
        summary[kind] = {**best, "key": json.loads(best["key"])}
    csv_out(F / f"{prefix}.csv", rows)
    save(F / f"{prefix}.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", nargs="?", default="roofline")
    report(p.parse_args().prefix)
