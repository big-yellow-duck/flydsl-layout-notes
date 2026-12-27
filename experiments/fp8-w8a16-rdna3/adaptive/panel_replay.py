"""Validate one panel per workload on new inputs and new timing orders."""

import json

import torch
from adaptive import matmul_fp8, prepare
from panel_sweep import CASES, RESULTS, weights_for_case
from policy import MIXES, prepare_adaptive, prepare_panel
from replay import measure_paths
from standalone import compare

SEEDS = (1723, 6737, 9721)
# Six comparisons per case and workload, even if two policies pick the same pack.
TESTS = len(CASES) * len(MIXES) * 6


def validate(weights, profile, counts):
    b = weights[0][0]
    names = {
        "control": "rows" if "rows" in profile["layouts"] else "aligned",
        "previous": prepare_adaptive(b, counts).layout,
        "rule": prepare_panel(b).layout,
        "calibrated": prepare_adaptive(b, counts, profile=profile).layout,
    }
    assert names["rule"] == profile["selected"]
    if "32x512" in profile["layouts"]:
        names["long"] = "32x512"
    paths = {
        v: (matmul_fp8, [prepare(w, v) for w, _ in weights])
        for v in dict.fromkeys(names.values())
    }
    samples, us = measure_paths(weights, counts, paths, SEEDS)
    comparisons = {
        f"{a}/{v}": compare(samples, names[a], names[v], TESTS)
        for a, v in (
            ("control", "rule"),
            ("previous", "rule"),
            ("control", "calibrated"),
            ("previous", "calibrated"),
            ("rule", "calibrated"),
            ("rule", "long"),
        )
        if v in names
    }
    return {
        "layouts": names,
        "us_per_call": us,
        "comparisons": comparisons,
        "sequence_us": samples,
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    results = {"seeds": SEEDS, "mixes": MIXES, "tests": TESTS, "cases": {}}
    for key in CASES:
        weights = weights_for_case(key)
        profile = json.loads((RESULTS / f"{key}.json").read_text())
        results["cases"][key] = {}
        for mix, counts in MIXES.items():
            row = validate(weights, profile, counts)
            results["cases"][key][mix] = row
            print(
                key,
                mix,
                row["layouts"],
                {v: round(t, 1) for v, t in row["us_per_call"].items()},
                [k for k, v in row["comparisons"].items() if v["win"]],
                flush=True,
            )
    (RESULTS / "replay.json").write_text(json.dumps(results, indent=2) + "\n")
