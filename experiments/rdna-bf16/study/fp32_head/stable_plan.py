"""Freeze one FP32 soft-cap alternative on previously accepted WMMA tiles.

A shape may qualify only through a new double control, including the original
fused kernel. A change cannot transfer to a different tile or an unmatched key.
"""

from pathlib import Path
import argparse
import json
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def stage(arch):
    base = ROOT / ("lab" + arch[3:])
    stock = base / "rdna_linear/capped_eager_routes.json"
    runs = base / "runs"
    folder = runs / "capped"
    old = json.loads(stock.read_bytes())
    assert old and all(not v.get("fast_cap") for v in old.values())
    data = [
        json.loads(line) for line in (runs / "caps2.jsonl").read_text().splitlines()
    ]
    ramp = json.loads((runs / "caps2.ramp.json").read_bytes())
    controls = {r["test"]: r for r in ramp if r["epilogue"] == 0}
    probe = {r["test"]: r for r in ramp if r["epilogue"] == 3}
    assert controls.keys() == probe.keys() == {"tiny", "cutoff", "linear", "saturated"}
    for name, r in probe.items():
        # Many points less than one FP32 ULP apart can tie in the narrow ramp.
        assert r["changed"] <= controls[name]["changed"]
        assert r["relative_l2"] < 2e-5 and r["max_abs"] < 1e-4 and not r.get("lower", 0)
    selected = {}
    for row in data:
        key = row["key"]
        assert key.startswith(arch + "/")
        if old.get(key) != row["config"]:
            continue
        m = int(key.split("/")[1])
        if m < 128:
            continue
        tests = [v for v in row["data"] if v["epilogue"] == 3]
        assert len(tests) == 4
        if any(
            v["changed"] or v["relative_l2"] >= 2e-5 or v["max_abs"] >= 1e-4
            for v in tests
        ):
            continue
        original, stable, _ = row["samples"]
        assert len(original) == len(stable) == 12
        delta = 1 - median(stable) / median(original)
        if delta >= 0.008:
            assert key not in selected
            selected[key] = dict(old[key], kernel="head_wmma", fast_cap=True)
    print(arch, len(selected), "nominated in", len(old), "approved WMMA configs")
    for name, contents in (
        ("stable_base", stock.read_bytes()),
        (
            "stable_plan",
            (json.dumps(selected, sort_keys=True, indent=2) + "\n").encode(),
        ),
    ):
        p = folder / (name + ".json")
        if p.exists() and p.read_bytes() != contents:
            raise ValueError(f"Plan changed: {p}")
        p.write_bytes(contents)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch", nargs="+", choices=["gfx1100", "gfx1151", "gfx1201"])
    for arch in p.parse_args().arch:
        stage(arch)
