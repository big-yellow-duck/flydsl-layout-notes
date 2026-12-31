"""Compare Qwen4 down kernels and empirical read rates on the same tensors."""

import argparse
import csv
import json
from math import isfinite
from statistics import median

from hc_gated.dot_lab.subwave_audit import decode
from lab1151.summarize_pmc import profile_samples

from .grid import ROOT, read, records, route

WEIGHT_BYTES = 272 * 8192 * 2


def load(tag):
    rec = read(tag)
    with (ROOT / "read_down_isa.csv").open() as f:
        meta = list(csv.DictReader(f))
    for r, case in zip(meta, rec["cases"][: len(meta)], strict=True):
        assert r["name"] == case["name"]
        assert all(r[k] == str(v) for k, v in case["address"].items())
        assert int(r["expected_loads"]) * 32 * 16 == WEIGHT_BYTES
    return rec, meta


def timing(a, b):
    x, meta = load(a)
    y, _ = load(b)
    assert (
        x["seed"] != y["seed"]
        and x["source"] == y["source"]
        and x["cases"] == y["cases"]
    )
    installed = read("read_installed")
    cases = x["cases"]
    assert [r["name"] for r in cases[:2]] == ["flat_a", "flat_b"]
    assert len(cases) == len(meta) + 8
    assert meta[0]["digest"] == meta[1]["digest"]
    for m, c in enumerate(cases[len(meta) :], 1):
        assert c["m"] == m and c["spec"] == installed[route(m)]
        assert len(c["errors"]) == 4 and all(0 <= e < 0.006 for e in c["errors"])
    n = len(cases)
    samples = []
    for r in (x, y):
        assert r["copies"] == 80
        assert len(r["orders"]) == 20 and all(
            sorted(order) == list(range(n)) for order in r["orders"]
        )
        for j in range(1, 19, 2):
            assert r["orders"][j] == r["orders"][j + 1][::-1]
        t = r["times"]["rotate"]
        assert len(t) == n and all(
            len(tt) == 20 and all(isfinite(v) and v > 0 for v in tt) for tt in t
        )
        samples.append(t)
    rows = []
    for i, case in enumerate(cases):
        m = case.get("m", 0)
        spec = case.get("spec", "read")
        a, b = [s[i] for s in samples]
        mid = median(a + b)
        relative = [median(s[k]) / median(s[i]) for s in samples for k in (0, 1)]
        row = {
            "name": case["name"],
            "m": m,
            "method": spec if isinstance(spec, str) else spec["kernel"],
            "us_a": median(a),
            "us_b": median(b),
            "pooled_us": mid,
            "weight_gbs": WEIGHT_BYTES / 1e3 / mid,
            "useful_gbs": (WEIGHT_BYTES + 2 * m * (8192 + 272)) / 1e3 / mid,
            "flat_pct": 100 * median(relative),
            "flat_min_pct": 100 * min(relative),
            "flat_max_pct": 100 * max(relative),
            "max_rel": max(case["errors"]) if m else "",
            "spec": json.dumps(case, sort_keys=True),
        }
        rows.append(row)
        print(
            row["name"],
            round(mid, 3),
            round(row["weight_gbs"], 2),
            round(row["flat_pct"], 2),
        )
    records("read_down_summary", rows)


def audit(tag):
    rec, meta = load(tag)
    assert rec["copies"] == 1 and len(rec["cases"]) == len(meta)
    raw, bad, groups = profile_samples(ROOT / tag, decode, complete=True)
    assert not bad and set(groups) == {(0, i) for i in range(len(meta))}
    out = []
    for i, r in enumerate(meta):
        waves = int(r["wave_count"])
        expected = {
            "SQ_WAVES_sum": waves,
            "SQ_INSTS_TEX_LOAD_sum": int(r["expected_loads"]),
            "SQ_INSTS_TEX_STORE_sum": waves,
            "SQ_INSTS_ALL_sum": int(r["expected_issue"]),
        }
        reps = groups[0, i]
        assert set(reps) == set(range(5))
        for runs in reps.values():
            (call,) = runs
            assert call["symbol"].startswith("_hc_down_read")
            assert call["Grid_Size"] == 32 * waves and call[
                "Workgroup_Size"
            ] == 32 * int(r["waves"])
            assert call["VGPR_Count"] >= int(r["vgpr_count"])
            assert call["LDS_Block_Size"] == call["Scratch_Size"] == 0
            for k, v in expected.items():
                assert call[k] == v, (r["name"], k, v, call[k])
        out.append(
            {"name": r["name"], "digest": r["digest"], "replays": len(reps), **expected}
        )
    assert len(raw) == 5 * len(meta)
    records(tag + "_summary", out)
    print(len(raw), "exact dispatches, 8704 wave loads per weight")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    args = p.parse_args()
    if len(args.tags) == 1:
        audit(args.tags[0])
    else:
        timing(*args.tags)
