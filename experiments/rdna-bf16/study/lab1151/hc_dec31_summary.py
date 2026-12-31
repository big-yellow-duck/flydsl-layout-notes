"""Check graph evidence and report 81-call results separately from per-route gains."""

import argparse
import csv
import json
from collections import Counter

from hc_gated.counters import SYMBOLS, verify
from hc_gated.plans import GRAPHS, route_key
from lab1151.hc_dec31_reconcile import ARCH, LAB, approve, directory


def summarize(root):
    cyclic = (root / "adapter.patch").is_file()
    bits = {}
    if cyclic:
        from lab1151.runs.dec31_hc.native.stage import stage
        from lab1151.runs.dec31_hc.native.stage import tables as verify_tables
        from lab1151.runs.dec31_hc.native.strict import report

        assert "cyclic" in SYMBOLS, "Place the staged package first on PYTHONPATH"
        stage(root, verify=True)
        verify_tables(root, verify=True)
        selected = report(root, verify=True)
        for i in (0, 1):
            path = root / f"stack{i}.jsonl"
            for row in map(json.loads, path.read_bytes().splitlines()):
                assert row["routed_bits"][3] == 0 and row["stock_bits"][1] == 0
                m = row["m"]
                bits[m] = max(bits.get(m, 0), row["stock_bits"][3])
        assert set(bits) == set(GRAPHS)
    else:
        rows, selected = approve(root, verify=True)
        assert len(rows) == 2 * len(GRAPHS)
    with (root / "profile/gemm_agent_info.csv").open() as f:
        (device,) = [a for a in csv.DictReader(f) if a["Name"] == ARCH]
    assert device["Agent_Type"] == "GPU" and device["Wave_Front_Size"] == "32"
    for name in ("kernel_trace", "counter_collection"):
        with (root / f"profile/gemm_{name}.csv").open() as f:
            assert {r["Agent_Id"] for r in csv.DictReader(f)} == {
                "Agent " + device["Node_Id"]
            }
    counters = list(verify(root / "profile", ARCH, {"graph": selected}))
    assert len(counters) == len(selected) * 3
    for r in counters:
        assert r["replays"] == 5 and r["SQ_WAVES_sum"] > 0
        if r["method"] == "worker":
            assert r["Scratch_Size"] == 0
    launches = Counter(r["dispatches"] for r in counters if r["method"] == "worker")
    tables = root / "package/lab1151/rdna_linear"
    for name in ("routes.json", "hc_routes.json"):
        assert (tables / name).read_bytes() == (root / name).read_bytes()
    assert not list(tables.glob("*eager*"))
    with (root / "stack.csv").open() as f:
        stack = list(csv.DictReader(f))
    assert sorted(int(r["m"]) for r in stack) == list(GRAPHS)
    assert (root / "runs/hc_inputs").resolve() == (LAB / "runs/dec31/bf16/hc").resolve()
    if not cyclic:
        assert (root / "hc_stack.py").read_bytes() == (LAB / "hc_stack.py").read_bytes()
    with (root / "profile.log").open() as f:
        smoke = [
            json.loads(line)
            for line in f
            if line.startswith('{"shape":') and '"max_rel_l2"' in line
        ]
    assert all(r["checks"] == 3 and 0 <= r["max_rel_l2"] < 0.006 for r in smoke)
    assert len(smoke) == len(selected)
    if cyclic:
        assert all(r["max_rel_l2"] == 0 for r in smoke)
    assert {tuple(r["shape"]) for r in smoke} == {
        tuple(map(int, k.split("/")[1:])) for k in selected
    }
    result = []
    for r in stack:
        m = int(r["m"])
        assert r["mode"] == "graph" and int(r["layers"]) == 81
        choices = [selected.get(route_key(ARCH, m, p)) for p in (272, 256)]
        expected = 80 * int(bool(choices[0])) + int(bool(choices[1]))
        assert int(r["fused"]) == expected
        limit = max(2.0, 2 * float(r["stock_max_aa_drift_pct"]))
        passed = all(
            float(r[arm + "_min_saved_pct"]) >= limit
            and float(r[arm + "_weaker_order_pct"]) > 0
            and int(r[arm + "_min_wins"]) >= 0.75 * int(r["rounds_each"])
            for arm in ("stock", "prior")
        )
        result.append(
            {
                "m": m,
                "body": choices[0]["kernel"] if choices[0] else "fallback",
                "final": choices[1]["kernel"] if choices[1] else "fallback",
                "fused_calls": expected,
                "worker_vs_stock_changed_elements": bits.get(m, ""),
                "max_rel_stock": r["max_l2_stock"],
                "stock_us": r["stock_us"],
                "independent_us": r["prior_us"],
                "worker_us": r["worker_us"],
                "vs_stock_pct": r["stock_saved_pct"],
                "vs_independent_pct": r["prior_saved_pct"],
                "floor_pct": round(
                    min(float(r[a + "_min_saved_pct"]) for a in ("stock", "prior")), 4
                ),
                "required_pct": round(limit, 4),
                "min_wins": min(int(r[a + "_min_wins"]) for a in ("stock", "prior")),
                "claim": bool(expected and passed),
                "max_rel_captured": r["max_l2_captured"],
                "max_rel_fp32": r["max_l2_fp32"],
            }
        )
    with (root / "holdout.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    print(
        len(selected),
        "qualified graph keys",
        dict(launches),
        "worker dispatches per key",
    )
    print(sum(r["replays"] * r["dispatches"] for r in counters), "verified dispatches")
    print("81-call wins", [r["m"] for r in result if r["claim"]])
    print(
        "max relative L2",
        max(
            float(x) for r in result for x in (r["max_rel_captured"], r["max_rel_fp32"])
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("study", type=directory)
    summarize(ap.parse_args().study)
