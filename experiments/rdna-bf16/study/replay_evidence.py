"""Join equivalent 120-projection Qwen4 replays, keeping both controls.

One replay runs 30 GDN and 10 sparse attention blocks. Each contributes
two projections sharing their input and one output projection. TP2 means
local shapes on one rank. No layer-to-layer dependencies are simulated.
"""

import csv
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from shape_coverage import ARCHES
from ceilings import average

from hc_gated.plans import GRAPHS as MS


def unpack(arch, row, pairs):
    def number(name):
        v = float(row[name])
        if not isfinite(v):
            raise ValueError((arch, name, v))
        return v

    tp, m, weights = [int(row[k]) for k in ("tp", "m", "weights")]
    assert tp in (1, 2) and m in MS and weights == 120
    used = []
    for fam, count in (("gdn", 30), ("qsa", 10)):
        expected = pairs[arch, fam.upper(), "TP" + str(tp), m]
        num = int(row[fam + "_paired"])
        if num != count * int(expected):
            raise ValueError(f"Outdated pair replay for {arch} TP{tp} {fam} M={m}")
        used.append(num)
    inputs = row.get("operands", "generated")
    assert inputs == ("checkpoint" if tp == 1 and arch == "gfx1151" else "generated")
    rounds = int(row.get("rounds_each") or row["rounds_per_gpu"])
    drift = number(
        "max_aa_drift_pct" if "max_aa_drift_pct" in row else "stock_max_aa_drift_pct"
    )
    error = number("max_relative_l2")
    assert rounds == 120 and 0 <= error < 0.006 and drift >= 0
    values = {k: number(k + "_us") for k in ("stock", "worker", "independent")}
    assert min(values.values()) > 0
    combined = dict(
        arch=arch,
        tp=tp,
        m=m,
        weights=weights,
        operands=inputs,
        gdn_paired=used[0],
        qsa_paired=used[1],
        rounds_per_run=rounds,
        stock_us=values["stock"],
        independent_us=values["independent"],
        worker_us=values["worker"],
        max_aa_drift_pct=drift,
        max_relative_l2=error,
    )
    for name in ("stock", "independent"):
        delta = 100 * (1 - values["worker"] / values[name])
        saved = number(name + "_saved_pct")
        assert isclose(delta, saved, abs_tol=0.002)
        wins = int(row[name + "_min_wins"])
        assert 0 <= wins <= rounds
        combined[name + "_saved_pct"] = saved
        combined[name + "_min_saved_pct"] = number(name + "_min_saved_pct")
        combined[name + "_min_wins"] = wins
    return combined


def reference(row, device):
    # Treat each pair as one logical read of its shared input, even when
    # two kernels run. The QSA indexer remains replicated at TP2.
    tp, m = row["tp"], row["m"]
    dims = (
        (30, (12288 + 64) // tp, 2048),
        (10, 9216 // tp + 640, 2048),
        (40, 2048, 4096 // tp),
    )
    weights = sum(c * n * k for c, n, k in dims)
    reads = 2 * sum(c * (n + m) * k for c, n, k in dims)
    flops = 2 * m * weights
    memory = reads / (1e3 * device["read_gbs"])
    compute = flops / (1e6 * device["wmma_tflops"])
    ideal = max(memory, compute)
    t = row["worker_us"]
    return dict(
        weight_bytes=2 * weights,
        read_bytes=reads,
        logical_flops=flops,
        worker_gbs=round(reads / t / 1e3, 4),
        worker_tflops=round(flops / t / 1e6, 4),
        ideal_limit="read" if memory >= compute else "WMMA",
        reference_us=round(ideal, 4),
        reference_pct=round(100 * ideal / t, 3),
        stock_reference_pct=round(100 * ideal / row["stock_us"], 3),
    )


def load(root, installed, strict):
    devices = average()
    pairs = {
        (r["arch"], r["family"], r["tp"], r["m"]): r["selected"] for r in installed
    }
    out = []
    for arch in ARCHES:
        csv_path = root / ("lab" + arch[3:]) / "runs" / "pair_stack.csv"
        if not csv_path.is_file() and not strict:
            continue
        with csv_path.open() as f:
            data = list(csv.DictReader(f))
        covered = {(int(r["tp"]), int(r["m"])) for r in data}
        expected = set(product([1, 2], MS))
        if not strict and len(data) in (28, 32):
            missing = (24, 40, 48, 56) if len(data) == 28 else (48, 56)
            expected = {v for v in expected if v[1] not in missing}
        assert len(data) == len(covered) and covered == expected, csv_path
        try:
            evidence = [unpack(arch, r, pairs) for r in data]
        except (KeyError, ValueError) as e:
            if strict:
                raise
            print("Preview omitted unverified replay", arch, e)
            continue
        for r in evidence:
            r.update(reference(r, devices[arch]))
            r["source"] = str(csv_path.relative_to(root))
        out.extend(evidence)
    return sorted(out, key=lambda r: (r["arch"], r["tp"], r["m"]))


def quality(path, strict):
    if not path.is_file() and not strict:
        return []
    totals = {"text": 480, "piece": 32, "ids": 324, "ids_first": 18}
    with path.open() as f:
        raw = [r for r in csv.DictReader(f) if r["suite"] in totals]
    if strict:
        for tag in ("teacher_aa", "teacher_final"):
            rows = [r for r in raw if r["test"] == tag]
            assert (
                len(rows) == 4
                and {r["suite"]: int(r["positions"]) for r in rows} == totals
            ), tag
    for r in raw:
        n, match = int(r["positions"]), int(r["matches"])
        assert n > 0 and 0 <= match <= n
        assert n == (256 if r["test"] == "stock_b8_to_b1" else totals[r["suite"]])
        assert isclose(float(r["agreement_pct"]), 100 * match / n)
        assert all(
            isfinite(float(v)) for k, v in r.items() if k not in ("test", "suite")
        )
        assert isclose(
            float(r["test_nll"]) - float(r["stock_nll"]),
            float(r["delta_nll"]),
            abs_tol=1e-10,
        )
        assert -1e-10 <= float(r["mean_kl"]) and 0 <= float(r["mean_tv"]) <= 1
    return raw


def write(path, rows):
    assert rows
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    from shape_coverage import pair_results

    root = Path(__file__).resolve().parent
    write(root / "projection_replays.csv", load(root, pair_results(root), True))
