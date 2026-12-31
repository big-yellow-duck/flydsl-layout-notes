"""Summarize accepted component graphs, counter checks and measured bandwidth."""

import argparse
import csv
from collections import defaultdict
from statistics import median

from review import F, csv_out, obj, save


def summary(path, profile, calibration):
    calibration = obj(F / f"{calibration}.json")
    read = calibration["read"]["run1"]
    flops = calibration["square"]["run1"]
    evidence = list(csv.DictReader((path / "decisions.csv").read_text().splitlines()))
    pmc = list(
        csv.DictReader((path / profile / "by_shape.csv").read_text().splitlines())
    )
    indexed = {(r["key"], r["method"]): r for r in pmc}
    accepted = [r for r in evidence if r["selected"] == "1"]
    assert {r["key"] for r in pmc} == {r["key"] for r in accepted}
    assert len(pmc) == len(indexed) == 3 * len(accepted)
    by_family = defaultdict(list)
    details = []
    for r in accepted:
        m, n, b = map(int, (r["m"], r["n"], r["aux"]))
        k = 2048
        layers = 30 if r["family"] == "gdn" else 10
        fields = {name: r[name] for name in ("key", "family", "tp", "kind", "evidence")}
        byte_count = 2 * ((n + b) * k + m * k + m * (n + b))
        macs = m * k * (n + b)
        us = float(r["rotate_paired_us"])
        probes = {
            method: indexed[r["key"], method]
            for method in ("stock", "single", "paired")
        }
        assert int(probes["paired"]["dispatches"]) == 1
        assert all(int(probes[name]["dispatches"]) >= 2 for name in ("stock", "single"))
        bit_changes = int(r["bit_mismatch_main"]) + int(r["bit_mismatch_aux"])
        independent = int(r["independent_bit_mismatch_main"]) + int(
            r["independent_bit_mismatch_aux"]
        )
        fields.update(
            m=m,
            n=n,
            aux=b,
            layers=layers,
            bit_changes=bit_changes,
            single_bit_changes=independent,
            values=int(r["values"]),
            exact=int(bit_changes == 0),
            max_rel_l2_vs_stock=float(r["max_rel_l2_vs_stock"]),
            max_rel_l2_vs_fp32_sample=float(r["max_rel_l2_vs_fp32_sample"]),
            useful_gbs=byte_count / us / 1e3,
            tflops=2 * macs / us / 1e6,
            read_proxy_pct=100 * (byte_count / us / 1e3) / read,
            compute_proxy_pct=100 * (2 * macs / us / 1e6) / flops,
        )
        for method, counters in probes.items():
            for col in (
                "dispatches",
                "Scratch_Size",
                "VGPR_Count",
                "SQ_INSTS_ALL_sum",
                "SQ_WAVES_sum",
                "FETCH_SIZE",
            ):
                fields[f"{method}_{col}"] = float(counters[col])
            fields[f"graph_{method}_ms"] = (
                float(r[f"rotate_{method}_us"]) * layers / 1e3
            )
        for mode in ("read", "warm", "rotate"):
            for ref in ("stock", "single"):
                fields[f"{mode}_min_pct_vs_{ref}"] = float(r[f"{mode}_vs_{ref}_pct"])
        details.append(fields)
        by_family[r["family"], r["tp"]].append(fields)
    csv_out(path / "replay.csv", details)
    totals = []
    for (family, tp), group in sorted(by_family.items()):
        row = {
            "family": family,
            "tp": int(tp),
            "m": sorted(r["m"] for r in group),
            "keys": len(group),
            "exact": sum(r["exact"] for r in group),
            "values": sum(r["values"] for r in group),
            "bit_changes": sum(r["bit_changes"] for r in group),
            "single_bit_changes": sum(r["single_bit_changes"] for r in group),
            "median_read_proxy_pct": median(r["read_proxy_pct"] for r in group),
            "median_compute_proxy_pct": median(r["compute_proxy_pct"] for r in group),
            "max_rel_l2": max(r["max_rel_l2_vs_stock"] for r in group),
            "max_fp32_sample_rel_l2": max(
                r["max_rel_l2_vs_fp32_sample"] for r in group
            ),
        }
        for mode in ("read", "warm", "rotate"):
            for ref in ("stock", "single"):
                name = f"{mode}_min_pct_vs_{ref}"
                row[name] = median(r[name] for r in group)
                row[f"{mode}_worst_pct_vs_{ref}"] = min(r[name] for r in group)
        totals.append(row)
        print(
            family,
            tp,
            row["m"],
            "exact",
            row["exact"],
            "rotate",
            round(row["rotate_min_pct_vs_stock"], 2),
            round(row["rotate_min_pct_vs_single"], 2),
        )
    save(
        path / "summary.json",
        {
            "held_read_gbs": read,
            "held_square_tflops": flops,
            "keys": len(accepted),
            "tested": len(evidence),
            "by_family": totals,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--profile", default="proof")
    p.add_argument("--calibration", default="roofline")
    a = p.parse_args()
    summary(F / a.run, a.profile, a.calibration)
