"""Summarize shared dispatch geometry from the existing unmodified worker trace."""

import csv
import re
from hashlib import sha256
from pathlib import Path

from report import write

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
TRACE = RUNS / "shrink_small"


def summarize():
    batches = (1, 2, 4, 8)
    selected = {
        row["region"]: int(row["rows"])
        for row in csv.DictReader((RUNS / "shrink_small_audit.csv").open())
        if row["mode"] == "FULL"
        and row["rows"] == row["req"]
        and int(row["rows"]) in batches
    }
    assert sorted(selected.values()) == list(batches)
    windows = {
        selected[row["Function"]]: (
            row["Function"],
            int(row["Start_Timestamp"]),
            int(row["End_Timestamp"]),
        )
        for row in csv.DictReader((TRACE / "model_marker_api_trace.csv").open())
        if row["Function"] in selected
    }
    by = {b: [] for b in batches}
    for row in csv.DictReader((TRACE / "model_kernel_trace.csv").open()):
        start = int(row["Start_Timestamp"])
        for b, (_, low, high) in windows.items():
            if low < start < high:
                assert int(row["End_Timestamp"]) <= high
                by[b].append(row)
    for b, calls in by.items():
        anchors = [
            i for i, x in enumerate(calls) if "act_and_mul_kernel" in x["Kernel_Name"]
        ]
        assert len(anchors) == 40
        offsets = {-1: "gate_up", 0: "SwiGLU", 1: "down", 2: "scalar"}
        if b == 8:
            offsets[3] = "scalar_reduce"
        for offset, role in offsets.items():
            rows = [calls[i + offset] for i in anchors]
            names = {r["Kernel_Name"] for r in rows}
            assert len(names) == 1
            name = next(iter(names))
            short = (
                name.split("(")[0]
                if name.startswith("void wvSplitK")
                else name.split("_MI16")[0]
            )
            if role == "SwiGLU":
                short = "act_and_mul_kernel"
            elif b <= 4:
                assert name.startswith("void wvSplitK_hf_sml")
            elif role == "scalar_reduce":
                assert "PostGSU4" in name
            else:
                assert re.search(
                    {
                        "gate_up": "MT16x16x64_",
                        "down": "MT16x16x32_",
                        "scalar": "MT64x96x32_",
                    }[role],
                    name,
                )
            geom = {
                (
                    r["Grid_Size_X"],
                    r["Grid_Size_Y"],
                    r["Grid_Size_Z"],
                    r["Workgroup_Size_X"],
                    r["Workgroup_Size_Y"],
                    r["Workgroup_Size_Z"],
                )
                for r in rows
            }
            ((grid, y, z, block, wy, wz),) = geom
            yield {
                "marker": windows[b][0],
                "batch": b,
                "role": role,
                "launches": len(rows),
                "symbol": short,
                "grid": "x".join((grid, y, z)),
                "block": "x".join((block, wy, wz)),
                "name_sha": sha256(name.encode()).hexdigest(),
            }
        shift = 4 if b == 8 else 3
        assert all("sigmoid_kernel" in calls[i + shift]["Kernel_Name"] for i in anchors)


if __name__ == "__main__":
    write("stock_trace.csv", list(summarize()))
