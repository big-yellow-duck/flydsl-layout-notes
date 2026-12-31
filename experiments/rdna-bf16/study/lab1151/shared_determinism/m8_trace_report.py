"""Correlate each roctx range to one HIP graph replay and its shared kernels."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

from m8_report import write

HERE = Path(__file__).resolve().parent
R9700 = HERE.parents[1] / "lab1201/runs/bf16_repeat"
APU = HERE.parent / "runs"


def summarize(arch, path):
    def trace(name):
        with (path / f"model_{name}_trace.csv").open() as file:
            return list(csv.DictReader(file))

    api = [r for r in trace("hip_api") if r["Function"] == "hipGraphLaunch"]
    names = [r for r in trace("marker_api") if r["Function"].startswith("shared8/")]
    kernels = trace("kernel")
    assert len(api) == len(names) == 9
    stats = [
        json.loads(s)
        for s in path.with_suffix(".log").read_text().splitlines()
        if s.startswith('{"arch":')
    ]
    assert len(stats) == 9
    prior = {}
    total = 0
    for label, r in zip(names, stats, strict=True):
        mode = r["mode"]
        low, high = int(label["Start_Timestamp"]), int(label["End_Timestamp"])
        assert (
            r["arch"] == arch
            and label["Function"] == f"shared8/{arch}/{mode}/{r['repeat']}"
        )
        if mode != "alternate":
            assert not any(r["differences"])
        (launch,) = [
            v
            for v in api
            if low <= int(v["Start_Timestamp"]) <= int(v["End_Timestamp"]) <= high
        ]
        ops = [v for v in kernels if v["Correlation_Id"] == launch["Correlation_Id"]]
        assert all(
            low <= int(v["Start_Timestamp"]) <= int(v["End_Timestamp"]) <= high
            for v in ops
        )
        sig = [
            (
                v["Kernel_Id"],
                v["Kernel_Name"],
                v["Grid_Size_X"],
                v["Workgroup_Size_X"],
                v["Scratch_Size"],
            )
            for v in ops
        ]
        assert sig == prior.setdefault(mode, sig)
        total += len(ops)
    assert total == len(kernels) and len(prior) == 3
    for mode, ops in prior.items():
        if arch == "gfx1151":
            if mode == "stock":
                want = (
                    "MT16x16x64",
                    "act_and_mul_kernel",
                    "MT64x96x32",
                    "PostGSU4",
                    "sigmoid",
                    "MT16x16x32",
                    "elementwise",
                )
            else:
                want = (
                    "_shared_swiglu_native8",
                    "MT64x96x32",
                    "PostGSU4",
                    "sigmoid",
                    "_shared_down_native8",
                )
                assert ops[1:4] == prior["stock"][2:5]
        elif mode == "stock":
            want = (
                "swmmacGemmSplitK",
                "silu",
                "swmmacGemmSplitK",
                "sigmoid",
                "swmmacGemmRegular",
                "elementwise",
            )
        else:
            want = ("_shared_sw_fixed_up", "_shared_sw_fixed_down")
        for j, (op, token) in enumerate(zip(ops, want, strict=True)):
            kid, full, grid, wg, scratch = op
            assert token in full, (token, full)
            yield {
                "arch": arch,
                "mode": mode,
                "ordinal": j,
                "graph_launches": 3,
                "kernel_id": kid,
                "kernel": token,
                "grid_x": grid,
                "workgroup_x": wg,
                "scratch": scratch,
            }
    assert prior["native"][0][0] != prior["alternate"][0][0]
    assert prior["native"][1:] == prior["alternate"][1:]
    print(arch, "graph launches", len(api), "kernel dispatches", len(kernels))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    rows = [
        *summarize("gfx1151", APU / "apu_m8_trace_a"),
        *summarize("gfx1201", R9700 / "bfr_trace_sw_b"),
    ]
    write(HERE / "m8_dispatch.csv", rows, args.verify)
