"""Measure actual gfx11 dispatch counters, with packing outside the ROCTx region."""

import argparse
import csv
import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

import torch
from fused import matmul_fp8
from prepare import repack
from recode import VARIANTS, build, prepare
from standalone import SNAPSHOT, activations, projection

M_VALUES = (1, 8, 16, 32, 64, 128, 256, 512, 1024)
ONE_BYTE = (*VARIANTS, "bridge", "raw_128_64", "bridge_128_64", "exact_128_64")
NAMES = (*ONE_BYTE, "panels", "planes")
REPEATS = 3
GROUPS = {
    "alu": [
        "SQ_WAVES_sum",
        "SQ_INSTS_VALU_sum",
        "SQ_INSTS_SALU_sum",
        "SQ_WAIT_INST_LDS_sum",
    ],
    "memory": [
        "SQ_INSTS_LDS_sum",
        "SQ_INSTS_TEX_LOAD_sum",
        "SQ_INSTS_TEX_STORE_sum",
        "SQ_INSTS_ALL_sum",
    ],
    "external": [f"GL2C_EA_RDREQ_{size}B_sum" for size in (32, 64, 96, 128)],
}


def worker(root):
    torch.set_num_threads(4)
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    b, s = projection("qkv", SNAPSHOT)
    n, k = b.shape
    cases = {v: (build(v, root), *prepare(v, b, s)) for v in ONE_BYTE}
    for v in ("panels", "planes"):
        cases[v] = (matmul_fp8, repack(b, v), s)
    for m in M_VALUES:
        x = activations(m, k, 619)
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        ref = cases["raw"][0](x, b, s)
        for fn, p, scale in cases.values():
            torch.testing.assert_close(fn(x, p, scale, out=out), ref, rtol=0, atol=0)
        torch.cuda.synchronize()
        if lib.roctxProfilerResume(ctypes.c_uint64(0)):
            raise RuntimeError("ROCTx resume failed")
        for fn, p, scale in cases.values():
            for _ in range(REPEATS):
                fn(x, p, scale, out=out)
        torch.cuda.synchronize()
        if lib.roctxProfilerPause(ctypes.c_uint64(0)):
            raise RuntimeError("ROCTx pause failed")
        print("profiled", m, flush=True)


def collect(directory, group, metrics):
    root = directory / group
    root.mkdir()
    subprocess.run(
        [
            "rocprofv3",
            "--selected-regions",
            "-d",
            str(root),
            "-f",
            "csv",
            "--pmc",
            *metrics,
            "--",
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str(root),
        ],
        check=True,
    )
    (path,) = root.rglob("*_counter_collection.csv")
    dispatches = {}
    with path.open() as f:
        for rec in csv.DictReader(f):
            d = dispatches.setdefault(int(rec["Dispatch_Id"]), {})
            d.update(
                {
                    key: int(rec[key])
                    for key in (
                        "Grid_Size",
                        "Workgroup_Size",
                        "VGPR_Count",
                        "Scratch_Size",
                        "LDS_Block_Size",
                    )
                }
            )
            d["kernel"] = rec["Kernel_Name"]
            d[rec["Counter_Name"]] = int(float(rec["Counter_Value"]))
    assert len(dispatches) == len(M_VALUES) * len(NAMES) * REPEATS
    ordered = iter(dispatches[i] for i in sorted(dispatches))
    for m in M_VALUES:
        for name in NAMES:
            rows = [next(ordered) for _ in range(REPEATS)]
            prefix = "_dot_impl" if m <= 8 else "_matmul_fp8"
            assert all(r["kernel"].startswith(prefix) for r in rows)
            meta = {k: v for k, v in rows[0].items() if k not in metrics}
            assert all(all(r[k] == v for k, v in meta.items()) for r in rows)
            yield m, name, meta, {key: [r[key] for r in rows] for key in metrics}


def profile(directory):
    results = {m: {name: {} for name in NAMES} for m in M_VALUES}
    for group, metrics in GROUPS.items():
        for m, name, meta, counters in collect(directory, group, metrics):
            row = results[m][name]
            if row:
                assert all(row[k] == v for k, v in meta.items())
            row.update(meta)
            row.update(counters)
    for m, variants in results.items():
        for name, row in variants.items():
            waves = median(row["SQ_WAVES_sum"])
            assert waves == row["Grid_Size"] // 32
            row["valu_per_wave"] = median(row["SQ_INSTS_VALU_sum"]) / waves
            row["external_read_mib"] = (
                median(
                    sum(
                        size * row[f"GL2C_EA_RDREQ_{size}B_sum"][i]
                        for size in (32, 64, 96, 128)
                    )
                    for i in range(REPEATS)
                )
                / 2**20
            )
            print(
                m,
                name,
                round(row["valu_per_wave"]),
                row["VGPR_Count"],
                row["Scratch_Size"],
                round(row["external_read_mib"], 1),
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        with tempfile.TemporaryDirectory() as root:
            data = profile(Path(root))
        Path(__file__).with_name("counters.json").write_text(
            json.dumps(data, indent=2) + "\n"
        )
