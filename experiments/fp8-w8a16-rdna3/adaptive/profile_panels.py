"""Measure read requests for the same fused kernels, separately from timing."""

import csv
import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from adaptive import matmul_fp8, prepare
from bench import SNAPSHOT, activations, projection
from panel_sweep import RESULTS

GROUPS = (
    [f"GL1C_GL2_REQ_READ_{size}B_sum" for size in (32, 64, 128)],
    [f"GL2C_EA_RDREQ_{size}B_sum" for size in (32, 64, 96, 128)],
    ["SQ_INSTS_TEX_LOAD_sum", "SQ_INSTS_VALU_sum", "SQ_WAVES_sum"],
)
LAYOUTS = (
    "rows",
    "panel",
    "32x32",
    "32x64",
    "32x128",
    "32x256",
    "32x512",
    "64x64",
    "64x512",
)


def worker(root):
    torch.set_num_threads(4)
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    labels = []
    for source in ("out", "qkv"):
        b, s = projection(source, SNAPSHOT)
        weights = {v: prepare(b, v) for v in LAYOUTS}
        for m in (1, 8, 32, 64, 256):
            x = activations(m, b.shape[1], 9481)
            ref = matmul_fp8(x, weights["rows"], s)
            y = torch.empty_like(ref)
            for v, w in weights.items():
                matmul_fp8(x, w, s, out=y)
                torch.testing.assert_close(y, ref, rtol=0, atol=0)
                torch.cuda.synchronize()
                if lib.roctxProfilerResume(ctypes.c_uint64(0)):
                    raise RuntimeError("failed to enable profiler")
                for _ in range(3):
                    matmul_fp8(x, w, s, out=y)
                torch.cuda.synchronize()
                if lib.roctxProfilerPause(ctypes.c_uint64(0)):
                    raise RuntimeError("failed to disable profiler")
                config = w.schedule(m)
                labels.append(
                    {
                        "source": source,
                        "m": m,
                        "layout": v,
                        "preset": config.name,
                        "stage": config.stage_k,
                    }
                )
    (root / "labels.json").write_text(json.dumps(labels))


def counters(root, metrics, *, worker_script=__file__):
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
            str(Path(worker_script).resolve()),
            str(root),
        ],
        check=True,
    )
    (path,) = root.rglob("*_counter_collection.csv")
    launches = {}
    with path.open() as f:
        for rec in csv.DictReader(f):
            dispatch = launches.setdefault(int(rec["Dispatch_Id"]), {})
            dispatch[rec["Counter_Name"]] = int(float(rec["Counter_Value"]))
            dispatch["kernel"] = rec["Kernel_Name"]
            dispatch["vgpr"] = int(rec["VGPR_Count"])
            dispatch["scratch"] = int(rec["Scratch_Size"])
            dispatch["lds_bytes"] = int(rec["LDS_Block_Size"])
    labels = json.loads((root / "labels.json").read_text())
    assert len(launches) == len(labels) * 3
    samples = iter(launches[i] for i in sorted(launches))
    for row in labels:
        group = [next(samples) for _ in range(3)]
        for entry in group:
            assert entry["kernel"].startswith(
                "_dot_impl" if row["stage"] == 512 else "_matmul_fp8"
            )
        row["vgpr"] = group[0]["vgpr"]
        row["scratch"] = group[0]["scratch"]
        row["lds_bytes"] = group[0]["lds_bytes"]
        row["samples"] = {
            metric: [entry[metric] for entry in group] for metric in metrics
        }
    return labels


def collect(groups, worker_script):
    records = []
    for metrics in groups:
        with tempfile.TemporaryDirectory() as root:
            data = counters(Path(root), metrics, worker_script=worker_script)
        if not records:
            records = data
        else:
            for row, new in zip(records, data, strict=True):
                values = new.pop("samples")
                assert all(row[key] == value for key, value in new.items())
                row["samples"].update(values)
    return records


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(Path(sys.argv[1]))
    else:
        RESULTS.mkdir(exist_ok=True, parents=True)
        records = collect(GROUPS, __file__)
        (RESULTS / "counters.json").write_text(json.dumps(records, indent=2) + "\n")
