"""Check the GPU dispatch count for each adaptive forward with rocprofv3."""

import csv
import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from adaptive import matmul_fp8
from bench import CASES, HERE, SNAPSHOT, activations, projection
from policy import MIXES, prepare_adaptive


def worker(root):
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    torch.set_num_threads(4)
    labels = []
    for case, (source, n, k) in CASES.items():
        raw, s = projection(source, SNAPSHOT)
        b = raw[:n, :k].contiguous()
        for mix, counts in MIXES.items():
            w = prepare_adaptive(b, counts)
            for m in counts:
                x = activations(m, k, 9481)
                y = matmul_fp8(x, w, s)
                torch.cuda.synchronize()
                if lib.roctxProfilerResume(ctypes.c_uint64(0)):
                    raise RuntimeError("failed to enable profiler")
                matmul_fp8(x, w, s, out=y)
                torch.cuda.synchronize()
                if lib.roctxProfilerPause(ctypes.c_uint64(0)):
                    raise RuntimeError("failed to disable profiler")
                labels.append(
                    {
                        "case": case,
                        "mix": mix,
                        "layout": w.layout,
                        "m": m,
                        "preset": w.schedule(m).name,
                        "dot": w.schedule(m).dot,
                    }
                )
    (root / "labels.json").write_text(json.dumps(labels))


def trace(root):
    subprocess.run(
        [
            "rocprofv3",
            "--selected-regions",
            "-d",
            str(root),
            "-f",
            "csv",
            "--kernel-trace",
            "--",
            sys.executable,
            str(Path(__file__).resolve()),
            str(root),
        ],
        check=True,
    )
    (path,) = root.rglob("*_kernel_trace.csv")
    with path.open() as f:
        kernels = sorted(csv.DictReader(f), key=lambda row: int(row["Dispatch_Id"]))
    labels = json.loads((root / "labels.json").read_text())
    for row, launch in zip(labels, kernels, strict=True):
        expected = "_dot_impl" if row.pop("dot") else "_matmul_fp8"
        assert launch["Kernel_Name"].startswith(expected), launch
        row["kernel"] = launch["Kernel_Name"]
        row["threads"] = int(launch["Workgroup_Size_X"])
    (HERE / "results" / "launches.json").write_text(json.dumps(labels, indent=2) + "\n")
    print(len(labels), "single-dispatch projections passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(Path(sys.argv[1]))
    else:
        with tempfile.TemporaryDirectory() as root:
            trace(Path(root))
