"""Count requests and wave instructions separately from the HIP event timings."""

import argparse
import csv
import ctypes
import gzip
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

from workload import CASES, HERE, MS, RESULTS, digest, work

GROUPS = {
    "l2_read": {f"GL1C_GL2_REQ_READ_{size}B_sum": size for size in (32, 64, 128)},
    "external_read": {f"GL2C_EA_RDREQ_{size}B_sum": size for size in (32, 64, 96, 128)},
    "l2_write": {f"GL1C_GL2_REQ_WRITE_{size}B_sum": size for size in (32, 64)},
    # rocprofv3 WRITE_SIZE counts 32 bytes for every transaction plus another
    # 32 bytes for each 64-byte one. Keep raw counts instead of rounded KiB.
    "external_write": {"GL2C_MC_WRREQ_sum": 32, "GL2C_EA_WRREQ_64B_sum": 32},
}
WAVE_COUNTERS = (
    ("SQ_WAVES_sum", "SQ_INSTS_TEX_LOAD_sum", "SQ_INSTS_VALU_sum"),
    ("SQ_INSTS_LDS_sum", "SQ_INSTS_TEX_STORE_sum", "SQ_WAVE_CYCLES_sum"),
)
SAMPLES = 3
FILES = {
    "kernel": HERE.parent / "adaptive/adaptive.py",
    "tuned": HERE.parent / "adaptive/gfx1151.py",
    "base": HERE.parent / "adaptive/adaptive-repack/solution.py",
    "harness": Path(__file__),
    "models": HERE / "models.json",
}


def worker(root, keys, ms):
    import torch

    import bench as b

    device = b.setup()
    lib = ctypes.CDLL("librocprofiler-sdk-roctx.so")
    labels = []
    modules = {tag: b.load(FILES[tag], tag + "_traffic") for tag in ("base", "tuned")}
    for key in keys:
        raw, scale = b.inputs(key)
        n, k = raw.shape
        for tag, mod in modules.items():
            # The warmup and all counted launches own disjoint weight buffers.
            weights = [mod.prepare_once(raw) for _ in range(1 + SAMPLES)]
            for m in ms:
                xs, storage = b.batch(m, n, k, len(weights), 1577 + m)
                mod.matmul_fp8(xs[0], weights[0], scale, out=storage[0][1:-1])
                torch.cuda.synchronize()
                assert not lib.roctxProfilerResume(ctypes.c_uint64(0))
                for i in range(1, len(weights)):
                    mod.matmul_fp8(xs[i], weights[i], scale, out=storage[i][1:-1])
                torch.cuda.synchronize()
                assert not lib.roctxProfilerPause(ctypes.c_uint64(0))
                labels.append({"key": key, "m": m, "n": n, "k": k, "selector": tag})
    (root / "labels.json").write_text(json.dumps({"device": device, "rows": labels}))


def read_pass(root, metrics):
    (path,) = root.rglob("*_counter_collection.csv")
    launches = {}
    with path.open() as src:
        for r in csv.DictReader(src):
            assert r["Kernel_Name"].startswith(("_dot_impl", "_matmul_fp8"))
            dispatch = launches.setdefault(int(r["Dispatch_Id"]), {})
            assert r["Counter_Name"] in metrics and r["Counter_Name"] not in dispatch
            dispatch[r["Counter_Name"]] = int(float(r["Counter_Value"]))
            for name in ("VGPR_Count", "Scratch_Size", "LDS_Block_Size"):
                dispatch[name] = int(r[name])
    doc = json.loads((root / "labels.json").read_text())
    assert len(launches) == len(doc["rows"]) * SAMPLES
    ordered = iter(launches[i] for i in sorted(launches))
    for row in doc["rows"]:
        group = [next(ordered) for _ in range(SAMPLES)]
        for field in ("VGPR_Count", "Scratch_Size", "LDS_Block_Size"):
            (row[field],) = {x[field] for x in group}
        row["samples"] = {name: [x[name] for x in group] for name in metrics}
    return doc


def collect(keys, ms):
    doc = None
    for metrics in (*GROUPS.values(), *WAVE_COUNTERS):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run(
                [
                    "rocprofv3",
                    "--selected-regions",
                    "-d",
                    temp,
                    "-f",
                    "csv",
                    "--pmc",
                    *metrics,
                    "--",
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    temp,
                    "--cases",
                    *keys,
                    "--ms",
                    *map(str, ms),
                ],
                check=True,
            )
            result = read_pass(Path(temp), metrics)
        if doc is None:
            doc = result
            continue
        assert doc["device"] == result["device"]
        for old, new in zip(doc["rows"], result["rows"], strict=True):
            counts = new.pop("samples")
            assert all(old[field] == value for field, value in new.items())
            old["samples"].update(counts)
    return doc


def summarize(doc):
    assert doc["device"]["arch"].split(":")[0] == "gfx1151"
    for r in doc["rows"]:
        row = {k: v for k, v in r.items() if k != "samples"}
        c = CASES[r["key"]]
        n, k = c["n"], c["k"]
        assert (n, k) == (r["n"], r["k"])
        assert r["selector"] in ("base", "tuned")
        assert all(len(v) == SAMPLES and min(v) >= 0 for v in r["samples"].values())
        for counters in WAVE_COUNTERS:
            for name in counters:
                row[name] = median(r["samples"][name])
        assert row["SQ_WAVES_sum"] > 0
        for level, sizes in GROUPS.items():
            requests = [
                sum(r["samples"][key][j] * size for key, size in sizes.items())
                for j in range(SAMPLES)
            ]
            row[level + "_bytes"] = median(requests)
        size, _ = work(r["m"], n, k, 1 if c["scalar"] else n)
        output = 2 * r["m"] * n
        # The external interface can observe a writeback after the launch.
        # Keep reads and writes separate so it is clear which were counted.
        for level in ("l2", "external"):
            reads = row[level + "_read_bytes"]
            writes = row[level + "_write_bytes"]
            row[level + "_over_weights"] = round(reads / (n * k), 4)
            row[level + "_over_inputs"] = round(reads / (size - output), 4)
            row[level + "_over_output"] = round(writes / output, 4)
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true", help="Launch rocprofv3 passes")
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--cases", nargs="+", choices=sorted(CASES), default=list(CASES))
    p.add_argument("--ms", nargs="+", type=int, default=sorted([*MS, 33]))
    p.add_argument("--output", type=Path, default=RESULTS)
    args = p.parse_args()
    if args.worker:
        worker(args.worker, args.cases, args.ms)
        sys.exit(0)
    path = args.output / "traffic.json.gz"
    sources = {key: digest(src) for key, src in FILES.items()}
    if args.collect:
        data = collect(args.cases, args.ms)
        data["sources"] = sources
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            gzip.compress(json.dumps(data, sort_keys=True).encode(), mtime=0)
        )
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert data["sources"] == sources
    rows = list(summarize(data))
    with (path.parent / "traffic.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
