"""Recheck the measured shortlist on gfx1151. All search stays offline."""

import argparse
import gzip
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import torch

import bench as b
from workload import CASES, RESULTS, plan_digest, roof

sys.path.insert(0, str(b.HERE.parent / "adaptive"))
import adaptive as kernel


def fixed(weight, tile):
    class Trial(kernel.Prepared):
        def schedule(self, m):
            return tile

    return Trial(weight.data, weight.n, weight.k, weight.layout)


def validate(cases, tiles):
    """Reject incompatible workgroups before handing them to the JIT."""
    for row in cases:
        c = CASES[row["key"]]
        n, k, layout = c["n"], c["k"], row["panel"]
        if kernel.ALL_LAYOUTS[layout].shape(n, k) != (n, k):
            raise ValueError("this selector requires unpadded panels")
        for i in row["tiles"]:
            kernel._check_schedule(tiles[i], layout, row["m"], k, n, k)


def warmup(cases, tiles, rank, workers):
    """Compile with sample tensors, sharing the FlyDSL cache across processes."""
    tasks = {}
    for row in cases:
        c = CASES[row["key"]]
        for i in row["tiles"]:
            tile = tiles[i]
            tasks[c["n"], c["k"], c["scalar"], row["panel"], tile] = None
    assert os.environ.get("COMPILE_ONLY") == "1"
    stream = kernel.fx.Stream(torch.cuda.current_stream())
    for i, (n, k, scalar, panel, t) in enumerate(tasks):
        if i % workers != rank:
            continue
        r, d = map(int, panel.split("x"))
        a = torch.empty(t.block_m, k, dtype=torch.bfloat16, device="cuda")
        packed = torch.empty((n // r, k // d, r, d), dtype=torch.uint8, device="cuda")
        scales = torch.empty(1 if scalar else n, dtype=torch.float32, device="cuda")
        out = torch.empty(t.block_m, n, dtype=torch.bfloat16, device="cuda")
        if rank == 0 and i // workers % 10 == 0:
            print(f"Compiling {i + 1}/{len(tasks)}", flush=True)
        kernel._compile_tile(
            a,
            packed,
            scales,
            out,
            stream,
            t,
            rotated=False,
            workspace=(kernel.fx.Empty(), kernel.fx.Empty()),
        )


def sample_path(root, row, seed):
    return root / f"{row['key']}.{row['m']}.{row['panel']}.{seed}.json"


def time_shape(key, rows, tiles, args, seed):
    raw, scales = b.inputs(key)
    n, k = raw.shape
    count = max(2, math.ceil(96 * 2**20 / (n * k)))
    ss = [scales.clone() for _ in range(count)]
    prepared = {}
    for row in rows:
        m = row["m"]
        panel = row["panel"]
        path = sample_path(args.output, row, seed)
        if path.exists():
            continue
        if panel not in prepared:
            prepared[panel] = [kernel.prepare(raw, panel) for _ in ss]
            assert all(w.data.nbytes == n * k for w in prepared[panel])
        weights = prepared[panel]
        xs, storage = b.batch(m, n, k, count, seed + m)
        ideal = roof(m, n, k, scales.numel())
        ids = sorted(row["tiles"])
        random.Random(f"{seed}/{key}/{m}").shuffle(ids)
        graphs = {
            i: b.capture(kernel, [fixed(w, tiles[i]) for w in weights], ss, xs, storage)
            for i in ids
        }
        # Sample five rows for screening. The independent benchmark checks
        # every row on one complete rotation of the chosen schedule.
        errors = b.check(graphs, xs, storage, raw, scales, False)
        repeats = max(1, math.ceil(1250 / (count * ideal)))
        telemetry = []
        samples = b.measure(graphs, args.rounds, repeats, count, seed + m, telemetry)
        record = {
            "key": key,
            "m": m,
            "panel": panel,
            "tiles": sorted(ids),
            "roof_us": ideal,
            "count": count,
            "repeats": repeats,
            "telemetry": telemetry,
            "errors": errors,
            "samples_us": samples,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record) + "\n")
        tmp.replace(path)
        pct = max(100 * ideal / median(times) for times in samples.values())
        print(seed, key, m, panel, len(ids), f"{pct:.1f}%", flush=True)
        del graphs, storage, xs


def combine(args, row):
    """Store samples in seed order and keep the largest sampled error."""
    records = [
        json.loads(sample_path(args.output, row, seed).read_text())
        for seed in args.seeds
    ]
    first, *rest = records
    for record in rest:
        for field in ("key", "m", "panel", "tiles", "roof_us", "count", "repeats"):
            assert first[field] == record[field]
        first["telemetry"].extend(record["telemetry"])
        for name, samples in record["samples_us"].items():
            first["samples_us"][name].extend(samples)
            first["errors"][name] = max(first["errors"][name], record["errors"][name])
    return first


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "output",
        type=Path,
        help="Directory for this run and its candidates.json.gz archive",
    )
    p.add_argument("--plan", type=Path, default=RESULTS / "candidates.json.gz")
    p.add_argument("--cases", nargs="+", choices=sorted(CASES), default=list(CASES))
    p.add_argument("--ms", type=int, nargs="+")
    p.add_argument("--rounds", type=int, default=9)
    p.add_argument("--seeds", type=int, nargs="+", default=[3517, 6037, 7753])
    p.add_argument(
        "--jobs", type=int, default=0, help="Parallel compilation workers before timing"
    )
    p.add_argument("--warm", nargs=2, type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    doc = json.loads(gzip.decompress(args.plan.read_bytes()))
    tiles = [kernel.Config(**t) for t in doc["tiles"]]
    cases = [
        r
        for r in doc["cases"]
        if r["key"] in args.cases and (not args.ms or r["m"] in args.ms)
    ]
    assert cases and args.rounds >= 3
    assert len(set(args.seeds)) == len(args.seeds)
    validate(cases, tiles)
    if args.jobs and not args.warm:

        def run(rank):
            subprocess.run(
                [sys.executable, *sys.argv, "--warm", str(rank), str(args.jobs)],
                check=True,
                env=dict(
                    os.environ, ARCH="gfx1151", COMPILE_ONLY="1", OMP_NUM_THREADS="1"
                ),
            )

        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, range(args.jobs)))
    device = b.setup()
    if args.warm:
        warmup(cases, tiles, *args.warm)
        return
    meta = {
        "device": device,
        "seeds": args.seeds,
        "rounds": args.rounds,
        "plan": plan_digest(doc["tiles"], cases),
        "kernel": b.digest(Path(kernel.__file__)),
        "harness": b.digest(Path(b.__file__)),
        "workload": b.digest(b.HERE / "workload.py"),
        "models": b.digest(b.HERE / "models.json"),
        "hashes": b.digest(b.HERE / "hashes.json"),
        "calibration": b.digest(RESULTS / "calibration.json"),
        "screen": b.digest(Path(__file__)),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "meta.json"
    if path.exists():
        assert json.loads(path.read_text()) == meta
    path.write_text(json.dumps(meta, indent=2) + "\n")
    for seed in args.seeds:
        rng = random.Random(seed)
        keys = args.cases.copy()
        rng.shuffle(keys)
        for key in keys:
            rows = [r for r in cases if r["key"] == key]
            if rows:
                rng.shuffle(rows)
                time_shape(key, rows, tiles, args, seed)
    records = [combine(args, r) for r in cases]
    archive = {"meta": meta, "tiles": doc["tiles"], "cases": records}
    payload = json.dumps(archive, separators=(",", ":"), sort_keys=True).encode()
    (args.output / "candidates.json.gz").write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    main()
