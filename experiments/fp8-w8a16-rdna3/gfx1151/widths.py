"""Hold M and K fixed. Isolate how the number of column tiles affects latency."""

import argparse
import gzip
import json
import math
import random
from pathlib import Path
from statistics import median

from workload import HERE, RESULTS, digest, roof

WIDTHS = (
    2560,
    2624,
    2816,
    2880,
    2944,
    3776,
    3840,
    3904,
    4096,
    4224,
    4800,
    4864,
    5120,
    5184,
)
SEEDS = (2093, 4147, 6373)
M, K = 96, 4096


def run(raw, scales, n, seed, tiles):
    from dataclasses import replace

    import bench
    from tune import fixed, kernel

    # 20 blocks cover 1280 columns at width 64. Split the last few
    # strips across three groups with identical arithmetic and cache policy.
    remainder = n % (20 * 64)
    boundary = n - remainder if 0 < remainder <= 384 else 0
    if boundary:
        tiles = dict(
            tiles,
            edge=replace(
                tiles["64c7"],
                edge_start=boundary,
                edge_m=32,
                edge_n=64,
            ),
        )
    count = math.ceil(96 * 2**20 / (n * K))
    x, buffers = bench.batch(M, n, K, count, seed)
    packed = [kernel.prepare(raw[:n], "64x32") for _ in x]
    ss = [scales[:n].clone() for _ in x]
    graphs = {
        tag: bench.capture(kernel, [fixed(w, tile) for w in packed], ss, x, buffers)
        for tag, tile in tiles.items()
    }
    errors = bench.check(graphs, x, buffers, raw[:n], scales[:n])
    repeats = math.ceil(1250 / (count * roof(M, n, K, n)))
    return {
        "n": n,
        "seed": seed,
        "count": count,
        "edge_start": boundary,
        "repeats": repeats,
        "errors": errors,
        "samples_us": bench.measure(graphs, 11, repeats, count, seed + n),
    }


def collect():
    from dataclasses import asdict

    import bench
    import tune

    device = bench.setup()
    import gfx1151  # Import after tune sets the path to the adaptive kernel.

    assert gfx1151.kernel is tune.kernel
    raw, scales = bench.inputs("q35.gate_up")
    assert raw.shape[1] == K and len(raw) == scales.numel() >= max(WIDTHS)
    tiles = {}
    for cache in (0, 7):
        tiles[f"48c{cache}"] = gfx1151._wmma(
            M,
            48,
            64,
            6,
            1,
            stages=2,
            prefetch="b",
            order="mid",
            unroll=2,
            operand_path="a_registers",
            weight_cache=cache,
        )
        tiles[f"64c{cache}"] = gfx1151._wmma(
            M, 64, 64, 2, 2, prefetch="both", order="mid", weight_cache=cache
        )
    records = []
    for seed in SEEDS:
        order = list(WIDTHS)
        random.Random(seed).shuffle(order)
        for n in order:
            records.append(run(raw, scales, n, seed, tiles))
    return {
        "device": device,
        "tiles": {tag: asdict(tile) for tag, tile in tiles.items()},
        "records": records,
    }


def report(data):
    tags = sorted(data["tiles"])
    print("N groups48 groups64", *tags, "edge")
    for n in WIDTHS:
        rows = [r for r in data["records"] if r["n"] == n]
        assert sorted(r["seed"] for r in rows) == list(SEEDS)
        extras = ["edge"] if rows[0]["edge_start"] else []
        for r in rows:
            assert max(r["errors"].values()) <= 1
            assert r["edge_start"] == rows[0]["edge_start"]
            assert set(r["samples_us"]) == set(tags + extras)
            assert all(len(r["samples_us"][t]) == 11 for t in tags + extras)
        scores = [
            100 * roof(M, n, K, n) / median(median(r["samples_us"][tag]) for r in rows)
            for tag in tags + extras
        ]
        print(n, math.ceil(n / 48), math.ceil(n / 64), *(f"{s:.2f}" for s in scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--output", type=Path, default=RESULTS / "widths.json.gz")
    args = parser.parse_args()
    path = args.output
    sources = {
        name: digest(HERE / name)
        for name in (
            "widths.py",
            "bench.py",
            "tune.py",
            "workload.py",
            "hashes.json",
            "../adaptive/adaptive.py",
            "../adaptive/gfx1151.py",
        )
    }
    if args.collect:
        doc = {**collect(), "sources": sources}
        path.write_bytes(
            gzip.compress(json.dumps(doc, sort_keys=True).encode(), mtime=0)
        )
    doc = json.loads(gzip.decompress(path.read_bytes()))
    assert doc["sources"] == sources
    report(doc)
