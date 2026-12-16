"""Replay the catalog timing protocol for M=64 or M=128 with both WMMA implementations."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

import tall_shapes
from catalog import HERE, PROJECTIONS
from hints import VERSIONS, roofs
from panel_results import refresh_catalog
from short import write_csv
from wave_results import archive
from word_shapes import route

NAME = "lds-words-isolated"


def cases(tall):
    for j, (n, k) in enumerate(PROJECTIONS):
        yield j, 128 if tall else 64, n, k
        if tall and tall_shapes.route(1024, n, k) != "control":
            yield j, 1024, n, k


def measure(weights, folder, gpu, tall):
    import benchmark as b
    import torch
    from previous import wmma as previous
    from sweep_layer import measure as run
    from vllm.model_executor.kernels.linear.nvfp4.rdna4 import wmma

    folder.mkdir(parents=True, exist_ok=True)
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    current = wmma.packed_wmma
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (folder / f"isolated-{gpu}.jsonl").open("w") as output,
    ):
        for j, m, n, k in cases(tall):
            seed = 494683 + j
            torch.manual_seed(seed)
            layers, cols, ref = b.prepare(kernel, weights, n, k)
            reverse = bool((gpu + j) % 2)
            pair = {"reverse": reverse, "gpu": gpu}
            try:
                for new in (reverse, not reverse):
                    wmma.packed_wmma = current if new else previous.packed_wmma
                    row = run(kernel, layers, cols, ref, seed + 100 * m, m, n, k)
                    pair["after" if new else "previous"] = row
            finally:
                wmma.packed_wmma = current
            print(json.dumps(pair), file=output, flush=True)
            del layers, cols, ref
            torch.cuda.empty_cache()


def report(folders, tall):
    name = "tall-words-isolated" if tall else NAME
    grid = list(cases(tall))
    classify = tall_shapes.route if tall else route
    if folders:
        data = {
            version: [
                json.loads(line)
                for gpu in (0, 1)
                for line in (folder / f"isolated-{gpu}.jsonl").read_text().splitlines()
            ]
            for version, folder in zip(VERSIONS, folders)
        }
    else:
        data = archive(name)
    devices = archive("initial")["devices"]
    rows = []
    projections = []
    for version in VERSIONS:
        assert len(data[version]) == 2 * len(grid)
        by_shape = {key[1:]: [] for key in grid}
        for idx, p in enumerate(data[version]):
            gpu, i = divmod(idx, len(grid))
            j, m, n, k = grid[i]
            assert gpu == p["gpu"] and p["reverse"] == bool((gpu + j) % 2)
            row = {
                "flydsl": version,
                "projection": PROJECTIONS[n, k],
                "m": m,
                "n": n,
                "k": k,
                "gpu": gpu,
                "route": classify(m, n, k),
            }
            ideal, fused = roofs(m, n, k, devices[str(gpu)])
            for key in ("previous", "after"):
                v = p[key]
                assert (v["m"], v["n"], v["k"], v["seed"]) == (
                    m,
                    n,
                    k,
                    494683 + j + 100 * m,
                )
                assert (
                    v["rotation"] % 2 == 0
                    and v["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
                )
                assert (
                    len(v["times"]) == 13
                    and min(v["times"]) > 0
                    and 0 <= v["relative_l2"] < 0.005
                )
                us = median(v["times"])
                row[key + "_us"] = us
                row[key + "_ideal_pct"] = 100 * ideal / us
                row[key + "_fused_pct"] = 100 * fused / us
            assert all(
                p["previous"][field] == p["after"][field]
                for field in ("schedule", "activation", "rotation", "overlap")
            )
            row["change_pct"] = 100 * (row["after_us"] / row["previous_us"] - 1)
            row["relative_l2"] = p["after"]["relative_l2"]
            rows.append(row)
            by_shape[m, n, k].append(row)
        # Combine both cards for each shape, including unchanged controls.
        for (m, n, k), pair in by_shape.items():
            assert len(pair) == 2
            values = {
                key: median(r[key] for r in pair)
                for key in ("after_us", "after_ideal_pct", "after_fused_pct")
            }
            for tag in ("ideal", "fused"):
                values["us_to_85_" + tag] = median(
                    max(0, r["after_us"] * (1 - r["after_" + tag + "_pct"] / 85))
                    for r in pair
                )
            projections.append(
                {
                    "flydsl": version,
                    "m": m,
                    "n": n,
                    "k": k,
                    "relative_l2": max(r["relative_l2"] for r in pair),
                    "path": "model",
                    **values,
                }
            )
    if folders:
        (HERE / f"gfx1201-vllm-{name}.json.gz").write_bytes(
            gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
        )
    write_csv(name, "", rows)
    refresh_catalog(
        projections,
        devices,
        name=name,
        previous="lds-words-isolated" if tall else "dot-stream",
        changed={key[1:] for key in grid},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--index", type=int, choices=(0, 1))
    parser.add_argument("--data", type=Path, nargs=2, metavar=("DIR041", "DIR055"))
    parser.add_argument(
        "--rows-128",
        action="store_true",
        help="Check M=128 and affected M=1024 projections.",
    )
    args = parser.parse_args()
    if args.index is None:
        report(args.data, args.rows_128)
    elif args.weights and args.output and not args.data:
        measure(args.weights, args.output, args.index, args.rows_128)
    else:
        parser.error("use --weights and --output with --index")
