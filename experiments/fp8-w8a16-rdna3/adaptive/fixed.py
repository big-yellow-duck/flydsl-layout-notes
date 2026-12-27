"""Compare one fixed panel across layers with the frozen N,K rule."""

import argparse
import json
import runpy
from statistics import geometric_mean

import torch
from once import (
    ADDITIONAL,
    ADDITIONAL_M,
    ALL_M,
    CANDIDATE,
    PROTOCOL_WEIGHTS,
    RESULTS,
    ROTATION,
    SNAPSHOT,
    compare,
    evaluate,
    matmul_fp8,
    pack_once,
    projection,
)

EXTRA = {**ADDITIONAL, "tail": ("out", 5100)}
FIXED = ("8x512", "16x512", "32x512", "panel")
SEEDS = (3593, 6569, 9433)
TESTS = (
    2
    * len(FIXED)
    * (len(PROTOCOL_WEIGHTS) * len(ALL_M) + len(EXTRA) * len(ADDITIONAL_M))
)
DIR = RESULTS / "fixed"


def benchmark(key, solution):
    source, width = EXTRA.get(key, (key, None))
    weights = []
    for i in range(ROTATION):
        b, s = projection(source, SNAPSHOT, i)
        weights.append((b[:, :width].contiguous(), s))
    n, k = weights[0][0].shape
    r, w = solution["select_panel"](n, k)
    chosen = "small" if (r, w) == (16, 16) else f"{r}x{w}"
    paths = {
        v: (matmul_fp8, [pack_once(b, v) for b, _ in weights])
        for v in dict.fromkeys((*FIXED, chosen))
    }
    # Equal packs reuse the same samples. Check the experimental reader's
    # storage and launch against the standalone solution before capture.
    sizes = ADDITIONAL_M if key in EXTRA else ALL_M
    for (b, _), packed in zip(weights, paths[chosen][1], strict=True):
        actual = solution["prepare_once"](b)
        assert torch.equal(actual.data, packed.data)
        assert all(
            {
                **vars(actual.schedule(m)),
                "decode_order": "even",
                "wave_groups_n": 1,
                "operand_path": "shared",
                "prefetch": "none",
                "grid_split": False,
                "left_cache_modifier": 0,
                "right_cache_modifier": 0,
                "tail_width": 1,
                "k_unroll": 1,
            }
            == vars(packed.schedule(m))
            for m in sizes
        )
    record = {
        "device": torch.cuda.get_device_name(),
        "shape": [n, k],
        "selected": chosen,
        "padded": {v: ws[0].padded for v, (_, ws) in paths.items()},
        "seeds": SEEDS,
        "tests": TESTS,
        "rotation": ROTATION,
        "cases": {},
    }
    for m in sizes:
        row = evaluate(weights, paths, m, True, seeds=SEEDS)
        samples = row["samples_us"]
        row["adaptive_over_fixed"] = {
            v: compare(samples, v, chosen, TESTS) for v in FIXED
        }
        row["fixed_over_adaptive"] = {
            v: compare(samples, chosen, v, TESTS) for v in FIXED
        }
        record["cases"][m] = row
        print(
            key,
            m,
            chosen,
            {
                v: round(row["fixed_over_adaptive"][v]["paired_median"], 3)
                for v in FIXED
            },
            flush=True,
        )
    (DIR / f"{key}.json").write_text(json.dumps(record, indent=2) + "\n")


def summary(keys):
    """A ratio above one favors the fixed panel."""
    rows = [
        row
        for key in keys
        for row in json.loads((DIR / f"{key}.json").read_text())["cases"].values()
    ]
    for v in FIXED:
        ratios = [row["fixed_over_adaptive"][v]["paired_median"] for row in rows]
        print(
            v,
            len(rows),
            "fixed speedup",
            round(geometric_mean(ratios), 4),
            "range",
            round(min(ratios), 4),
            round(max(ratios), 4),
            "wins",
            sum(row["fixed_over_adaptive"][v]["win"] for row in rows),
            "losses",
            sum(row["adaptive_over_fixed"][v]["win"] for row in rows),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        action="store_true",
        help="Summarize saved measurements without launching any kernels",
    )
    args = parser.parse_args()
    if not args.report:
        torch.set_num_threads(4)
        torch.cuda.set_stream(torch.cuda.Stream())
        DIR.mkdir(exist_ok=True, parents=True)
        solution = runpy.run_path(str(CANDIDATE))
        for key in (*PROTOCOL_WEIGHTS, *EXTRA):
            benchmark(key, solution)
    for keys in (PROTOCOL_WEIGHTS, EXTRA):
        summary(keys)
