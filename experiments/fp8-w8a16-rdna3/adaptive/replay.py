"""Validate one fixed pack over each call mix with fresh activation and timing seeds."""

import json
import runpy
from functools import partial
from statistics import median

import torch
from adaptive import matmul_fp8, prepare
from bench import CASES, HERE, ROTATION, activations, capture, measure, weights_for
from policy import MIXES, prepare_adaptive
from standalone import LESSONS, compare

SEEDS = (1417, 3923, 6823)
ORIGINAL = runpy.run_path(str(LESSONS / "w8a16/03-dispatch/solution.py"))["matmul_fp8"]


def measure_paths(weights, counts, paths, seeds):
    n, k = weights[0][0].shape
    # Maintain distinct A and C tensors for every invocation, rotating
    # layers after each M. All calls to a layer reference its original pack.
    work = []
    for m, num in counts.items():
        for _ in range(num):
            for j in range(ROTATION):
                x = activations(m, k, seeds[0] + len(work))
                y = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
                work.append((j, x, y))
    graphs = {
        label: capture(
            [partial(fn, x, ws[j], weights[j][1], out=y) for j, x, y in work]
        )
        for label, (fn, ws) in paths.items()
    }
    for j, x, y in work:
        w, s = weights[j]
        ref = (x.float() @ w.float().T) * s
        for fn, ws in paths.values():
            y.fill_(float("nan"))
            fn(x, ws[j], s, out=y)
            torch.testing.assert_close(y.float(), ref, rtol=0.004, atol=0.0001)
    samples = measure(graphs, replays=1, seeds=seeds)
    us = {
        v: median(t for sample in samples for t in sample[v]) / sum(counts.values())
        for v in paths
    }
    return samples, us


def replay(weights, counts):
    b = weights[0][0]
    n, k = b.shape
    selected = [prepare_adaptive(w, counts) for w, _ in weights]
    layout = selected[0].layout
    paths = {
        "rows": (matmul_fp8, [prepare(w, "rows") for w, _ in weights]),
        "selected": (matmul_fp8, selected),
    }
    if n % 16 == 0 and k % 16 == 0:
        paths["original"] = (ORIGINAL, [w for w, _ in weights])
    samples, us = measure_paths(weights, counts, paths, SEEDS)
    comparisons = {
        v: compare(samples, v, "selected", len(CASES) * len(MIXES) * 2)
        for v in paths
        if v != "selected"
    }
    return {
        "layout": layout,
        "bytes": selected[0].data.nbytes,
        "padded": selected[0].padded,
        "us_per_call": us,
        "comparisons": comparisons,
        "sequence_us": samples,
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    result = {
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "seeds": SEEDS,
        "mixes": MIXES,
        "cases": {},
    }
    for name in CASES:
        weights = weights_for(name)
        result["cases"][name] = {}
        for mix, counts in MIXES.items():
            r = replay(weights, counts)
            result["cases"][name][mix] = r
            print(
                name,
                mix,
                r["layout"],
                {v: round(t, 1) for v, t in r["us_per_call"].items()},
                [
                    (key, round(t["paired_median"], 3), t["win"])
                    for key, t in r["comparisons"].items()
                ],
                flush=True,
            )
        (HERE / "results" / "replay.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
