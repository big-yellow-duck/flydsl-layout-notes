"""Compare the two lesson 05 schedules in isolated screens and paired warm replays."""

import argparse
import hashlib
import json
import random
import runpy
from functools import partial
from pathlib import Path
from statistics import median

import torch
from benchmark_qwen38_vllm import QUANTIZED, activation, inputs, reference_for
from pruned_paired_build import load_lesson


def timed_replays(graph, replays, gemms):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (replays * gemms)


def check_seed(row, weights, expected_for, lesson, bench, seed):
    m, n, k = row["shape"]
    a = activation(m, k, seed).cuda()
    expected = expected_for(a)
    storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
    out = storage[:-16].view(m, n)
    names = ["05_tuned", "05_transfer"]
    rng = random.Random(seed)
    rng.shuffle(names)

    def capture(name, gemms):
        config = lesson["Config"](**row["configs"][name])
        return bench["capture"](
            partial(
                lesson["matmul_mxfp4_paired_k"], a, weights, out=out, config=config
            ),
            partial(weights.packed.bitwise_xor_, 0x88),
            out,
            storage[-16:],
            expected,
            gemms,
        )

    # The original screen timed one candidate at a time after one warm-up.
    short = {}
    for name in names:
        graph = capture(name, 2)
        graph.replay()
        torch.cuda.synchronize()
        short[name] = [timed_replays(graph, 3, 2) for _ in range(3)]

    graphs = {name: capture(name, 4) for name in reversed(names)}
    for _ in range(4):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    # Both schedules occupy every timing position equally, even within a seed.
    orders = [names, names[::-1]] * 4
    rng.shuffle(orders)
    rounds = []
    for pair in orders:
        order = pair + pair[::-1]
        times = [timed_replays(graphs[name], 6, 4) for name in order]
        rounds.append({"order": order, "us": times})
    ratios = []
    for r in rounds:
        by_name = {
            name: median(
                t for tag, t in zip(r["order"], r["us"], strict=True) if tag == name
            )
            for name in names
        }
        ratios.append(100 * (by_name["05_transfer"] / by_name["05_tuned"] - 1))
    return {
        "seed": seed,
        "screen_order": names,
        "screen_us": short,
        "warm_rounds": rounds,
        "screen_change_pct": 100
        * (median(short["05_transfer"]) / median(short["05_tuned"]) - 1),
        "warm_change_pct": median(ratios),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    transfer = json.loads(args.transfer.read_bytes())
    lesson = load_lesson(5)
    assert (
        hashlib.sha256(Path(lesson["__file__"]).read_bytes()).hexdigest()
        == transfer["source_sha256"]["5"]
    )
    assert (
        json.loads((args.weights / "manifest.json").read_bytes())["revision"]
        == transfer["checkpoint"]
    )
    assert torch.cuda.get_device_properties(0).gcnArchName == transfer["arch"]
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    rows = []
    for row in transfer["rows"]:
        projection = row["projection"]
        m, n, k = row["shape"]
        if (projection, m) not in {
            ("mlp_down", 1),
            ("mlp_down", 16),
            ("mlp_gate_up", 16),
        }:
            continue
        packed, scales, dense = inputs(args.weights, projection, n, k)
        weights = lesson["prepare_paired_k_weights"](
            packed, scales, pack_channels=row["pack_channels_05"]
        )
        expected_for = reference_for(dense.float())
        samples = []
        for seed in range(3501, 3513):
            samples.append(check_seed(row, weights, expected_for, lesson, bench, seed))
            lesson["_workspace_for"].cache_clear()
        rows.append(
            {"projection": projection, "shape": row["shape"], "samples": samples}
        )
        print(
            projection,
            m,
            *(
                median(s[key] for s in samples)
                for key in ("screen_change_pct", "warm_change_pct")
            ),
            flush=True,
        )
    report = {
        "transfer_sha256": hashlib.sha256(args.transfer.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "rows": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
