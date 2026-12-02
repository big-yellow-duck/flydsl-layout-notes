"""Replay a recorded paired-K, early-decode, or GEMV timing round on the down projection."""

import argparse
import hashlib
import json
import random
import runpy
import subprocess
import tempfile
from functools import partial
from pathlib import Path
from statistics import median

import torch
from benchmark_qwen38_vllm import QUANTIZED, activation, inputs, reference_for

REPORT = (
    Path(__file__).with_name("results")
    / "channel-packed-k-pairs-decode-gemv-gfx1151.json"
)
LESSON = Path(__file__).with_name("channel_packed_baseline.py")


def load_candidate(name, directory, report):
    path = directory / f"{name}.py"
    if name == "gemv":
        path.write_text(report["gemv_source"])
    else:
        path.write_bytes(LESSON.read_bytes())
        subprocess.run(
            ["git", "apply", "--no-index", "-p0", "-"],
            cwd=directory,
            input=report["variant_diffs"][name],
            text=True,
            check=True,
        )
    return runpy.run_path(str(path))


def main():
    report = json.loads(REPORT.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", required=True, choices=report["benchmarks"])
    parser.add_argument(
        "--weights", required=True, type=Path, help="Layer-zero Quark weight dumps"
    )
    args = parser.parse_args()
    if hashlib.sha256(LESSON.read_bytes()).hexdigest() != report["lesson_sha256"]:
        raise ValueError(
            f"The recorded patches target lesson commit {report['lesson_commit']}"
        )
    torch.set_num_threads(4)
    rows = report["benchmarks"][args.round]["rows"]
    n, k = rows[0]["n"], rows[0]["k"]
    packed, scales, dense = inputs(args.weights, "mlp_down", n, k)
    reference = reference_for(dense.float())
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    lesson = runpy.run_path(str(LESSON))
    weights = lesson["prepare_channel_packed_weights"](packed, scales)
    variants = {name for row in rows for name in row["paired_delta_percent_by_seed"]}
    prepared_by_name = dict.fromkeys(variants | {"baseline"}, weights)
    for group_channels, names in (
        (64, {"pair32", "pair64", "pairshared"}),
        (128, {"pairnative"}),
    ):
        selected = variants & names
        if selected:
            k_lanes = 4 if group_channels == 64 else 8
            byte_axes = weights.packed.view(
                k // 32,
                32 // (2 * k_lanes),
                2,
                k_lanes,
                n // group_channels,
                group_channels // 8,
                4,
            )
            pair_bytes = byte_axes.permute(0, 4, 1, 3, 5, 2, 6).contiguous()
            assert torch.equal(pair_bytes.permute(0, 2, 5, 3, 1, 4, 6), byte_axes)
            paired = lesson["ChannelPackedWeights"](
                pair_bytes.view(k, n // 2), weights.scales, n
            )
            prepared_by_name.update(dict.fromkeys(selected, paired))
    batches, replays = (11, 24) if args.round.startswith("long-") else (7, 6)
    with tempfile.TemporaryDirectory() as directory:
        mods = {
            name: load_candidate(name, Path(directory), report) for name in variants
        }
        mods["baseline"] = lesson
        for row in rows:
            m = row["m"]
            names = ["baseline", *row["paired_delta_percent_by_seed"]]
            per_seed = {name: [] for name in names[1:]}
            for recorded in row["samples"]:
                seed = recorded["seed"]
                a = activation(m, k, seed).cuda()
                expected = reference(a)
                storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
                out = storage[:-16].view(m, n)
                order = names.copy()
                random.Random(seed).shuffle(order)
                graphs = {}
                for name in order:
                    mod = mods[name]
                    if name == "gemv":
                        callback = partial(mod["gemv"], a, packed, scales, out)
                        buffer = packed
                    else:
                        prepared = prepared_by_name[name]
                        callback = partial(
                            mod["matmul_mxfp4_channel_packed"],
                            a,
                            prepared,
                            out=out,
                            config=mod["Config"](**row["config"]),
                        )
                        buffer = prepared.packed
                    graphs[name] = bench["capture"](
                        callback,
                        partial(buffer.bitwise_xor_, 0x88),
                        out,
                        storage[-16:],
                        expected,
                        4,
                    )
                for _ in range(4):
                    for graph in graphs.values():
                        graph.replay()
                torch.cuda.synchronize()
                _, times, _ = bench["measure"](graphs, 4, batches, replays, seed)
                for name in names[1:]:
                    pairs = zip(times[name], times["baseline"], strict=True)
                    per_seed[name].append(
                        median(100 * (test / base - 1) for test, base in pairs)
                    )
                del graph, graphs
            for name, samples in per_seed.items():
                print(
                    f"M={m} {name} paired latency change {median(samples):+.2f}%",
                    flush=True,
                )


if __name__ == "__main__":
    main()
