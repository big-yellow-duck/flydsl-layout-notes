"""Change M=64 routes, coefficients and hidden states inside one capture per backend."""

import argparse
import csv
import io
import itertools
import random
import statistics
import sys
import time
import zipfile
from pathlib import Path

import compare
import numpy as np
import replay
import torch

ARCHIVE = (
    compare.ROOT / "experiments/bf16-expert-ownership/08-counted-decode/fixtures.zip"
)


def inputs():
    with zipfile.ZipFile(ARCHIVE) as z:
        for manifest in z.namelist():
            if manifest.endswith("/manifest.csv"):
                rows = csv.DictReader(io.StringIO(z.read(manifest).decode()))
                for row in rows:
                    if int(row["m"]) != 64:
                        continue
                    label = manifest.split("/")[0] + "/" + row["case"]
                    with np.load(io.BytesIO(z.read(label + ".npz"))) as case:
                        ids = torch.from_numpy(case["topk_ids"]).cuda()
                        weights = torch.from_numpy(case["topk_weights"]).cuda()
                    yield label, ids, weights


def run(args):
    data = replay.report(args)
    data.update(archive=compare.digest(ARCHIVE), lesson=replay.choose(64))
    records = list(inputs())
    names = args.variants
    orderings = list(itertools.permutations(names))
    assert len(records) == 372 and len(records) % len(orderings) == 0
    assert len({label for label, _, _ in records}) == len(records)
    rng = random.Random(args.seed)
    rng.shuffle(records)
    stream = torch.cuda.current_stream()
    generator = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    states = torch.randn(
        len(records),
        64,
        compare.H,
        device="cuda",
        generator=generator,
        dtype=torch.bfloat16,
    )
    ckpt = compare.tensors()
    dense = compare.expand(ckpt)
    x = torch.empty_like(states[0])
    ids, weights = (torch.empty_like(array) for array in records[0][1:])
    gpu = (x, *ckpt, weights, ids)

    def update(i):
        x.copy_(states[i])
        ids.copy_(records[i][1])
        weights.copy_(records[i][2])

    update(0)
    calls, outputs, graphs = {}, {}, {}
    for name in names:
        if name == "triton":
            calls[name], data["config"] = compare.triton(gpu)
        elif name == "bf16":
            calls[name] = compare.bf16(gpu, dense)
        else:
            module = replay.build(64, names)[name]
            calls[name], data["workspace_bytes"] = compare.fly(module, gpu)
        for _ in range(2):
            calls[name]()
        stream.synchronize()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name], stream=stream):
            outputs[name] = calls[name]()

    # The reference and output checks are outside every timed interval.
    refs = []
    trials = {}
    for i, (label, _, _) in enumerate(records):
        update(i)
        ref = compare.reference(gpu, dense)
        refs.append(ref)
        counts = ids.flatten().bincount(minlength=compare.E)
        case = {
            "active": int((counts > 0).sum()),
            "peak": int(counts.max()),
            "samples_us": {n: [] for n in names},
            "max_error": {},
        }
        for name in names:
            outputs[name].fill_(float("nan"))
            graphs[name].replay()
            case["max_error"][name] = compare.check(outputs[name], ref)
        trials[label] = case
        if i % 64 == 63:
            print("Checked", i + 1, file=sys.stderr, flush=True)

    totals = {n: [] for n in names}
    for r in range(args.rounds):
        indices = list(range(len(records)))
        rng.shuffle(indices)
        round_time = dict.fromkeys(names, 0)
        for i in indices:
            update(i)
            trial = trials[records[i][0]]
            # Each input sees every possible ordering an equal number of times.
            for name in orderings[(i + r) % len(orderings)]:
                output = outputs[name]
                launch = graphs[name].replay
                output.fill_(float("nan"))
                stream.synchronize()
                start = time.perf_counter_ns()
                launch()
                stream.synchronize()
                elapsed = time.perf_counter_ns() - start
                trial["samples_us"][name].append(elapsed / 1000)
                round_time[name] += elapsed
                compare.check(output, refs[i])
        for name in names:
            totals[name].append(round_time[name] / 1000)
        print(r + 1, round_time, file=sys.stderr, flush=True)

    def summarize(result):
        result["median_us"] = {
            n: statistics.median(v) for n, v in result["samples_us"].items()
        }
        result["comparisons"] = [
            compare.compare(result, base, "selected") for base in names[:-1]
        ]

    for trial in trials.values():
        summarize(trial)
    data["total"] = {"samples_us": totals}
    summarize(data["total"])
    data["cases"] = trials
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=6017)
    parser.add_argument("--with-vllm", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.variants = ["bf16", "triton", "selected"] if args.with_vllm else ["selected"]
    if args.rounds < 1 or args.rounds % (6 if args.with_vllm else 1):
        parser.error("Use complete groups of six rounds with vLLM")
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        replay.save(run(args), args.output)


if __name__ == "__main__":
    main()
