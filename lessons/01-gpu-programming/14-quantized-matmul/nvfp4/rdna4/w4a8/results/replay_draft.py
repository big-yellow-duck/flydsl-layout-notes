"""Recheck slower prefill cases against the draft in the same HIP graph session."""

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import median

import benchmark as b
import torch
from catalog import HERE, PROJECTIONS
from draft.config import select_schedule
from draft.wmma import packed_wmma


def compare(kernel, layers, cols, ref, seed, m, n, k, reverse):
    schedule = select_schedule(m, n, k)
    torch.manual_seed(seed)
    x = [torch.randn(m, k, dtype=b.BF16, device="cuda") for _ in range(2)]

    def run(current, i):
        layer = layers[i]
        if current:
            return kernel.apply_weights(layer, x[i % 2])
        out = x[0].new_empty((m, n))
        a, s = b.ops.scaled_fp8_quant(x[i % 2], use_per_token_if_dynamic=True)
        packed_wmma(
            a,
            layer.weight,
            layer.weight_scale,
            layer.weight_global_scale.reshape(1),
            s.flatten(),
            out,
            schedule,
        )
        return out

    graphs, outputs = {}, {}
    for current in (reverse, not reverse):
        for i in range(2):
            run(current, i)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for i in range(len(layers)):
                outputs[current] = run(current, i)
        graph.replay()
        graphs[current] = graph
    rows = b.indices(m)
    q, scale = b.ops.scaled_fp8_quant(x[-1], use_per_token_if_dynamic=True)
    expected = (q.view(torch.uint8)[rows].view(b.FP8).float() @ ref.T) * scale.reshape(
        m, 1
    )[rows]
    errors = []
    for flag in (False, True):
        assert torch.isfinite(outputs[flag]).all()
        diff = outputs[flag][rows[:, None], cols].float() - expected
        errors.append((diff.norm() / expected.norm().clamp_min(1e-20)).item())
        assert errors[-1] < 0.005
    rng = random.Random(seed)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    order = [False, True]
    times = [[], []]
    for r in range(19):
        rng.shuffle(order)
        for flag in order:
            graphs[flag].replay()
            start.record()
            graphs[flag].replay()
            end.record()
            end.synchronize()
            if r >= 6:
                times[flag].append(start.elapsed_time(end) * 1000 / len(layers))
    return {
        "m": m,
        "n": n,
        "k": k,
        "seed": seed,
        "reverse": reverse,
        "rotation": len(layers),
        "relative_l2": errors,
        "exact": torch.equal(outputs[False], outputs[True]),
        "previous_layer": times[0],
        "after_layer": times[1],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    with (HERE / "gfx1201-vllm-fragment-scale-full.csv").open() as f:
        cases = {
            (int(r["m"]), int(r["n"]), int(r["k"]))
            for r in csv.DictReader(f)
            if int(r["m"]) >= 256 and float(r["change_from_draft_pct"]) > 0
        }
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    gpu = args.index
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        (args.output / f"draft-{gpu}.jsonl").open("w") as file,
    ):
        for j, (n, k) in enumerate(PROJECTIONS):
            ms = sorted(m for m, w, d in cases if (w, d) == (n, k))
            if not ms:
                continue
            seed = 494683 + j
            torch.manual_seed(seed)
            layers, cols, ref = b.prepare(kernel, args.weights, n, k)
            for m in ms:
                for reverse in (bool(gpu), not gpu):
                    row = compare(
                        kernel, layers, cols, ref, seed + 100 * m, m, n, k, reverse
                    )
                    print(json.dumps(dict(row, gpu=gpu)), file=file, flush=True)
                    print(
                        m,
                        n,
                        k,
                        reverse,
                        median(row["previous_layer"]),
                        median(row["after_layer"]),
                        flush=True,
                    )
            del layers, cols, ref
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
