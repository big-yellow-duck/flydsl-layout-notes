"""Time the native projection with the Qwen3 BF16 checkpoint and vLLM."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from skinny import matmul_bf16
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.linear import UnquantizedLinearMethod


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def compare(x, weight, rounds, cast):
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    method = UnquantizedLinearMethod()
    method.process_weights_after_loading(layer)

    def finish(y):
        return y.float() if cast else y

    graphs = {
        "vllm": capture(lambda: finish(method.apply(layer, x))),
        "native": capture(lambda: finish(matmul_bf16(x, weight))),
    }
    for _ in range(2):
        x.normal_()
        ref = x.float() @ weight.float().T
        for graph, y in graphs.values():
            y.fill_(float("nan"))
            graph.replay()
            error = (y.float() - ref).norm() / ref.norm()
            if not error < 0.002:
                raise AssertionError(f"relative L2 error {error.item()}")
    samples = {key: [] for key in graphs}
    names = list(graphs)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    copies = 4 if len(weight) == 151936 else 8
    for i in range(rounds + 4):
        for key in names:
            graph, _ = graphs[key]
            start.record()
            for _ in range(copies):
                graph.replay()
            end.record()
            end.synchronize()
            if i >= 4:
                samples[key].append(start.elapsed_time(end) * 1000 / copies)
        names.reverse()
    return samples


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", type=Path, help="Safetensors shard containing lm_head.weight"
    )
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 5, 16, 32])
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument(
        "--cast",
        action="store_true",
        help="Include a consumer that converts all logits to FP32",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    torch.manual_seed(9321)
    with safe_open(args.checkpoint, framework="pt", device="cpu") as f:
        weight = f.get_tensor("lm_head.weight").cuda()
    if weight.shape != (151936, 2048) or weight.dtype != torch.bfloat16:
        raise ValueError("Expected Qwen3 BF16 [151936, 2048] weights")
    with set_current_vllm_config(VllmConfig()), args.output.open("x") as out:
        for tp in (1, 2):
            for m in args.rows:
                x = torch.empty(
                    (m, 2048), dtype=weight.dtype, device=weight.device
                ).normal_()
                times = compare(x, weight[: len(weight) // tp], args.rounds, args.cast)
                print(
                    json.dumps({"tp": tp, "m": m, "cast": args.cast, "times": times}),
                    file=out,
                    flush=True,
                )
                print(
                    tp,
                    m,
                    {key: round(median(t), 2) for key, t in times.items()},
                    flush=True,
                )


if __name__ == "__main__":
    main()
