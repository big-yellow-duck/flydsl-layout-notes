"""Benchmark checkpoint-to-BF16 NVFP4 decoding, including tensor-scale conversion."""

import argparse
import hashlib
import json
import os
import re
import runpy
from collections import Counter
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
TUNED = HERE / "06-tune-dequant/solution.py"
GROUP_K = 16
SHAPES = ((2, 32), (256, 3072), (1025, 8208))


@triton.jit
def _stream_groups(
    packed,
    scales,
    tensor_scale,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Read weight bytes and scales and write the same number of output bytes.
    # Make the writes depend on each input so those loads stay live.
    groups: tl.constexpr = triton.cdiv(K, 16)
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = group // groups
    start = (group % groups) * 16
    slot = tl.arange(0, 8)[None, :]
    k = start[:, None] + slot * 2
    byte = tl.load(
        packed + row[:, None] * triton.cdiv(K, 2) + k // 2,
        (row[:, None] < N) & (k < K),
        0,
    )
    scale = tl.load(scales + group, row < N, 0)
    multiplier = tl.load(tensor_scale)
    value = (byte.to(tl.float32) + scale[:, None].to(tl.float32)) * multiplier
    dst = out + row[:, None] * K + k
    tl.store(dst, value, (row[:, None] < N) & (k < K))
    tl.store(dst + 1, value, (row[:, None] < N) & (k + 1 < K))


def byte_traffic_control(packed, scales, tensor_scale, out, n, k):
    block = 64
    _stream_groups[(triton.cdiv(n * triton.cdiv(k, 16), block),)](
        packed, scales, tensor_scale, out, n, k, block, num_warps=4
    )


def configurations(config):
    word = config(block_threads=64, use_bit_scale=False, wide_store=False)
    bit_scale = replace(word, use_bit_scale=True, wide_store=True)
    reuse = replace(bit_scale, weights_per_lane=16)
    routes = {
        "scalar": replace(word, weights_per_lane=1, use_lut=False),
        "one_byte": replace(word, weights_per_lane=2, use_lut=False),
        "word_arithmetic": replace(word, use_lut=False),
        "word_lut": word,
        "word_wide_store": replace(word, wide_store=True),
        "bit_scale": bit_scale,
        "scale_reuse": reuse,
        "packed_multiply": replace(reuse, packed_multiply=True),
    }
    for width in (8, 16):
        for threads in (32, 128, 256):
            routes[f"w{width}_t{threads}"] = replace(
                bit_scale, weights_per_lane=width, block_threads=threads
            )
    for width, name in ((2, "byte"), (8, "arithmetic")):
        for threads in (32, 128, 256):
            routes[f"{name}_t{threads}"] = replace(
                word, weights_per_lane=width, block_threads=threads, use_lut=False
            )
    for width in (8, 16):
        routes[f"packed_w{width}_t128"] = replace(
            bit_scale, weights_per_lane=width, block_threads=128, packed_multiply=True
        )
    return routes


def synthetic(n, k, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    packed = torch.randint(
        256, (n, k // 2), device="cuda", generator=rng, dtype=torch.uint8
    )
    scales = torch.randint(
        0, 0x7F, (n, k // GROUP_K), device="cuda", generator=rng, dtype=torch.uint8
    )
    return packed, scales, torch.tensor([0.625], dtype=torch.float32, device="cuda")


def checkpoint_inputs(path, prefix):
    from safetensors import safe_open

    with safe_open(path, framework="pt") as checkpoint:
        packed = checkpoint.get_tensor(f"{prefix}.weight_packed")
        scales = checkpoint.get_tensor(f"{prefix}.weight_scale")
        divisor = checkpoint.get_tensor(f"{prefix}.weight_global_scale")
    if scales.dtype != torch.float8_e4m3fn:
        raise TypeError("The checkpoint must contain E4M3FN scale bytes")
    # The kernel receives the original divisor and inverts it inside the replay.
    return packed.cuda(), scales.view(torch.uint8).cuda(), divisor.cuda()


def reference(decoder, packed, scales, tensor_scale, k, divisor):
    output = torch.empty(
        (packed.shape[0], k), device=packed.device, dtype=torch.bfloat16
    )
    # Bound temporary allocations for the checkpoint projections.
    for first in range(0, packed.shape[0], 128):
        rows = slice(first, first + 128)
        output[rows].copy_(
            decoder["_reference_weights"](
                packed[rows], scales[rows], tensor_scale, k, scale_is_divisor=divisor
            )
        )
    return output


def _assembly_summary(files):
    if not files:
        return None
    code = "\n".join(path.read_text() for path in sorted(files))
    instructions = Counter(
        re.findall(
            r"^\s*((?:global|buffer|flat)_(?:load|store)_\w+|v_pk_mul_f16|v_perm_b32|v_exp_f32|v_rcp_f32)\b",
            code,
            re.MULTILINE,
        )
    )
    return {
        "instructions": dict(sorted(instructions.items())),
        "vgprs": [int(v) for v in re.findall(r"\.vgpr_count:\s*(\d+)", code)],
        "scratch_bytes": [
            int(v) for v in re.findall(r"\.private_segment_fixed_size:\s*(\d+)", code)
        ],
    }


def capture(launch, launches):
    launch()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(launches):
            launch()
    return graph


def benchmark(decoder, measure, args, label, inputs, k, divisor):
    packed, scales, tensor_scale = inputs
    n = packed.shape[0]
    expected = reference(decoder, *inputs, k, divisor)
    expected_bits = expected.view(torch.int16)
    flipped_bits = (-expected).view(torch.int16)
    storage = torch.full((n * k + 16,), -99, device=packed.device, dtype=torch.bfloat16)
    out = storage[:-16].view(n, k)
    block_launches = 8 if n * k < 2**20 else 1
    routes = configurations(decoder["Config"])
    graphs, isa = {}, {}
    for name, config in routes.items():
        launch = partial(
            decoder["dequantize_tuned"],
            *inputs,
            k,
            config=config,
            out=out,
            scale_is_divisor=divisor,
        )
        if args.isa_dir:
            case_dir = args.isa_dir / f"{n}x{k}-{label.split('.')[-1]}" / name
            os.environ["FLYDSL_DUMP_DIR"] = str(case_dir.resolve())
        graph = capture(launch, block_launches)
        if args.isa_dir:
            summary = _assembly_summary(list(case_dir.rglob("22_final_isa.s")))
            if summary:
                isa[name] = summary
        packed.bitwise_xor_(0x88)
        try:
            out.fill_(float("nan"))
            graph.replay()
            if not torch.equal(out.view(torch.int16), flipped_bits):
                raise AssertionError(f"{label}: {name} changed the flipped BF16 output")
        finally:
            packed.bitwise_xor_(0x88)
        graph.replay()
        if not torch.equal(out.view(torch.int16), expected_bits):
            raise AssertionError(f"{label}: {name} changed the BF16 output")
        if not torch.all(storage[-16:] == -99).item():
            raise AssertionError(f"{label}: {name} wrote outside the output")
        graphs[name] = graph

    graphs["traffic_control"] = capture(
        partial(byte_traffic_control, *inputs, out, n, k), block_launches
    )
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    medians, samples, orders = measure(
        graphs, block_launches, args.batches, args.replays, seed=args.seed
    )
    out.fill_(float("nan"))
    decoder["dequantize_tuned"](*inputs, k, out=out, scale_is_divisor=divisor)
    if not torch.equal(out.view(torch.int16), expected_bits):
        raise AssertionError(f"{label}: the public default changed the BF16 output")
    bytes_per_decode = sum(
        tensor.numel() * tensor.element_size()
        for tensor in (packed, scales, tensor_scale, out)
    )
    fastest = min(routes, key=medians.get)
    return {
        "source": label,
        "N_K": [n, k],
        "graph_launches": block_launches,
        "tensor_scale_is_checkpoint_divisor": divisor,
        "configurations": {name: asdict(config) for name, config in routes.items()},
        "logical_bytes": bytes_per_decode,
        "fastest": fastest,
        "median_us": {name: ms * 1000 for name, ms in medians.items()},
        "effective_GBps": {
            name: bytes_per_decode / (ms * 1e6) for name, ms in medians.items()
        },
        "samples_us": {
            name: [ms * 1000 for ms in values] for name, values in samples.items()
        },
        "batch_order": orders,
        "isa": isa,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", type=int, nargs=2, metavar=("N", "K"), action="append"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Local compressed-tensors safetensors file"
    )
    parser.add_argument("--projection", action="append", help="Full tensor name prefix")
    parser.add_argument("--batches", type=int, default=9)
    parser.add_argument("--replays", type=int, default=6)
    parser.add_argument("--seed", type=int, default=141701)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--isa-dir", type=Path, help="Directory for generated FlyDSL IR and ISA"
    )
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.projection):
        parser.error("--checkpoint and --projection must be supplied together")
    shapes = args.shape or (() if args.checkpoint else SHAPES)
    if min(args.batches, args.replays) < 1 or any(min(shape) < 1 for shape in shapes):
        parser.error("Shapes, batches, and replays must be positive")
    if any(k % GROUP_K for _, k in shapes):
        parser.error("K must be a multiple of 16 for complete NVFP4 scale blocks")
    if torch.version.hip is None or not torch.cuda.is_available():
        parser.error("The benchmark requires a ROCm GPU")
    if args.isa_dir:
        args.isa_dir.mkdir(parents=True, exist_ok=True)
        os.environ["FLYDSL_DUMP_IR"] = "1"
        os.environ["FLYDSL_DUMP_DIR"] = str(args.isa_dir.resolve())
    decoder = runpy.run_path(str(TUNED))
    measure = runpy.run_path(str(HERE.parents[1] / "benchmark.py"))["measure"]

    def inputs():
        for n, k in shapes:
            yield "synthetic", synthetic(n, k, args.seed), k, False
        for prefix in args.projection or ():
            tensors = checkpoint_inputs(args.checkpoint, prefix)
            packed, scales, _ = tensors
            n, packed_k = packed.shape
            k = 2 * packed_k
            if k % GROUP_K or scales.shape != (n, k // GROUP_K):
                parser.error(f"{prefix} must have eight weight bytes per scale block")
            yield prefix, tensors, k, True

    report = {
        "device": torch.cuda.get_device_name(),
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "triton": triton.__version__,
        "seed": args.seed,
        "batches": args.batches,
        "replays": args.replays,
        "source_sha256": {
            "benchmark": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "decoder": hashlib.sha256(TUNED.read_bytes()).hexdigest(),
        },
        "method": "GPU events around warmed graph replays from original GPU-resident "
        "packed bytes, E4M3FN scales, and FP32 tensor scale to the complete BF16 write. "
        "The control reads and writes matching logical bytes using simple arithmetic.",
        "shapes": [],
    }
    for label, tensors, k, divisor in inputs():
        result = benchmark(decoder, measure, args, label, tensors, k, divisor)
        report["shapes"].append(result)
        name = result["fastest"]
        print(
            f"{label} {result['N_K']}: {name} {result['median_us'][name]:.2f} µs",
            flush=True,
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
