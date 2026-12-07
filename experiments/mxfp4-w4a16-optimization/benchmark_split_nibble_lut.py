"""Compare three word-major MXFP4 decoders at matched RDNA 3 launch settings."""

import argparse
import hashlib
import inspect
import json
import runpy
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import flydsl.compiler as flyc  # noqa: F401 -- initialize FlyDSL before torch
import flydsl.expr as fx
import torch
from benchmark_lds_buffers import LESSONS, forward_route, measure, paired_ratios
from benchmark_qwen38_vllm import (
    PROJECTIONS,
    QUANTIZED,
    activation,
    inputs,
    reference_for,
)
from flydsl._mlir.dialects import llvm
from flydsl.expr.typing import Vector

SOURCE = LESSONS / "07-double-buffered-lds/solution.py"
BASELINE_REVISION = "87a9c7ec51b4a6b7d90fcf6e3627533da6ffb08f"
MLP_PROJECTIONS = ("mlp_down", "mlp_gate_up")


def baseline_source():
    # Reproduce the original experiment after the lessons adopted split nibbles.
    root = QUANTIZED.parents[2]
    path = SOURCE.relative_to(root)
    return subprocess.check_output(
        ["git", "show", f"{BASELINE_REVISION}:{path.as_posix()}"], cwd=root
    )


def split_nibbles(channel_words):
    codes = torch.stack((channel_words & 15, channel_words >> 4), dim=-1).flatten(-2)
    return codes[..., :4] | (codes[..., 4:] << 4)


def decode_split(word, scale_byte):
    # Same magnitude lookup and FP32 scaling as the checkpoint-order control.
    low_codes = word & 0x0F0F0F0F
    high_codes = (word >> 4) & 0x0F0F0F0F
    table_lo, table_hi = fx.Uint32(0x03020100), fx.Uint32(0x0C080604)
    magnitudes_lo = fx.Uint32(
        fx.rocdl.perm_b32(table_hi, table_lo, low_codes & 0x07070707)
    )
    magnitudes_hi = fx.Uint32(
        fx.rocdl.perm_b32(table_hi, table_lo, high_codes & 0x07070707)
    )
    power = scale_byte - 128
    values = []
    for index in range(8):
        codes, magnitudes = (
            (low_codes, magnitudes_lo) if index < 4 else (high_codes, magnitudes_hi)
        )
        shift = 8 * (index % 4)
        magnitude = ((magnitudes >> shift) & 255).to(fx.Int32).to(fx.Float32)
        scaled = fx.Float32(
            llvm.intr_ldexp(fx.Float32.ir_type, magnitude.ir_value(), power.ir_value())
        )
        sign = ((codes >> shift) & 8) << 12
        bits = (scaled.bitcast(fx.Uint32) >> 16) | sign
        bits = (scale_byte == 255).select(fx.Uint32(0x7FC0), bits)
        values.append(bits.to(fx.Uint16).bitcast(fx.BFloat16))
    return tuple(values)


def expand_bf16_pairs(codes, low_first, low_last, high_first, high_last):
    selectors = codes & 0x07070707
    low_bytes = fx.Uint32(fx.rocdl.perm_b32(low_last, low_first, selectors))
    high_bytes = fx.Uint32(fx.rocdl.perm_b32(high_last, high_first, selectors))
    high_bytes = high_bytes | ((codes & 0x08080808) << 4)
    # Interleave the byte planes into two little-endian pairs of BF16 values.
    return (
        fx.Uint32(fx.rocdl.perm_b32(high_bytes, low_bytes, fx.Uint32(0x05010400))),
        fx.Uint32(fx.rocdl.perm_b32(high_bytes, low_bytes, fx.Uint32(0x07030602))),
    )


def decode_bf16_lut(word, scale_byte):
    # For E8M0 bytes 2..252, every nonzero magnitude has a normal BF16 encoding.
    # Its exponent field is scale + [-1, 0, 0, 1, 1, 2, 2] for codes 1..7.
    # Odd exponent fields set bit 7 of the low byte. Codes 3, 5 and 7 set bit 6.
    scale = scale_byte.to(fx.Uint32)
    parity = scale & 1
    high_base = scale >> 1
    odd = parity != 0
    low_first = odd.select(fx.Uint32(0xC0800000), fx.Uint32(0x40008000))
    low_last = odd.select(fx.Uint32(0xC0804000), fx.Uint32(0x4000C080))
    high_first = high_base * 0x01010100 - ((1 - parity) << 8)
    high_last = (high_base + 1) * 0x01010101 - (1 - parity) * 0x00000101
    # Code zero stays zero in both byte tables, including for zero-filled tails.
    first = expand_bf16_pairs(word, low_first, low_last, high_first, high_last)
    last = expand_bf16_pairs(word >> 4, low_first, low_last, high_first, high_last)
    return Vector.from_elements([*first, *last], fx.Uint32).bitcast(fx.BFloat16)


def decode_words(
    words: fx.Tensor, scales: fx.Tensor, out: fx.Tensor, count: fx.Constexpr
):
    index = fx.block_idx.x * fx.block_dim.x + fx.thread_idx.x
    if index < count:
        packed = fx.Uint32(words[index])
        values = _decode_mxfp4_word(packed, fx.Uint8(scales[index]).to(fx.Int32))  # noqa: F821
        for position in fx.range_constexpr(8):
            out[index * 8 + position] = values[position]


def launch_decode(
    words: fx.Tensor, scales: fx.Tensor, out: fx.Tensor, count: fx.Constexpr
):
    decode_words(words, scales, out, count).launch(
        grid=(fx.ceildiv(count, 128), 1, 1), block=(128, 1, 1)
    )


DECODERS = {
    "baseline": (),
    "split": (decode_split,),
    "bf16_lut": (expand_bf16_pairs, decode_bf16_lut),
}


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one source match for {old!r}")
    return source.replace(old, new, 1)


def build_variant(name, directory, include_decoder_check=True):
    # Compile temporary copies of the same lesson with only the decoder,
    # its host preparation and the register store changed.
    source = baseline_source().decode()
    helpers = DECODERS[name]
    if helpers:
        source = replace_once(
            source,
            "    word_major = channel_words.permute(1, 0, 2)",
            "    word_major = split_nibbles(channel_words).permute(1, 0, 2)",
        )
        start = source.index("def _decode_mxfp4_word(")
        end = source.index("\n\n@flyc.kernel", start)
        decoder = "\n\n".join(inspect.getsource(helper) for helper in helpers)
        decoder = replace_once(
            decoder, f"def {helpers[-1].__name__}(", "def _decode_mxfp4_word("
        )
        source = (
            source[:start]
            + inspect.getsource(split_nibbles)
            + "\n\n"
            + decoder
            + source[end:]
        )
        if name == "bf16_lut":
            source = replace_once(
                source,
                "import flydsl.expr as fx",
                "import flydsl.expr as fx\nfrom flydsl.expr.typing import Vector",
            )
            source = replace_once(
                source,
                "            for value_id in fx.range_constexpr(8):\n"
                "                b_decoded_fragment[value_id] = values[value_id]",
                "            b_decoded_fragment.store(values)",
            )
            source = replace_once(
                source,
                "    channel_words = packed.reshape(n, packed_k // 4, 4)",
                "    if not bool(((scales >= 2) & (scales <= 252)).all()):\n"
                '        raise ValueError("The BF16 LUT experiment requires scales in [2, 252]")\n'
                "    channel_words = packed.reshape(n, packed_k // 4, 4)",
            )
        source = source.replace("_matmul_mxfp4_repacked(", f"_matmul_{name}(")
    if include_decoder_check:
        source += "\n\n@flyc.kernel\n" + inspect.getsource(decode_words)
        source += "\n\n@flyc.jit\n" + inspect.getsource(launch_decode)
    path = directory / f"{name}.py"
    path.write_text(source)
    return runpy.run_path(str(path))


def check_decoder(name, module):
    scales = torch.arange(2, 253) if name == "bf16_lut" else torch.arange(256)
    # Two words at each scale. The second mixes signs and permutes positions.
    patterns = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [15, 11, 8, 9, 14, 12, 13, 10]])
    codes = patterns.repeat(scales.numel(), 1)
    scales = scales.repeat_interleave(2)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).byte()
    if name != "baseline":
        packed = split_nibbles(packed)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    values = torch.where(codes & 8 != 0, -levels[codes & 7], levels[codes & 7])
    expected = torch.ldexp(values, scales[:, None] - 127).bfloat16()
    expected[scales == 255] = float("nan")
    out = torch.empty(expected.numel(), device="cuda", dtype=torch.bfloat16)
    module["launch_decode"](
        packed.view(torch.int32).flatten().cuda(), scales.byte().cuda(), out, len(codes)
    )
    actual = out.cpu().reshape_as(expected)
    torch.testing.assert_close(actual.isnan(), expected.isnan())
    finite_or_inf = ~expected.isnan()
    torch.testing.assert_close(
        actual.view(torch.int16)[finite_or_inf],
        expected.view(torch.int16)[finite_or_inf],
    )
    return expected.numel()


def benchmark(args, modules, report):
    run_bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    baseline = modules["baseline"]
    for projection in args.projections:
        n, k = PROJECTIONS[projection]
        report["weight_sha256"][projection] = {}
        for kind in ("weight", "weight_scale"):
            with (args.weights / f"{projection}.{kind}.u8").open("rb") as file:
                report["weight_sha256"][projection][kind] = hashlib.file_digest(
                    file, "sha256"
                ).hexdigest()
        packed, scales, dense = inputs(args.weights, projection, n, k)
        # Graph replay checks increment the scale, so reserve that upper value.
        scale_range = [int(scales.min()), int(scales.max())]
        if not 2 <= scale_range[0] <= scale_range[1] <= 251:
            raise ValueError(
                f"{projection} does not have normal scales for both graph checks"
            )
        reference = reference_for(dense.float())
        del dense
        prepared = {
            name: module["repack_mxfp4_weights"](packed, scales)
            for name, module in modules.items()
        }
        for m in args.rows:
            shape = (m, n, k)
            config = replace(
                baseline["_TUNED_CONFIGS"][shape], lds_buffers=args.buffers
            )
            baseline["validate_config"](config, shape)
            configs = {
                name: module["Config"](**asdict(config))
                for name, module in modules.items()
            }
            rounds = []
            for seed in args.seeds:
                a = activation(m, k, seed).cuda()
                routes = {
                    name: forward_route(module, a, prepared[name], configs[name])
                    for name, module in modules.items()
                }
                control = routes["baseline"][0]()
                for name in ("split", "bf16_lut"):
                    actual = routes[name][0]()
                    torch.testing.assert_close(
                        actual.view(torch.int16), control.view(torch.int16)
                    )
                rounds.append(
                    measure(run_bench, routes, reference(a), seed, batches=9, replays=3)
                )
            medians = {
                name: statistics.median(row["median_ms"][name] for row in rounds)
                for name in modules
            }
            ratios = {
                name: paired_ratios(rounds, name, "baseline")
                for name in ("split", "bf16_lut")
            }
            report["cases"].append(
                {
                    "projection": projection,
                    "shape": shape,
                    "scale_range": scale_range,
                    "config": asdict(config),
                    "median_ms": medians,
                    "paired_ratios": ratios,
                    "rounds": rounds,
                }
            )
            print(projection, m, medians, ratios, file=sys.stderr, flush=True)
            for module in modules.values():
                module["_workspace_for"].cache_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--projections",
        nargs="+",
        choices=MLP_PROJECTIONS,
        default=MLP_PROJECTIONS,
    )
    parser.add_argument("--rows", nargs="+", type=int, default=(16, 32, 128, 512))
    parser.add_argument("--seeds", nargs="+", type=int, default=(8311, 8312, 8313))
    parser.add_argument("--buffers", choices=(1, 2), type=int, default=1)
    args = parser.parse_args()
    if not args.check_only and args.weights is None:
        parser.error("--weights is required for the timed run")
    torch.set_num_threads(8)
    gpu = torch.cuda.get_device_properties(0)
    report = {
        "device": gpu.name,
        "arch": gpu.gcnArchName,
        "multiprocessors": gpu.multi_processor_count,
        "flydsl": version("flydsl"),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "baseline_sha256": hashlib.sha256(baseline_source()).hexdigest(),
        "weight_sha256": {},
        "cases": [],
    }
    with tempfile.TemporaryDirectory(prefix="mxfp4-split-nibble-") as temp:
        modules = {name: build_variant(name, Path(temp)) for name in DECODERS}
        report["verified_code_scale_pairs"] = {
            name: check_decoder(name, module) for name, module in modules.items()
        }
        for name, module in modules.items():
            module["solve"]()
            print(name, "decoder and LDS checks passed", file=sys.stderr, flush=True)
        if not args.check_only:
            benchmark(args, modules, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
