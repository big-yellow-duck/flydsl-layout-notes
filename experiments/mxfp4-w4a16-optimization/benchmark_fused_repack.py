"""Compare raw-checkpoint-to-output graphs on layer-zero Quark projections."""

import argparse
import hashlib
import json
import random
import runpy
import subprocess
import tempfile
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
from benchmark_qwen38_vllm import QUANTIZED, activation, inputs, reference_for
from pruned_paired_build import load_lesson

EXPERIMENT = Path(__file__).resolve().parent
LESSONS = QUANTIZED / "mxfp4/rdna3/w4a16"


def check_tail(fused, config):
    # Last channel word, last output row tile and one empty split-K partition.
    m, n, k = 17, 69, 96
    raw, scales, dense = fused["quantize_mxfp4"](
        torch.randn(k, n, generator=torch.Generator().manual_seed(3800)).bfloat16()
    )
    a = activation(m, k, 3800).cuda()
    expected = reference_for(dense.T.contiguous().float())(a)
    result = fused["matmul_checkpoint_paired_k"](
        a, raw.cuda(), scales.cuda(), config=config
    )
    torch.testing.assert_close(result, expected, rtol=0.016, atol=0.03125)


def load_variants(directory, winners):
    baseline, paired = load_lesson(4), load_lesson(5)
    source = Path(paired["__file__"]).read_bytes()
    assert hashlib.sha256(source).hexdigest() == winners["source_sha256"]["5"]
    assert (
        hashlib.sha256(Path(baseline["__file__"]).read_bytes()).hexdigest()
        == winners["source_sha256"]["4"]
    )
    variant = directory / "solution.py"
    variant.write_bytes(source)
    patch = EXPERIMENT / "fuse_checkpoint_repack.patch"
    subprocess.run(
        ["git", "apply", "--no-index", "-p0", str(patch)], cwd=directory, check=True
    )
    fused = runpy.run_path(str(variant))
    cooperative_dir = directory / "cooperative"
    cooperative_dir.mkdir()
    cooperative_path = cooperative_dir / "solution.py"
    cooperative_path.write_bytes(variant.read_bytes())
    cooperative_patch = EXPERIMENT / "cooperate_checkpoint_repack.patch"
    subprocess.run(
        ["git", "apply", "--no-index", "-p0", str(cooperative_patch)],
        cwd=cooperative_dir,
        check=True,
    )
    cooperative = runpy.run_path(str(cooperative_path))
    return baseline, paired, fused, cooperative, patch, cooperative_patch


def measure_case(row, raw, scales, expected_for, bench, modules, sweep):
    baseline, paired, fused, cooperative, native = modules
    shape = tuple(row["shape"])
    m, n, k = shape
    cfg03 = native["default_config"](shape)
    cfg04 = baseline["Config"](**row["routes"]["04"]["best_known"]["config"])
    cfg05 = paired["Config"](**row["routes"]["05p64"]["best_known"]["config"])
    cfg_fused = fused["Config"](**asdict(cfg05))
    cfg_coop = cooperative["Config"](**asdict(cfg05))
    if not sweep:
        check_tail(fused, cfg_fused)
        check_tail(cooperative, cfg_coop)
    samples = []
    first_seed = {None: 3801, "04_full": 3901, "03_native": 4001}[sweep]
    for seed in range(first_seed, first_seed + 7):
        a = activation(m, k, seed).cuda()
        expected = expected_for(a)
        storage = torch.full((m * n + 16,), -99, dtype=a.dtype, device=a.device)
        out = storage[:-16].view(m, n)

        def prepare_and_run04(a=a, out=out):
            weights = baseline["prepare_channel_packed_weights"](raw, scales)
            return baseline["matmul_mxfp4_channel_packed"](
                a, weights, out=out, config=cfg04
            )

        def prepare_and_run05(a=a, out=out):
            weights = paired["prepare_paired_k_weights"](raw, scales, pack_channels=64)
            return paired["matmul_mxfp4_paired_k"](a, weights, out=out, config=cfg05)

        callbacks = {
            "03_native": partial(
                native["matmul_mxfp4_w4a16"], a, raw, scales, out=out, config=cfg03
            ),
            "04_full": prepare_and_run04,
            "05_full": prepare_and_run05,
            "05_cooperative": partial(
                cooperative["matmul_checkpoint_paired_k"],
                a,
                raw,
                scales,
                out=out,
                config=cfg_coop,
            ),
            "05_fused": partial(
                fused["matmul_checkpoint_paired_k"],
                a,
                raw,
                scales,
                out=out,
                config=cfg_fused,
            ),
        }
        if sweep:
            callbacks = {
                name: callbacks[name] for name in (sweep, "05_cooperative")
            }
        names = list(callbacks)
        random.Random(seed).shuffle(names)
        graphs = {
            name: bench["capture"](
                callbacks[name],
                partial(raw.bitwise_xor_, 0x88),
                out,
                storage[-16:],
                expected,
                1,
            )
            for name in names
        }
        for _ in range(3):
            for graph in graphs.values():
                graph.replay()
        torch.cuda.synchronize()
        _, times, orders = bench["measure"](graphs, 1, 7, 3, seed)
        samples.append({"seed": seed, "ms": times, "orders": orders})
        print(
            seed, {name: round(median(t), 3) for name, t in times.items()}, flush=True
        )
        for module in modules:
            module["_workspace_for"].cache_clear()
    configs = {
        "03_native": cfg03,
        "04_full": cfg04,
        "05_full": cfg05,
        "05_fused": cfg_fused,
        "05_cooperative": cfg_coop,
    }
    return {
        "shape": shape,
        "projection": row["projection"],
        "configs": {name: asdict(configs[name]) for name in callbacks},
        "median_ms": {
            name: median(median(r["ms"][name]) for r in samples) for name in callbacks
        },
        "paired_change_percent": [
            median(
                100 * (x / y - 1)
                for x, y in zip(
                    r["ms"]["05_cooperative"], r["ms"][sweep or "04_full"], strict=True
                )
            )
            for r in samples
        ],
        "samples": samples,
    }


def run(args, directory):
    torch.set_num_threads(4)
    winners = json.loads(
        (EXPERIMENT / "results/pruned-lessons-fefed2a.json").read_text()
    )
    checkpoint = json.loads((args.weights / "manifest.json").read_bytes())["revision"]
    assert checkpoint == winners["checkpoint"]
    assert torch.cuda.get_device_properties(0).gcnArchName == winners["arch"]
    baseline, paired, fused, cooperative, patch, cooperative_patch = load_variants(
        directory, winners
    )
    native = runpy.run_path(str(LESSONS / "03-fused-dequant-matmul/solution.py"))
    modules = baseline, paired, fused, cooperative, native
    bench = runpy.run_path(str(QUANTIZED / "benchmark.py"))
    rows = [
        row
        for row in winners["shapes"]
        if args.sweep or (row["projection"] == "mlp_down" and row["shape"][0] == 32)
    ]
    cases = []
    for projection in dict.fromkeys(row["projection"] for row in rows):
        group = [row for row in rows if row["projection"] == projection]
        _, n, k = group[0]["shape"]
        raw, scales, dense = inputs(args.weights, projection, n, k)
        expected_for = reference_for(dense.float())
        for row in group:
            print(projection, row["shape"], flush=True)
            cases.append(
                measure_case(row, raw, scales, expected_for, bench, modules, args.sweep)
            )
    report = {
        "gpu": torch.cuda.get_device_name(),
        "flydsl": version("flydsl"),
        "torch": str(torch.__version__),
        "checkpoint": checkpoint,
        "tuner_commit": winners["pr_commit"],
        "source_sha256": {
            name: hashlib.sha256(Path(module["__file__"]).read_bytes()).hexdigest()
            for name, module in (
                ("03", native),
                ("04", baseline),
                ("05", paired),
                ("fused", fused),
                ("cooperative", cooperative),
            )
        },
        "patch_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (patch, cooperative_patch)
        },
        "method": "GPU-resident raw checkpoint weights, E8M0 scales and BF16 activations through BF16 output. Seven activation and order seeds, seven shuffled rounds per seed, three single-GEMM graph replays per round. Preparation for 04_full and 05_full is captured on every replay. JIT, graph construction, host transfers and reference checks excluded.",
    }
    if args.sweep == "03_native":
        report["method"] = (
            "Both graphs read the original GPU-resident checkpoint weights, scales and "
            "BF16 activations and produce BF16 output. Lesson 03 uses its public default "
            "per shape. The cooperative fused lesson 05 variant uses the prior tuned "
            "64-channel schedule. Seven fresh activation and order seeds, seven shuffled "
            "rounds per seed, three single-GEMM replays per round, timed with GPU events. "
            "JIT, graph construction, transfers and reference checks excluded."
        )
    if args.sweep:
        report["baseline"] = args.sweep
        report["rows"] = cases
    else:
        report.update(cases[0], tail_check=[17, 69, 96])
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--sweep",
        nargs="?",
        const="04_full",
        choices=("04_full", "03_native"),
        help="Compare cooperative fused lesson 05 with the selected baseline on all nine shapes",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        run(args, Path(directory))
