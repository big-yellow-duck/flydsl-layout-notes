"""Compare the lesson with AITER's shipped Qwen MLP schedules on the same GPU."""

import argparse
import hashlib
import json
import random
import runpy
import statistics
import subprocess
from dataclasses import asdict
from functools import partial
from pathlib import Path

import flydsl
import torch
from aiter.jit.utils.chip_info import get_cu_num_device
from aiter.ops.flydsl import gemm_mxfp4_w4a16 as pr

HERE = Path(__file__).resolve().parent
LESSONS = HERE.parents[1] / "lessons/01-gpu-programming/14-quantized-matmul"
SOLUTION = LESSONS / "mxfp4/rdna3/w4a16/03-fused-dequant-matmul/solution.py"
PROJECTIONS = ("mlp_down", "mlp_gate_up")
SEEDS = (301, 302, 303)


def capture(launch, weight, output, sentinel, reference, gemms):
    def check(expected):
        torch.testing.assert_close(output, expected, rtol=0.016, atol=0.03125)
        relative_error = (
            output.float() - expected.float()
        ).norm() / expected.float().norm()
        assert relative_error.item() < 0.005
        assert (sentinel == -99).all().item()
        return relative_error.item()

    output.fill_(torch.nan)
    launch()
    error = check(reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(gemms):
            launch()
    weight.bitwise_xor_(0x88)
    try:
        output.fill_(torch.nan)
        graph.replay()
        check(-reference)
    finally:
        weight.bitwise_xor_(0x88)
    graph.replay()
    check(reference)
    return graph, error


def launches(lesson, a, packed, scales, prepared, out, cfg, mode):
    settings = asdict(cfg)
    lc = lesson["Config"](**settings)
    if mode == "public":
        return {
            "pr": partial(pr.flydsl_gemm_mxfp4_w4a16, a, prepared, out=out, config=cfg),
            "lesson": partial(
                lesson["matmul_mxfp4_w4a16"], a, packed, scales, out=out, config=lc
            ),
        }
    shape = (a.shape[0], prepared.n, prepared.k)
    scratch = (
        pr._allocate_workspace(a.device, shape, cfg)
        if cfg.split_k > 1
        else (pr.fx.Empty(), pr.fx.Empty())
    )
    knobs = {
        "GROUP_TILE_M": cfg.group_tile_m,
        "GROUP_TILE_N": cfg.group_tile_n,
        "STAGE_K": cfg.stage_k,
        "WAVES_M": cfg.waves_per_group_m,
        "WAVES_N": cfg.waves_per_group_n,
        "WAVE_GROUPS_M": cfg.wave_groups_m,
        "WAVE_GROUPS_N": cfg.wave_groups_n,
        "K_UNROLL": cfg.k_unroll,
        "RIGHT_CACHE_MODIFIER": cfg.right_cache_modifier,
        "LEFT_CACHE_MODIFIER": cfg.left_cache_modifier,
        "LEFT_IN_REGISTERS": cfg.left_in_registers,
        "RIGHT_IN_REGISTERS": cfg.right_in_registers,
        "GROUP_M": cfg.traversal_group_m,
        "SPLIT_K": cfg.split_k,
    }

    def launch_pr():
        pr.launch_mxfp4_w4a16(
            a,
            prepared.packed,
            prepared.scales,
            out,
            *scratch,
            *shape,
            stream=pr.current_stream_arg(a.device),
            **knobs,
        )

    def launch_lesson():
        lesson["_launch_matmul_mxfp4_w4a16"](
            a,
            packed,
            scales,
            out,
            *scratch,
            *shape,
            stream=pr.current_stream_arg(a.device),
            **knobs,
        )

    return {"pr": launch_pr, "lesson": launch_lesson}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--projection", choices=PROJECTIONS, default="mlp_down")
    parser.add_argument("--schedule-projection", choices=PROJECTIONS)
    args = parser.parse_args()
    torch.set_num_threads(8)
    lesson = runpy.run_path(str(SOLUTION))
    utils = runpy.run_path(str(HERE / "benchmark_qwen38_vllm.py"))
    measure = runpy.run_path(str(LESSONS / "benchmark.py"))["measure"]
    n, k = utils["PROJECTIONS"][args.projection]
    schedule_projection = args.schedule_projection or args.projection
    sn, sk = utils["PROJECTIONS"][schedule_projection]
    packed, scales, dense = utils["inputs"](args.weights, args.projection, n, k)
    reference = utils["reference_for"](dense.float())
    prepared = pr.prepare_gemm_mxfp4_w4a16_weight(packed, scales)
    pr_file = Path(pr.__file__).resolve()
    cfg_file = (
        pr_file.parent
        / "configs/gfx1151/gemm/gemm_mxfp4_w4a16"
        / f"GEMM-MXFP4-W4A16-N={sn}-K={sk}.json"
    )
    configs = {
        int(key.removeprefix("M_EQ_")): value
        for key, value in json.loads(cfg_file.read_text()).items()
    }
    device = torch.cuda.get_device_properties(0)
    cus = get_cu_num_device(0)
    report = {
        "aiter_commit": subprocess.check_output(
            ["git", "-C", str(pr_file.parent), "rev-parse", "HEAD"], text=True
        ).strip(),
        "lesson_sha256": hashlib.sha256(SOLUTION.read_bytes()).hexdigest(),
        "device": device.name,
        "arch": device.gcnArchName,
        "compute_units": cus,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "flydsl": flydsl.__version__,
        "checkpoint": "amd/Qwen3.8-27B-Quark-AWQ-MXFP4",
        "checkpoint_revision": "93245f7c00f1a8964b66a97c6e02e2fd09080be4",
        "projection": args.projection,
        "weight_sha256": {
            name: hashlib.sha256(
                (args.weights / f"{args.projection}.{name}.u8").read_bytes()
            ).hexdigest()
            for name in ("weight", "weight_scale")
        },
        "n": n,
        "k": k,
        "schedule_projection": schedule_projection,
        "lesson_public_config_errors": {},
        "configs": configs,
        "seeds": SEEDS,
        "batches": 7,
        "timed": "BF16 activations and BF16 output. Offline pack and activation QDQ excluded. Core calls use preallocated shared split-K scratch. Public calls use the implementation's normal captured workspace path.",
        "rounds": [],
    }
    for seed in SEEDS:
        rng = random.Random(seed)
        shapes = list(configs)
        rng.shuffle(shapes)
        for m in shapes:
            cfg = pr.select_mxfp4_w4a16_config("gfx1151", m, sn, sk, cus)
            assert asdict(cfg) == configs[m]
            pr.validate_config(cfg, (m, n, k))
            try:
                lesson["validate_config"](lesson["Config"](**configs[m]), (m, n, k))
            except ValueError as err:
                report["lesson_public_config_errors"][m] = str(err)
            a = utils["activation"](m, k, seed).cuda()
            ref = reference(a)
            storage = torch.full((m * n + 16,), -99, device=a.device, dtype=a.dtype)
            out = storage[:-16].view(m, n)
            gemms = 4 if m <= 128 else 2
            modes = (
                ["core", "public"] if schedule_projection == "mlp_down" else ["core"]
            )
            replays = 10 if m <= 512 else 3 if m <= 2048 else 1
            if m > 2048:
                gemms = 1
            rng.shuffle(modes)
            for mode in modes:
                callbacks = launches(
                    lesson, a, packed, scales, prepared, out, cfg, mode
                )
                names = list(callbacks)
                rng.shuffle(names)
                graphs, errors = {}, {}
                for name in names:
                    graphs[name], errors[name] = capture(
                        callbacks[name],
                        prepared.packed if name == "pr" else packed,
                        out,
                        storage[-16:],
                        ref,
                        gemms,
                    )
                for _ in range(4):
                    for graph in graphs.values():
                        graph.replay()
                torch.cuda.synchronize()
                _, ms, orders = measure(graphs, gemms, 7, replays, seed)
                us = {name: [v * 1000 for v in values] for name, values in ms.items()}
                ratio = statistics.median(
                    x / y for x, y in zip(us["lesson"], us["pr"], strict=True)
                )
                report["rounds"].append(
                    {
                        "m": m,
                        "mode": mode,
                        "seed": seed,
                        "gemms": gemms,
                        "graph_replays_per_batch": replays,
                        "us": us,
                        "batch_orders": orders,
                        "relative_l2_error": errors,
                        "paired_ratio": ratio,
                    }
                )
                print(
                    m,
                    mode,
                    seed,
                    {n: round(statistics.median(v), 2) for n, v in us.items()},
                    round(ratio, 3),
                    flush=True,
                )
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                del graphs, callbacks, graph


if __name__ == "__main__":
    main()
