"""Compare lesson 07 and the fixed dense projections on the same gfx1151 stream."""

import json
import runpy
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch

ROOT = Path(__file__).resolve().parents[2]
LESSONS = ROOT / "lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna3/w4a16"
ROUNDS = 12
REPLAYS = 40


def capture(lesson, options, a, packed, scales, include_pack):
    repack = lesson["repack_mxfp4_weights"]
    gemm = lesson["matmul_mxfp4_repacked"]
    prepared = repack(packed, scales)
    out = torch.empty((a.shape[0], packed.shape[0]), dtype=a.dtype, device=a.device)

    def call():
        weights = repack(packed, scales) if include_pack else prepared
        gemm(a, weights, out=out, **options)

    for _ in range(3):
        call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        call()
    graph.replay()
    return graph, out, prepared


def measure(graph):
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / REPLAYS


def compare(branch, configs):
    new = runpy.run_path(str(next((LESSONS / branch).glob("08-*/solution.py"))))
    m, n, k = (new[x] for x in "MNK")
    torch.manual_seed(7)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    packed = torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8)
    scales = torch.randint(124, 130, (n, k // 32), device="cuda", dtype=torch.uint8)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(n, k)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    weights = levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
    weights *= (scales.float() - 127).exp2().repeat_interleave(32, dim=1)
    expected = (a.float() @ weights.T).bfloat16()
    result = {"shape": [m, n, k]}
    for scope in ("prepared", "checkpoint"):
        runs = {
            label: capture(lesson, options, a, packed, scales, scope == "checkpoint")
            for label, lesson, options in [*configs, ("08", new, {})]
        }
        for graph, out, _ in runs.values():
            torch.testing.assert_close(out, expected, rtol=0.016, atol=0.03125)
            measure(graph)
        timings = {key: [] for key in runs}
        keys = list(runs)
        for i in range(ROUNDS):
            order = keys[i % len(keys) :] + keys[: i % len(keys)]
            if (i // len(keys)) % 2:
                order.reverse()
            for key in order:
                timings[key].append(round(measure(runs[key][0]), 3))
        print(branch, scope, {key: median(v) for key, v in timings.items()}, flush=True)
        result[scope] = timings
        del runs
    return result


def main():
    baseline = runpy.run_path(str(LESSONS / "07-double-buffered-lds/solution.py"))
    config = baseline["Config"]
    cases = {
        "small": {
            "group_tile_m": 16,
            "group_tile_n": 32,
            "stage_k": 32,
            "waves_per_group_n": 1,
            "split_k": 4,
            "k_unroll": 2,
        },
        "medium": {
            "group_tile_m": 80,
            "group_tile_n": 32,
            "stage_k": 32,
            "waves_per_group_n": 1,
            "split_k": 1,
            "k_unroll": 2,
            "right_cache_modifier": 4,
            "b_lds_mode": "padding_swizzle",
        },
        "large": {
            "group_tile_m": 256,
            "group_tile_n": 128,
            "stage_k": 64,
            "waves_per_group_m": 2,
            "waves_per_group_n": 4,
            "split_k": 1,
            "k_unroll": 2,
            "left_in_registers": False,
            "right_cache_modifier": 6,
            "b_lds_mode": "padding_swizzle",
        },
    }
    results = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "flydsl": version("flydsl"),
        "replays": REPLAYS,
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for branch, params in cases.items():
            configs = [("07-1", baseline, {"config": config(**params)})]
            # Two 256x128 K64 stages exceed 64 KiB. Use K32 for double buffering.
            double = dict(params, lds_buffers=2, stage_k=32)
            configs.append(("07-2", baseline, {"config": config(**double)}))
            results[branch] = compare(branch, configs)
    path = LESSONS / "results/gfx1151-dense-branches.json"
    path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
