"""Replay the deployed lesson defaults on fresh activations and check every output."""

import argparse
import json
import os
import runpy
from dataclasses import asdict
from pathlib import Path

import torch
from review_pr_tuning import expected
from tune_measure import _checked, _decode_rows, _error_stats
from tune_pr_shapes import HERE, LESSON, PROJECTIONS, SHARDS, atomic_json, sha256


def checkpoint_tensor(directory, projection, kind, n, width, device, digests):
    path = directory / f"{projection}.{kind}.u8"
    if path.stat().st_size != n * width or sha256(path) != digests[kind]:
        raise ValueError(f"Checkpoint tensor differs from the tuning inputs in {path}")
    return (
        torch.from_file(str(path), size=n * width, dtype=torch.uint8)
        .view(n, width)
        .to(device)
    )


def check_full_output(a, packed, scales, out):
    sums = torch.zeros(3, dtype=torch.float64, device=a.device)
    activations = a.float()
    for start in range(0, len(packed), 512):
        cols = slice(start, start + 512)
        dense = _decode_rows(packed[cols], scales[cols])
        stats = _error_stats(out[:, cols], activations @ dense.T)
        sums[:2].add_(stats[:2])
        sums[2] = torch.maximum(sums[2], stats[2])
    return _checked(sums)


@torch.inference_mode()
def verify(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if torch.cuda.device_count() != 1:
        raise ValueError("Select one R9700 with HIP_VISIBLE_DEVICES")
    device = torch.device("cuda", 0)
    lesson = runpy.run_path(str(args.lesson))
    winners = json.loads(args.winners.read_text())
    configs = {tuple(w["shape"]): w["config"] for w in winners}
    shapes = {(m, *PROJECTIONS[name]) for name, m in expected()}
    if len(winners) != len(shapes) or set(configs) != shapes:
        raise ValueError("Expected one winner for each of the 88 pinned PR shapes")

    digests = {w["projection"]: w["identity"]["weights"] for w in winners}
    results = []
    for proj in SHARDS[args.shard]:
        n, k = PROJECTIONS[proj]
        packed = checkpoint_tensor(
            args.weights, proj, "weight", n, k // 2, device, digests[proj]
        )
        scales = checkpoint_tensor(
            args.weights, proj, "weight_scale", n, k // 32, device, digests[proj]
        )
        weights = lesson["prepare_lane_weights"](packed, scales)
        for m, _, _ in sorted(s for s in shapes if s[1:] == (n, k)):
            shape = m, n, k
            selected = lesson["default_config"](*shape, weights.folded, device)
            if asdict(selected) != configs[shape]:
                raise ValueError(
                    f"Deployed selector differs from measured winner at {shape}"
                )
            seed = 32853 + m
            generator = torch.Generator(device=device).manual_seed(seed)
            a = torch.randn(m, k, device=device, generator=generator).to(
                torch.float8_e4m3fn
            )
            out = lesson["matmul_mxfp4_lanes"](a, weights)
            accuracy = check_full_output(a, packed, scales, out)
            repeat = torch.empty_like(out)
            for _ in range(3):
                repeat.fill_(float("nan"))
                lesson["matmul_mxfp4_lanes"](a, weights, out=repeat)
                if not torch.equal(out, repeat):
                    raise AssertionError(
                        f"Outputs changed across identical launches at {shape}"
                    )
            results.append(
                {
                    "shape": shape,
                    "projection": proj,
                    "seed": seed,
                    "checked_values": out.numel(),
                    "physical_gpu": os.environ.get("HIP_VISIBLE_DEVICES"),
                    "entrypoint": args.lesson.name,
                    "identical_repeats": 3,
                    **accuracy,
                }
            )
            lesson["_workspace_for"].cache_clear()
            print(proj, m, accuracy, flush=True)
    atomic_json(args.output, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True, choices=(0, 1))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, default=LESSON)
    parser.add_argument(
        "--winners", type=Path, default=HERE / "aiter8835-gfx1201/winners.json"
    )
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
