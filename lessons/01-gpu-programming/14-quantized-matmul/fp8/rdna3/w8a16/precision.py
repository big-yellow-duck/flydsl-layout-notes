"""Measure the two W8A16 rounding conventions against a common FP32 reference."""

import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import torch
from fixtures import SNAPSHOT, activations, projection

SOLUTION = Path(__file__).parent / "03-dispatch/solution.py"


def compare(mm, weights, m, seed):
    energy = fused_error = resident_error = 0.0
    count = different = 0
    for offset, (b, scale) in enumerate(weights):
        a = activations(m, b.shape[1], seed + offset)
        ref = (a.float() @ b.float().T) * scale
        y = mm(a, b, scale)
        dense = (b.float() * scale).bfloat16()
        baseline = torch.mm(a, dense.T)
        torch.testing.assert_close(y.float(), ref, rtol=0.004, atol=0.0001)
        # Accumulate squared errors in FP64. Both results use the same denominator.
        energy += ref.square().sum(dtype=torch.float64).item()
        fused_error += (y.float() - ref).square().sum(dtype=torch.float64).item()
        resident_error += (
            (baseline.float() - ref).square().sum(dtype=torch.float64).item()
        )
        count += y.numel()
        different += (y != baseline).sum().item()
    return {
        "m": m,
        "elements": count,
        "different_bf16_values": different,
        "fused_relative_l2": math.sqrt(fused_error / energy),
        "resident_relative_l2": math.sqrt(resident_error / energy),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument(
        "--m",
        nargs="+",
        type=int,
        default=[1, 64, 384, 1024, 2048],
        help="Row counts for the accuracy check",
    )
    args = parser.parse_args()
    if min(args.m) <= 0:
        parser.error("row counts must be positive")
    torch.set_num_threads(4)
    mm = runpy.run_path(str(SOLUTION))["matmul_fp8"]
    seed = 619
    cases = []
    for name in ("out", "qkv", "qkvz"):
        weights = [projection(name, args.snapshot, i) for i in range(3)]
        for m in args.m:
            cases.append({"projection": name, **compare(mm, weights, m, seed)})
    report = {
        "arch": torch.cuda.get_device_properties(0).gcnArchName,
        "revision": args.snapshot.resolve().name,
        "kernel": hashlib.sha256(SOLUTION.read_bytes()).hexdigest(),
        "seeds": [seed + i for i in range(3)],
        "cases": cases,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
