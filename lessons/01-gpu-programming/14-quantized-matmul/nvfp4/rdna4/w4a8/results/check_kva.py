"""Check KV-A geometry against a different tile with the same reduction order."""

import argparse
from pathlib import Path

import benchmark as b
import torch
from previous.config import select_schedule as prior
from previous.wmma import packed_wmma
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_schedule


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    n, k = 576, 7168
    torch.manual_seed(9588)
    layers, cols, ref = b.prepare(kernel, args.weights, n, k)
    layer = layers[0]
    for m in (
        128,
        129,
        160,
        191,
        224,
        225,
        255,
        256,
        257,
        304,
        384,
        447,
        448,
        449,
        511,
        512,
        513,
        575,
        576,
        577,
        608,
        609,
        641,
        769,
        897,
        960,
        961,
        1023,
        1024,
        1025,
        1152,
        1216,
        1217,
        1280,
        1281,
        1344,
        1408,
        1536,
        1537,
        1664,
        1695,
    ):
        x = torch.randn(m, k, device="cuda", dtype=b.BF16)
        q, scale = b.ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        out = kernel.apply_weights(layer, x)
        check = torch.empty_like(out)
        cfg = select_schedule(m, n, k)
        # The original M=128 register and M=1024 LDS paths have the
        # same four-way and two-way reductions as the new schedules.
        rows = {4: 128, 2: 1024, 1: m}[cfg.workgroup_split_k]
        packed_wmma(
            q,
            layer.weight,
            layer.weight_scale,
            layer.weight_global_scale.reshape(1),
            scale.flatten(),
            check,
            prior(rows, n, k),
        )
        assert torch.equal(check, out), m
        expected = (q.float() @ ref.T) * scale.reshape(m, 1)
        error = ((out[:, cols].float() - expected).norm() / expected.norm()).item()
        assert error < 0.005
        print("ok", m, n, k, error, flush=True)


if __name__ == "__main__":
    main()
