"""Validate intermediate shapes, including vLLM's fallback activation conversion."""

import argparse
from pathlib import Path

import benchmark as b
import torch
from compare import check_panel_order
from previous.config import select_schedule
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    interleave_local_k,
    select_activation,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
    for n, k, ms in [
        (544, 3072, [65, 97, 127]),
        (992, 6912, [66, 99, 128]),
        (2080, 6400, [9, 11, 15]),
        (5152, 7168, [9, 13, 16]),
        (6272, 7680, [9, 12, 15]),
        (4384, 9472, [17, 25, 31]),
        (5120, 14080, [18, 23, 32]),
        (4096, 8448, [11, 13, 15]),
        (8160, 32768, [1, 7, 15]),
        (2080, 32768, [17, 27, 31]),
    ]:
        torch.manual_seed(9771 + n + k)
        layers, cols, ref = b.prepare(kernel, args.weights, n, k)
        for m in ms:
            activation = select_activation(m, n, k)
            assert not activation or activation[1] == 0
            cfg = select_schedule(m, n, k, bf16_conversion=activation is not None)
            assert interleave_local_k(n, k, cfg)
            x = torch.randn(m, k, device="cuda", dtype=b.BF16)
            q, scales = b.ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            actual = kernel.apply_weights(layers[0], x)
            check_panel_order(layers[0], q, scales, actual, cfg)
            expected = (q.float() @ ref.T) * scales.reshape(m, 1)
            error = (
                (actual[:, cols].float() - expected).norm() / expected.norm()
            ).item()
            assert error < 0.005
            print("ok", m, n, k, error, flush=True)
        del layers, cols, ref


if __name__ == "__main__":
    main()
