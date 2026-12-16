"""Use a diagonal projection to check every K position of the eight-row kernel."""

import benchmark as b
import torch
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import select_activation

torch.manual_seed(27192)
kernel = b.Rdna4FlydslNvFp4LinearKernel(b.NvFp4LinearLayerConfig(use_a16=True))
with torch.inference_mode():
    for n, k in [(2048, 8192), (576, 7168), (5120, 2048)]:
        width, columns = select_activation(8, n, k)
        assert columns == 32
        col = torch.arange(n, device="cuda")
        values = torch.tensor([0.5, 1.0, 2.0, 4.0], device="cuda")
        group = torch.arange(k // 16, device="cuda")
        scales = values[(col[:, None] + group[None, :]) % 4].to(b.FP8)
        calls = 0
        for start in range(0, k, n):
            src = (col + start) % k
            wt = torch.zeros((n, k // 2), dtype=torch.uint8, device="cuda")
            wt[col, src // 2] = (2 << (4 * (src % 2))).byte()
            layer = torch.nn.Module()
            layer.weight = torch.nn.Parameter(wt, requires_grad=False)
            layer.weight_scale = torch.nn.Parameter(scales.clone(), requires_grad=False)
            layer.weight_global_scale = torch.ones((), device="cuda")
            kernel.process_weights_after_loading(layer)
            diag = values[(col + src // 16) % 4]
            for m in range(5, 9):
                for lane in range(4):
                    x = torch.randn(m, k, device="cuda", dtype=b.BF16)
                    x[0].zero_()
                    x[1].mul_(2**-16)
                    x[2].fill_(1.3671875)
                    x[2, 0] = 1.53125
                    x[3:, k - 4 * width + 8 * lane] = -64
                    q, s = b.ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                    ref = (q.float()[:, src] * diag * s.reshape(m, 1)).bfloat16()
                    actual = kernel.apply_weights(layer, x)
                    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
                    calls += 1
        print(n, k, calls, "exact", flush=True)
