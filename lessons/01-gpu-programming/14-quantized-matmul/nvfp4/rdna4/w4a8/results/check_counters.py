"""Check split-K counter coverage and isolation on two streams with graph replay."""

import torch
from vllm.model_executor.kernels.linear.nvfp4.rdna4.activation import quantize_or_dot
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    activation_counter_count,
    select_activation,
    select_schedule,
)
from vllm.model_executor.kernels.linear.nvfp4.rdna4.wmma import packed_wmma
from vllm.model_executor.kernels.linear.nvfp4.rdna4_flydsl import (
    NvFp4LinearLayerConfig,
    Rdna4FlydslNvFp4LinearKernel,
)

torch.manual_seed(143)
with torch.inference_mode():
    kernel = Rdna4FlydslNvFp4LinearKernel(NvFp4LinearLayerConfig(use_a16=True))
    for n, k, m in [
        (5120, 8192, 33),
        (2048, 8192, 64),
        (5120, 6144, 64),
        (7168, 5120, 128),
    ]:
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda"),
            requires_grad=False,
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.rand((n, k // 16), device="cuda").to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        layer.weight_global_scale = torch.tensor(0.25, device="cuda")
        kernel.process_weights_after_loading(layer)
        cfg = select_schedule(m, n, k)
        width, cols = select_activation(m, n, k)
        count = activation_counter_count(cfg, m, n, k, width)
        assert count and not cols
        if m == 33:
            assert count > m * (k // width)
        state = []
        for _ in range(2):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            direct = kernel.apply_weights(layer, x)
            y = torch.empty_like(direct)
            ctr = x.new_full((count + 4,), -1, dtype=torch.int32)
            sc = layer.weight_global_scale.reshape(1)
            a, t = quantize_or_dot(
                x, layer.weight, layer.weight_scale, sc, y, width, cols, ctr[:count]
            )
            assert (ctr[:count] == 0).all() and (ctr[count:] == -1).all()
            packed_wmma(a, layer.weight, layer.weight_scale, sc, t, y, cfg)
            assert torch.equal(y, direct)
            stream = torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = kernel.apply_weights(layer, x)
            state.append((x, y, stream, graph, result))
        torch.cuda.synchronize()
        passed = []
        for i in range(64):
            for x, y, stream, graph, result in state:
                with torch.cuda.stream(stream):
                    scale = 1 if i % 2 else -1
                    x.neg_()
                    graph.replay()
                    passed.append((result == y * scale).all())
                    poison = x.new_full((count,), 0xFF, dtype=torch.int32)
                    del poison
                    passed.append((kernel.apply_weights(layer, x) == y * scale).all())
        torch.cuda.synchronize()
        assert torch.stack(passed).all()
        print(m, n, k, count, len(passed), "OK", flush=True)
