"""Run directly on a gfx1201. No checkpoint or vLLM dependency."""

import torch
from skinny import Config, matmul_bf16


@torch.inference_mode()
def main():
    torch.manual_seed(879)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for m, n in ((1, 32), (5, 96), (16, 64), (17, 32), (31, 96), (32, 128)):
            a = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)
            w = torch.randn((n, 2048), device="cuda", dtype=a.dtype)
            y = matmul_bf16(a, w)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = matmul_bf16(a, w)
            for _ in range(2):
                a.normal_()
                w.normal_()
                y.fill_(float("nan"))
                graph.replay()
                ref = a.float() @ w.float().T
                assert y.shape == (m, n) and y.is_contiguous() and y.dtype == a.dtype
                torch.testing.assert_close(y.float(), ref, rtol=0.005, atol=0.005)
            print(f"M={m}, N={n} passed")
        for x, b, config in (
            (a[:0], w, None),
            (a, w[:-1], None),
            (a, w[:, :1024].contiguous(), None),
            (a, w.float(), None),
            (a, w, Config()),
            (a, w, Config(group_tile_m=32)),
            (a, w, Config(group_tile_m=32, stage_k=256, right_cache_modifier=7)),
        ):
            try:
                matmul_bf16(x, b, config)
            except ValueError:
                continue
            raise AssertionError("invalid input accepted")


if __name__ == "__main__":
    main()
