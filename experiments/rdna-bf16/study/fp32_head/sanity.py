"""Cross dtype, cache invalidation, tail and changed-input capture test."""

import torch
from .ops import resolve
from lab1151.rdna_linear.ops import resolve as bf16


@torch.inference_mode()
def test():
    torch.manual_seed(478724)
    for key, spec, rows in [
        ("dot", dict(cols=1, waves=2, unroll=2), 4),
        ("dot", dict(cols=2, waves=2, unroll=1, packed=1), 5),
        ("packed", dict(cols=1, waves=3, fold=0, fixed_k=1), 3),
        ("packed", dict(cols=2, waves=1, fold=1, fixed_k=1), 2),
        ("wmma", dict(group_tile_m=16, group_tile_n=32, stage_k=128, pad=-1), 4),
        (
            "wmma",
            dict(
                group_tile_m=32,
                group_tile_n=64,
                stage_k=128,
                waves_m=2,
                stages=2,
                pad=-1,
            ),
            32,
        ),
    ]:
        m, n, k = rows, 2016, 2304
        f, c = resolve(dict(kernel="head_" + key, **spec))
        g, d = bf16(dict(kernel="stream" if key == "wmma" else key, **spec))
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        graph = torch.cuda.CUDAGraph()
        for fun, cfg, typ in [
            (g, d, x.dtype),
            (f, c, torch.float32),
            (f, c, torch.float32),
            (g, d, x.dtype),
        ]:
            y = fun(x, w, cfg)
            assert y.dtype == typ
            ref = torch.mm(x, w.t(), out_dtype=torch.float32)
            rel = float((y.float() - ref).norm() / ref.norm())
            assert rel < (2e-5 if typ == torch.float32 else 0.003), (key, typ, rel)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = f(x, w, c)
        out.fill_(float("nan"))
        x.normal_()
        w.normal_()
        graph.replay()
        ref = x.float() @ w.float().T
        rel = float((out - ref).norm() / ref.norm())
        assert out.shape == (m, n) and out.dtype == torch.float32 and rel < 2e-5
        print(key, spec, "changed graph replay FP32 L2", rel, flush=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        test()
