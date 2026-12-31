import torch, vllm, time, traceback
from importlib.metadata import version
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.config import VllmConfig, set_current_vllm_config
from rdna_linear.dot import DotConfig, matmul_dot
from rdna_linear.local_k import LocalKConfig, matmul_local_k
from rdna_linear.projection import PrefetchConfig, matmul_prefetch


def control(n, k):
    layer = torch.nn.Module()
    w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    method = UnquantizedLinearMethod()
    method.process_weights_after_loading(layer)
    return layer.weight, lambda x: method.apply(layer, x)


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        y = fn()
    g.replay()
    torch.cuda.synchronize()
    return g, y


if __name__ == "__main__":
    print(
        torch.__version__,
        vllm.__version__,
        version("flydsl"),
        torch.cuda.get_device_properties(0),
    )
    torch.manual_seed(43)
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        for m, n, k in [(2, 12288, 2048), (4, 8600, 2304), (8, 2048, 4096)]:
            w, fn = control(n, k)
            x = torch.randn(m, k, device="cuda", dtype=w.dtype)
            print("case", m, n, k, w.stride())
            for f, c in [
                (matmul_prefetch, PrefetchConfig(stage_k=256)),
                (matmul_local_k, LocalKConfig()),
                (matmul_dot, DotConfig(cols=1)),
            ]:
                if n % 16 and f == matmul_local_k:
                    continue
                try:
                    g, y = capture(lambda: f(x, w, c))
                    x.normal_()
                    y.fill_(float("nan"))
                    g.replay()
                    ref = x.float() @ w.float().T
                    print(
                        f.__name__,
                        float((y.float() - ref).norm() / ref.norm()),
                        float((fn(x).float() - ref).norm() / ref.norm()),
                    )
                except Exception:
                    traceback.print_exc(limit=4)
