"""Profile standalone graph dispatch only. Verify exact shared outputs separately."""

import ctypes
import json
from contextlib import nullcontext
import torch


def prepare(arch):
    if arch == "gfx1201":
        from sw_ordered import shared_fixed, shared_reference
        from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl as gemm

        x, w, g, d, *_ = shared_reference.inputs("cuda")

        @torch.compile(fullgraph=True, dynamic=False)
        def activate(z):
            l, r = z.chunk(2, dim=-1)
            return torch.nn.functional.silu(l) * r

        def stock():
            h = activate(gemm(x, w))
            s = torch.sigmoid(gemm(x, g))
            return h, s, s * gemm(h, d)

        def candidate(stagger):
            return shared_fixed.experts(x, w, g, d, swap=not stagger)
    else:
        assert arch == "gfx1151"
        from integration import shared
        from shared_determinism import m8_native, m8_variant

        x, w, g, d = m8_native.inputs()
        mod, _ = m8_variant.load()

        def stock():
            h = shared._hidden(x, w)
            s = shared._scale(x, g)
            return h, s, torch.ops.vllm.rocm_unquantized_gemm(h, d, None) * s

        def candidate(stagger):
            h, _ = mod.checked(True, (x, w, g), m8_native.make(True, stagger))
            s = shared._scale(x, g)
            return h, s, mod.checked(False, (h, d, s), m8_native.make(False))

    return (x, w, g, d), {
        "stock": stock,
        "native": lambda: candidate(True),
        "alternate": lambda: candidate(False),
    }


def trace(arch):
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    data, methods = prepare(arch)

    def refill():
        for t in data:
            t.normal_(std=0.1)

    refill()
    graphs = {}
    for name, fn in methods.items():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fn()
        graphs[name] = graph, result
    for j in range(3):
        refill()
        for name, (graph, ys) in graphs.items():
            for y in ys:
                y.fill_(float("nan"))
            torch.cuda.synchronize()
            roctx.roctxProfilerResume(0)
            roctx.roctxRangePushA(f"shared8/{arch}/{name}/{j}".encode())
            graph.replay()
            torch.cuda.synchronize()
            roctx.roctxRangePop()
            roctx.roctxProfilerPause(0)
            assert all(torch.isfinite(z).all() for z in ys)
            diffs = [
                int((a.view(torch.int16) != b.view(torch.int16)).sum())
                for a, b in zip(graphs["stock"][1], ys, strict=True)
            ]
            if name == "native":
                assert not any(diffs)
            print(
                json.dumps(
                    {"arch": arch, "mode": name, "repeat": j, "differences": diffs}
                ),
                flush=True,
            )


if __name__ == "__main__":
    torch.manual_seed(487312)
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    context = nullcontext()
    if arch == "gfx1151":
        from vllm.config import VllmConfig, set_current_vllm_config

        context = set_current_vllm_config(VllmConfig())
    with torch.inference_mode(), context:
        trace(arch)
