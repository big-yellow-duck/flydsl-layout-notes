"""Trace three gfx1151 cases with rocprofv3 --selected-regions."""

import ctypes
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from probe import control, capture
from rdna_linear import linear

roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
    for n, k in [(2048, 512), (8600, 2304), (12288, 2048)]:
        w, fn = control(n, k)
        x = torch.randn(8, k, dtype=w.dtype, device=w.device)
        for name, f in [
            ("baseline", lambda: fn(x)),
            ("selector", lambda: linear(x, w, lambda t, *args: fn(t))),
        ]:
            g, y = capture(f)
            roctx.roctxProfilerResume(0)
            roctx.roctxRangePushA(f"{name}-{n}".encode())
            for _ in range(3):
                g.replay()
                torch.cuda.synchronize()
            roctx.roctxRangePop()
            roctx.roctxProfilerPause(0)
