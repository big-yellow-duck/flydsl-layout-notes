"""Replay each accepted route through the public selector with changed inputs."""

import torch
from rdna_linear import _routes, linear, select_config
from probe import capture, control
from vllm.config import VllmConfig, set_current_vllm_config


def fail(*args):
    raise AssertionError("unexpected fallback")


def noop(*args):
    return None


def check():
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    torch.manual_seed(8942)
    cases = []
    for key, spec in _routes().items():
        gpu, *dims = key.split("/")
        m, n, k, s = map(int, dims)
        assert select_config(gpu, m, n, k, s) == spec
        assert select_config(gpu, m, n, k, s + 1) is None
        assert select_config("gfx9999", m, n, k, s) is None
        if gpu == arch:
            cases.append((n, k, s, m))
    assert cases
    last = None
    worst = 0.0
    for index, (n, k, s, m) in enumerate(sorted(cases)):
        if last != (n, k):
            w, base = control(n, k)
            assert w.stride() == (s, 1)
            last = (n, k)
        x = torch.randn(m, k, device="cuda", dtype=w.dtype)
        assert linear(x, w, noop, x) is None
        assert linear(x.float(), w, noop) is None
        assert linear(x.unsqueeze(0), w, noop) is None
        if index == 0:
            cold = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cold):
                x.zero_()
                assert linear(x, w, noop) is None
        g, y = capture(lambda: linear(x, w, fail))
        x.normal_()
        y.fill_(float("nan"))
        g.replay()
        ref = base(x).float()
        err = float((y.float() - ref).norm() / ref.norm())
        assert err < 0.006, (n, k, m, err)
        worst = max(worst, err)
        del g, y, ref
    print(arch, "verified", len(cases), "max relative L2 vs control", worst)


if __name__ == "__main__":
    with torch.inference_mode(), set_current_vllm_config(VllmConfig()):
        check()
