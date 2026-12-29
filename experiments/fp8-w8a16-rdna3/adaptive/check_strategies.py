"""One-hot byte ownership and poisoned-row tests for the six strategy sweeps."""

from dataclasses import replace

import torch
from bench import SNAPSHOT, activations, projection
from grouped import Grouped
from strategies import candidates, direct, make_trial, matmul_fp8, prepare_grouped
from tuned import _SHARED, prepare_shared


def check(m, n, k, configs):
    codes = torch.arange(n * k).byte().reshape(n, k)
    codes[(codes & 127) == 127] = 0
    b = codes.cuda()
    packed = prepare_grouped(b)
    scales = 2.0 ** (torch.arange(n, device="cuda").float() % 5 - 2)
    x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
    # Exercise the complete final K8 suffix and cross several K16 boundaries.
    idx = (k - 1 - torch.arange(m, device="cuda")) % k
    x[torch.arange(m, device="cuda"), idx] = 1
    ref = (b.view(torch.float8_e4m3fn).float()[:, idx].T * scales).bfloat16()
    buf = torch.full((m * n + 32,), -99, dtype=x.dtype, device=x.device)
    y = buf[16:-16].view(m, n)
    for name, t in configs(packed.schedule(m)):
        w = make_trial(packed, t, m)
        assert w.data is packed.data
        for sign in (1, -1):
            y.fill_(float("nan"))
            matmul_fp8(x, w, scales * sign, out=y)
            torch.testing.assert_close(y, ref * sign, rtol=0, atol=0)
            assert (buf[:16] == -99).all().item() and (buf[-16:] == -99).all().item()
            if w.workspace:
                w.workspace.check()
        if k % 512:
            x[1, 0] = float("nan")
            matmul_fp8(x, w, scales, out=y)
            torch.testing.assert_close(y[0], ref[0], rtol=0, atol=0)
            assert y[1].isnan().all().item()
            x[1, 0] = 0
        print(name, m, n, k, "pass", flush=True)


def multirow(t):
    # Two physical M tiles, two independent N groups and two K blocks.
    tile = replace(
        direct(t, groups=2, splits=2), block_m=32, group_m=2, grid_split=True
    )
    yield "multirow-grid", tile
    yield "multirow-unrolled", replace(tile, grid_split=False, k_unroll=2)


def variants(t):
    yield "both", replace(direct(t), k_unroll=2, prefetch="both")
    yield "codes", replace(direct(t), prefetch="b", right_cache_modifier=2)
    yield "grid", replace(direct(t, groups=2), grid_split=True)
    yield "lds-grid", replace(t, split_k=2, grid_split=True, stage_k=32, stagger_k=0)
    for label, c in candidates("hybrid", t):
        if label in ("a32", "b32", "a32x2", "b32x2"):
            yield label, c


def check_dispatch():
    for key in ("qkvz", "qkv", "out"):
        b, s = projection(key, SNAPSHOT, 0)
        w = prepare_shared(b)
        previous = Grouped(**vars(w))
        assert previous.data is w.data
        for m in (1, 16, *range(17, 33), 33, 64, 128, 512):
            tile = w.schedule(m)
            if key == "qkvz" and 17 <= m <= 32:
                assert tile == _SHARED
            else:
                assert tile == previous.schedule(m)
            if m in (16, 17, 24, 32, 33, 64):
                x = activations(m, w.k, 8923 + m)
                y = matmul_fp8(x, w, s)
                ref = (x.float() @ b.float().T) * s
                torch.testing.assert_close(y.float(), ref, atol=0.0001, rtol=0.004)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    check_dispatch()
    for suffix in range(1, 8):
        check(23, 127, 1016 + suffix, lambda t: candidates("edge", t))
    check(29, 127, 1536, variants)
    check(61, 255, 1024, multirow)
    check(109, 255, 2048, lambda t: [("step", replace(t, operand_path="a_step"))])
    check(
        97,
        255,
        1024,
        lambda t: [
            (v, c) for v, c in candidates("hybrid", t) if v in ("a32x2", "b32x2")
        ],
    )
    check(
        4, 127, 3072, lambda t: [("dot", replace(t, k_unroll=2, left_cache_modifier=2))]
    )
    print("All strategy checks passed.")
