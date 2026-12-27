"""Tail, layout, scale and mixed-M tests. No checkpoint files required."""

import torch
from adaptive import LAYOUTS, matmul_fp8, prepare
from policy import MIXES, prepare_adaptive, prepare_panel, select_layout, select_panel


def check_shape(m, n, k, mode):
    b = torch.arange(n * k).byte().view(n, k)
    b[(b & 127) == 127] = 0
    b = b.cuda()
    w = prepare(b, mode)
    pn, pk = w.padded
    decoded = w.data.transpose(1, 2).reshape(pn, pk)
    assert torch.equal(decoded[:n, :k], b)
    assert not decoded[n:, :].count_nonzero().item()
    assert not decoded[:n, k:].count_nonzero().item()
    # Powers of two keep these one-hot references exactly representable.
    s = 2.0 ** (torch.arange(n, device="cuda").float() % 5 - 3)
    x = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
    idx = (k - 1 - torch.arange(m, device="cuda")) % k
    x[torch.arange(m), idx] = 1
    ref = (b.view(torch.float8_e4m3fn).float()[:, idx].T * s).bfloat16()
    buf = torch.full((m * n + 32,), -123, dtype=torch.bfloat16, device="cuda")
    out = buf[16:-16].view(m, n)
    assert matmul_fp8(x, w, s.view(n, 1), out=out) is out
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert (buf[:16] == -123).all().item() and (buf[-16:] == -123).all().item()
    if m >= 2 and k < pk:
        # An invalid K read from the previous row must never see the NaN.
        x[1, 0] = float("nan")
        matmul_fp8(x, w, s, out=out)
        torch.testing.assert_close(out[0], ref[0], rtol=0, atol=0)
        assert out[1].isnan().all().item()
    print(m, n, k, mode, w.schedule(m).name, "pass", flush=True)


def policy_checks():
    # The last K rounds to 5120. Selecting after padding would choose 32x128.
    for k, panel in ((1024, (32, 128)), (768, (32, 64)), (5100, (64, 64))):
        assert select_panel(65, k) == panel
        b = torch.zeros((65, k), device="cuda", dtype=torch.uint8)
        w = prepare_panel(b)
        assert w.layout == f"{panel[0]}x{panel[1]}"
        assert w.padded == (96 if panel[0] == 32 else 128, 5120 if k == 5100 else k)
    profile = {
        "shape": [65, 1024],
        "layouts": {"32x512": [96, 1024]},
        "cases": {"1": {"us": {"32x512": 1.0, "rows": 1.5}}},
    }
    assert select_layout(65, 1024, {1: 1}, profile=profile) == "32x512"
    assert (
        select_layout(65, 1024, {1: 1}, profile=profile, max_bytes=80 * 1024) == "rows"
    )
    assert select_layout(5130, 5100, {64: 1}, max_bytes=5136 * 5104) == "rows"
    for dims in [(1, 1), (257, 1981), (5130, 5100)]:
        for freq in MIXES.values():
            assert select_layout(*dims, freq) in LAYOUTS
    b = torch.zeros((17, 19), dtype=torch.uint8, device="cuda")
    weights = prepare_adaptive(b, {1: 2, 32: 1}, max_bytes=1024)
    assert weights.data.nbytes == 1024
    for m in (1, 32, 17, 2):
        x = torch.ones(m, 19, device="cuda", dtype=torch.bfloat16)
        assert (
            not matmul_fp8(x, weights, torch.ones((), device="cuda"))
            .count_nonzero()
            .item()
        )
    for args in [({}, 1024), ({0: 1}, 1024), ({1: 0}, 1024), ({1: 1}, 1023)]:
        try:
            prepare_adaptive(b, args[0], max_bytes=args[1])
        except ValueError:
            continue
        raise AssertionError(args)
    for code in (127, 255):
        b.fill_(code)
        try:
            prepare(b)
        except ValueError:
            continue
        raise AssertionError(code)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for case in [
        (1, 65, 1024, "32x128"),
        (32, 67, 768, "32x64"),
        (64, 71, 113, "64x64"),
        (8, 9, 1011, "32x512"),
        (1, 1, 1, "rows"),
        (9, 17, 15, "small"),
        (7, 127, 1021, "aligned"),
        (1, 1, 1024, "wide"),
        (31, 157, 128, "panel"),
        (17, 513, 511, "strip"),
        (129, 129, 251, "wide"),
        (65, 64, 127, "pitch"),
        (63, 131, 61, "rows"),
        (15, 41, 503, "wide"),
        (33, 9, 511, "wide"),
        (511, 255, 99, "panel"),
        (25, 9, 1, "aligned"),
    ]:
        check_shape(*case)
    for i in range(8):
        check_shape(3, 19 + i, 24 + i, "rows")
    check_shape(1025, 171, 235, "wide")
    check_shape(8, 3, 1001, "pitch")
    policy_checks()
    print("All adaptive checks passed.")
