"""Check finite byte rotation, exact widening and shared dot/WMMA readers."""

from dataclasses import replace

import torch
from adaptive import matmul_fp8
from rotation import COMPACT, candidates, prepare_fixed


def check_codes():
    raw = torch.arange(256, dtype=torch.uint8)
    raw = raw[(raw & 127) != 127]
    packed = prepare_fixed(raw[None, :].cuda(), "rotated")
    encoded = packed.data[0, 0, 0, : raw.numel()].cpu()
    recovered = (encoded & 128) | ((encoded & 63) << 1) | ((encoded >> 6) & 1)
    assert torch.equal(recovered, raw)
    # Compare bits so the sign of negative zero matters here.
    bits = ((encoded.int() & 0xBF) << 8) | ((encoded.int() & 64) << 1)
    decoded = bits.to(torch.int16).view(torch.float16).float() * 256.0
    expected = raw.view(torch.float8_e4m3fn).float()
    assert torch.equal(decoded.view(torch.int32), expected.view(torch.int32))
    for invalid in (127, 255):
        try:
            prepare_fixed(
                torch.tensor([[invalid]], device="cuda", dtype=torch.uint8), "rotated"
            )
        except ValueError:
            continue
        raise AssertionError("NaN accepted")


def check_readers(n, k, sizes):
    codes = torch.arange(n * k).byte().view(n, k)
    codes[(codes & 127) == 127] = 0
    b = codes.cuda()
    plain = prepare_fixed(b)
    packed = prepare_fixed(b, "rotated")
    assert (
        plain.data.shape == packed.data.shape
        and plain.data.nbytes == packed.data.nbytes
    )
    assert packed.data.shape[2:] == (8, 512)
    pn, pk = packed.padded
    stored = packed.data.transpose(1, 2).reshape(pn, pk)
    assert (
        not stored[n:].count_nonzero().item()
        and not stored[:, k:].count_nonzero().item()
    )
    s = 2.0 ** (torch.arange(n, device="cuda").float() % 5 - 2)
    for m in sizes:
        # Row zero hits the very last code. Vary the byte selected by every other row.
        x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
        idx = (k - 1 - torch.arange(m, device="cuda")) % k
        x[torch.arange(m, device="cuda"), idx] = 1
        ref = (b.view(torch.float8_e4m3fn).float()[:, idx].T * s).bfloat16()
        guard = torch.full((m * n + 32,), -99.0, dtype=x.dtype, device=x.device)
        y = guard[16:-16].view(m, n)
        variants = list(candidates(m, packed))
        if m == 512:
            variants.extend(COMPACT)
        for name in [*variants, "plain"]:
            w = plain if name == "plain" else replace(packed, variant=name)
            y.fill_(float("nan"))
            assert matmul_fp8(x, w, s[:, None], out=y) is y
            torch.testing.assert_close(y, ref, rtol=0, atol=0)
            assert (guard[:16] == -99).all().item() and (
                guard[-16:] == -99
            ).all().item()
        print("checked", m, n, k, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    check_codes()
    check_readers(257, 1021, (1, 17, 64))
    check_readers(128, 1024, (8, 16, 32, 64, 128, 256, 512))
    print("All rotation checks passed.")
