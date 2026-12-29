"""Probe all finite nonnegative E4M3 scale bytes with one live K per dot."""

import argparse
from pathlib import Path

import torch
from common import ACT, MOE, SHAPES, append, device, digest, error, lesson

TOKENS = 128


def scales(code):
    """Decode a nonnegative E4M3FN number without the platform FP8 conversion."""
    exponent, fraction = code // 8, code % 8
    mantissa = torch.where(exponent == 0, fraction, fraction + 8)
    return torch.ldexp(mantissa.float(), exponent.clamp_min(1).int() - 10)


def fixture(shape, saturated, where="cuda"):
    """Two experts, one live slot, one live token channel and one live mid channel."""
    h, i, e, top = shape
    r = torch.arange(TOKENS, device=where)
    n = torch.arange(h, device=where)
    q = torch.arange(i // 16, device=where)
    b = torch.arange(i // 2, device=where)
    # Include the first and last values of both K dimensions and both halves
    # of a packed byte. Each active input maps to a different intermediate.
    source = r * (h - 1) // (TOKENS - 1)
    mid = r * (i - 1) // (TOKENS - 1)
    expert = (r & 1) * (e - 1)
    slot = r % top
    peak = 57344 if saturated else 448
    x = torch.zeros((TOKENS, h), device=where, dtype=torch.bfloat16)
    x[r, source] = (peak * (1 + r % 2)).bfloat16()
    ids = torch.full((TOKENS, top), -1, device=where, dtype=torch.int32)
    ids[r, slot] = expert.int()
    router = torch.ones_like(ids, dtype=torch.float32)
    coefficient = torch.where(r % 4 < 2, 0.5, -1.0)
    router[r, slot] = coefficient

    def empty(rows, cols):
        return torch.zeros((e, rows, cols), device=where, dtype=torch.uint8)

    w1, s1 = empty(2 * i, h // 2), empty(2 * i, h // 16)
    g1 = torch.ones(e, device=where)
    g1[-1] = 0.5
    up_code = (r + 63) % 127
    positive = (2 << (4 * (source % 2))).byte()
    negative = (10 << (4 * (source % 2))).byte()
    w1[expert, mid, source // 2] = positive
    w1[expert, i + mid, source // 2] = torch.where(r % 3 == 1, negative, positive)
    s1[expert, mid, source // 16] = 56
    s1[expert, i + mid, source // 16] = up_code.byte()

    w2, s2 = empty(h, i // 2), empty(h, i // 16)
    g2 = torch.full_like(g1, 2.0 ** (-8 if saturated else -24))
    g2[-1] *= 2
    for j in (0, e - 1):
        low = (n[:, None] + 3 * b + j) % 16
        high = (low + 5) % 16
        w2[j] = (low | high << 4).byte()
        s2[j] = ((n[:, None] // 16 + 31 * q + j) % 127).byte()

    # Derive the answer from coordinates, without reading the packed tensors.
    # The positive gate is large enough for both SiLU and GELU to return it.
    # For SiTU with caps 7, the smallest nonzero |up| is 112, so both
    # hyperbolic tangents saturate in FP32.
    sign = torch.where(r % 3 == 1, -1.0, 1.0)
    if saturated:
        amplitude = torch.where(up_code == 0, 0.0, 49.0)
    else:
        up = (peak * scales(up_code)).bfloat16().float()
        amplitude = (peak * up).bfloat16().float()
    byte = mid[:, None] // 2
    code = (n + 3 * byte + expert[:, None] + 5 * (mid[:, None] % 2)) % 16
    scale = (n // 16 + 31 * (mid[:, None] // 16) + expert[:, None]) % 127
    # Each row contains all 127 x 16 combinations within the first 2032
    # columns. Distinct codes 0 and 8 both represent zero.
    assert h >= 127 * 16
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=where)
    values = lut[code % 8] * torch.where(code >= 8, -1, 1)
    partial = (448.0 * sign[:, None]) * values * scales(scale)
    result = partial * g2[expert, None] * (amplitude[:, None] * (1.0 / 448.0))
    expected = (result * coefficient[:, None]).bfloat16()
    return (x, w1, w2, s1, s2, g1, g2, router, ids), expected


@torch.inference_mode()
def check(selector, model):
    args, expected = fixture(SHAPES[model], model == "Inkling")
    x, w1, w2, s1, s2, *tail = args
    typed = (
        x,
        w1,
        w2,
        s1.view(torch.float8_e4m3fn),
        s2.view(torch.float8_e4m3fn),
        *tail,
    )
    for power in range(14):
        label = f"{model}-m{1 << power}"
        kw = {"config": label, "activation": ACT.get(model, "silu")}
        raw = selector.moe_nvfp4(*args, **kw)
        fp8 = selector.moe_nvfp4(*typed, **kw)
        assert torch.equal(raw, fp8), label
        count = int((raw != expected).sum())
        print(label, count, "differ from scalar formula", flush=True)
        yield {
            "model": model,
            "preset": label,
            "tokens": TOKENS,
            "elements": expected.numel(),
            "different": count,
            "typed_equal": True,
            "check": error(raw, expected),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--models", nargs="+", choices=SHAPES, default=SHAPES)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    selector = lesson(args.lessons, 8)
    append(
        args.out,
        {
            "driver": digest(__file__),
            "device": device(),
            "selector": digest(selector.__file__),
        },
    )
    for model in args.models:
        for result in check(selector, model):
            append(args.out, result)


if __name__ == "__main__":
    main()
