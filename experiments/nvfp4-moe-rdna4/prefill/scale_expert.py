"""Move binary exponent restoration out of the output-element loop."""

import torch
from bias import encode
from positions import control


def validate():
    # Verify the shifted operands themselves and restoration over every
    # finite nonnegative NVFP4 block scale, including subnormals.
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    magnitudes = torch.cat((levels, -levels))
    raw = torch.arange(256, dtype=torch.int32)
    lo = ((raw << 2) & 28) | ((raw << 4) & 128)
    hi = ((raw >> 2) & 28) | (raw & 128)
    expected = (magnitudes / 64).to(torch.float8_e4m3fn).view(torch.uint8)
    scale = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    for code, indices in ((lo, raw % 16), (hi, raw // 16)):
        assert torch.equal(code.byte(), expected[indices])
        value = code.byte().view(torch.float8_e4m3fn).float()
        assert torch.equal(
            value[:, None] * scale * 64, magnitudes[indices, None] * scale
        )


def options(table, model, m):
    base = table[model, m][1]
    g, d, direct, post = control(base) or base
    for t in (g, d):
        if len(t) == 7 and t[6] & ((511 << 17) | (3 << 9) | (63 << 64) | (3 << 91)):
            return
    for method in (1, 2, 4, 5, 6, 7):
        a = encode(g, method)
        b = encode(d, method)
        if a != g:
            yield a, d, direct, post
        if b != d:
            yield g, b, direct, post
        if a != g and b != d:
            yield a, b, direct, post


if __name__ == "__main__":
    validate()
