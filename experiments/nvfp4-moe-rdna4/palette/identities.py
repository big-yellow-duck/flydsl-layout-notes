"""Exhaust all E4M3FN scale bytes and E2M1 nibbles on the CPU."""

import argparse
import json
from pathlib import Path

import torch

from palettes import LEVELS, MODES, prepare_palette, validate


def unpack(table):
    words = table.entries
    magnitudes = words[..., :2].contiguous().view(torch.float8_e4m3fn).float()
    return torch.cat((magnitudes, -magnitudes), dim=-1)


def same(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]))


def verify():
    keys = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    levels = torch.tensor(LEVELS, dtype=torch.float32)
    levels = torch.cat((levels, -levels))
    g1 = torch.tensor(
        [0.0, 1.0, -0.25, 1 / 128, 0.007192139, 0.0113241, 16.0, 2.0**-15]
    )
    g2 = torch.tensor([-0.0, 0.5, 1.25, -1 / 256, 0.0084189, 0.0175392, 32.0, 2.0**-18])
    factors = torch.cat((g1, g2))[:, None, None]
    table = {k: prepare_palette(g1, g2, k) for k in MODES[1:]}
    for v in table.values():
        validate(v, torch.device("cpu"), len(g1))
    # Multiplication by signed powers of two is exact throughout this grid.
    raw = keys[None, :, None] * levels
    expected = raw * factors
    p = table["split"]
    codes = unpack(p)
    both = p.entries.view(torch.float32)
    same(codes * both[..., 2:3] * factors, expected)
    same(codes * both[..., 3:4], (factors * keys[None, :, None]) * levels)
    same(
        table["scale"].entries[..., None] * levels,
        (factors * keys[None, :, None]) * levels,
    )
    same(both, table["folded"].entries.view(torch.float32))
    expert = table["expert"]
    same(
        (unpack(expert) * keys[None, :, None])
        * expert.entries.view(torch.float32)[..., 3:4],
        expected,
    )
    common = table["shared"]
    same(
        (unpack(common) * common.entries.view(torch.float32)[..., 2:3]) * factors,
        expected,
    )
    # E4M3FN has two NaN encodings. The other 254 codes include signed zeros.
    finite = raw[0, torch.isfinite(keys), :8]
    single = finite.to(torch.float8_e4m3fn).float()
    wrong = single != finite
    product = expected[:, torch.isfinite(keys), :8]
    naive = product.to(torch.float8_e4m3fn).float()
    # Failure examples include both missing mantissa precision and range.
    assert wrong.any() and (finite.abs() > 448).any() and (naive != product).any()
    return {
        "factors": len(factors),
        "nibbles": 16,
        "scale_bytes": 256,
        "finite_scale_bytes": int(torch.isfinite(keys).sum()),
        "entries_per_equation": expected.numel(),
        "direct_fp8_magnitude_total": finite.numel(),
        "direct_fp8_magnitude_changed": int(wrong.sum()),
        "direct_fp8_overflow": int((finite.abs() > 448).sum()),
        "direct_fp8_with_expert_total": product.numel(),
        "direct_fp8_with_expert_changed": int((naive != product).sum()),
        "bytes_per_expert": {
            k: tab.entries.nbytes // len(g1)
            for k, tab in table.items()
            if k != "shared"
        },
        "shared_bytes": common.entries.nbytes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = verify()
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
