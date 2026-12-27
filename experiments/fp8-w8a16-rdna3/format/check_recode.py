"""Validate the PyTorch packing bitwise and exercise both fused readers on gfx11."""

import tempfile
from pathlib import Path

import torch
from recode import VARIANTS, build, prepare


def check_pairs():
    # Exhaust the two codes sharing a 16-bit word. Exercise both halfword lanes.
    codes = torch.arange(256, dtype=torch.uint8)
    a, b = torch.meshgrid(codes, codes, indexing="ij")
    raw = torch.stack((a, b, b, a), dim=-1).reshape(256, 1024)
    raw[(raw & 127) == 127] = 0
    s = torch.ones(())
    packed, scale = prepare("exact", raw, s)
    assert scale is s and packed.nbytes == raw.nbytes
    bits = packed.view(torch.int16).int() & 65535
    first = bits & 0xBF80
    second = ((bits & 63) << 8) | ((bits & 0x4040) << 1)
    pairs = torch.cat([part.view(-1, 2) for part in (first, second)], dim=1)
    values = (pairs.short().view(torch.float16).float() * 256).bfloat16().view_as(raw)
    expected = raw.view(torch.float8_e4m3fn).float().bfloat16()
    assert torch.equal(values.view(torch.int16), expected.view(torch.int16))
    for code in (127, 255):
        try:
            prepare("exact", torch.full((1, 16), code, dtype=torch.uint8), s)
        except ValueError:
            continue
        raise AssertionError("accepted NaN")
    return raw


def check_gpu(raw, root):
    b = raw.cuda()
    scales = torch.arange(1, 257, device="cuda").float() / 256
    ref = build("raw", root)
    torch.manual_seed(619)
    # Identity rows select every position in one K16 vector, including subnormals.
    eye = torch.zeros(16, 1024, device="cuda", dtype=torch.bfloat16)
    eye[:, :16] = torch.eye(16, device="cuda")
    xs = [
        torch.randn((m, 1024), device="cuda", dtype=torch.bfloat16)
        for m in (1, 7, 31, 63, 129, 513)
    ]
    xs.append(eye)
    targets = [ref(x, b, scales) for x in xs]
    assert torch.equal(
        targets[-1], (b[:, :16].view(torch.float8_e4m3fn).float().T * scales).bfloat16()
    )
    for name in (
        *VARIANTS[1:],
        "bridge",
        "raw_128_64",
        "bridge_128_64",
        "exact_128_64",
    ):
        fn = build(name, root)
        p, s = prepare(name, b, scales)
        assert p.nbytes == b.nbytes
        for x, target in zip(xs, targets, strict=True):
            actual = fn(x, p, s)
            assert torch.equal(actual, target), (name, x.shape)
        print(name, "passed", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory() as root:
        check_gpu(check_pairs(), Path(root))
