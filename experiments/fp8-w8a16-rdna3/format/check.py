"""Check panel ordering, plane encoding and dot/WMMA tile ownership offline."""

import runpy

import torch
from fused import matmul_fp8
from prepare import repack
from standalone import LESSONS


def check():
    raw = runpy.run_path(str(LESSONS / "w8a16/03-dispatch/solution.py"))["matmul_fp8"]
    pack = runpy.run_path(str(LESSONS / "format/02-repack-panels/solution.py"))[
        "repack_fp8"
    ]
    torch.manual_seed(619)
    n, k = 256, 2048
    codes = torch.arange(n * k).byte().view(n, k)
    # Exercise every code in every position of a K16 vector.
    codes += torch.arange(n).byte()[:, None]
    b = codes.cuda()
    expected = codes.view(torch.float8_e4m3fn).float().bfloat16()
    hi, lo = repack(b, "planes")
    packed = lo.cpu().reshape(-1, 4)
    lows = torch.stack((packed & 240, packed << 4), dim=1).view(n, k)
    actual = torch.stack((lows, hi.cpu()), dim=-1).view(torch.bfloat16).reshape(n, k)
    finite = ~expected.isnan()
    assert torch.equal(actual.isnan(), ~finite)
    assert torch.equal(
        actual[finite].view(torch.int16), expected[finite].view(torch.int16)
    )
    panels, _ = repack(b, "panels")
    assert torch.equal(panels, pack(b).view(n, k))
    assert torch.equal(
        panels.view(n // 4, k // 64, 4, 64).transpose(1, 2).reshape(n, k), b
    )
    b[(b & 127) == 127] = 0
    per_channel = torch.arange(1, n + 1, device="cuda").float() / 256
    for kind in ("panels", "planes"):
        prepared = repack(b, kind)
        for m in (1, 7, 15, 31, 63, 128, 255):
            x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            expected = raw(x, b, per_channel)
            assert torch.equal(matmul_fp8(x, prepared, per_channel), expected), (
                kind,
                m,
            )
    print("Both repacks passed all byte and per-channel projection checks.")


if __name__ == "__main__":
    check()
