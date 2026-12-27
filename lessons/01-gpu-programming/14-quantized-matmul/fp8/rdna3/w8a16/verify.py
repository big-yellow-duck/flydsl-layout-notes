"""Exercise FP8 dispatch boundaries, per-channel scales and the output contract."""

import argparse
import itertools
import math
import runpy
from dataclasses import replace
from pathlib import Path

import flydsl.expr as fx
import torch


def check_rejections(mm):
    a = torch.ones((7, 64), device="cuda", dtype=torch.bfloat16)
    b = torch.zeros((64, 64), device="cuda", dtype=torch.uint8)
    s = torch.ones(64, device="cuda")
    shifted_a = torch.zeros((a.numel() + 1,), dtype=a.dtype, device=a.device)[
        1:
    ].view_as(a)
    shifted_b = torch.zeros((b.numel() + 1,), dtype=b.dtype, device=b.device)[
        1:
    ].view_as(b)
    args = [
        (a.float(), b, s),
        (shifted_a, b, s),
        (a, shifted_b, s),
        (a, b, s.cpu()),
        (a, b, torch.ones(128, device=a.device)[::2]),
        (a, b, s, a.clone().T.contiguous().T),
        (a, b.view(torch.float8_e4m3fnuz), s),
        (a, b.t(), s),
        (a, b, s.bfloat16()),
        (a, b, s[:3]),
        (a, b, s[:, None].T),
        (a, b[:-1], s[0]),
        (a[:0], b, s),
        (a, b[:, :-16].contiguous(), s),
        (a[:, :17].contiguous(), b[:, :17].contiguous(), s),
        (a.cpu(), b, s),
        (a, b, s, a),
        (a, b, s, a.float()),
        (a, b, s, a[:-1]),
    ]
    for x, y, scale, *out in args:
        try:
            mm(x, y, scale, out=out[0] if out else None)
        except (ValueError, TypeError):
            continue
        raise AssertionError(
            f"accepted invalid inputs {x.shape}, {y.shape}, {scale.shape}"
        )


def check_codes(mm):
    # Distribute 254 finite codes across all four byte positions. A single
    # NaN anywhere in B poisons its entire column, so test NaNs separately.
    a = torch.eye(256, dtype=torch.bfloat16)
    codes = torch.arange(256, dtype=torch.uint8)
    codes[(codes & 127) == 127] = 0
    b = torch.stack([codes.roll(j % 4) for j in range(64)])
    scales = torch.tensor([0.005], device="cuda")
    expected = (b.view(torch.float8_e4m3fn).float().T * scales.item()).bfloat16()
    actual = mm(a.cuda(), b.cuda(), scales)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    b[1, 4] = 127
    b[2, 5] = 255
    actual = mm(a.cuda(), b.cuda(), scales)
    expected[:, 1:3] = float("nan")
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)


def check_tails(mm):
    # The dot schedule pads the live rows to either four or eight. Exercise
    # the first and last lane in each half of a complete K1024 iteration.
    k, n = 1024, 64
    codes = torch.zeros((n, k), dtype=torch.uint8)
    columns = [0, 15, 16, 511, 512, 527, 1008, 1023]
    for channel in range(n):
        codes[channel, columns] = torch.arange(8, dtype=torch.uint8) + 4 * channel
    codes[(codes & 127) == 127] = 0
    codes[2, 15], codes[3, 1023] = 0x7F, 0xFF
    a = torch.eye(k, dtype=torch.bfloat16)[columns]
    expected = (a.float() @ codes.view(torch.float8_e4m3fn).float().T).bfloat16()
    scale = torch.ones((), device="cuda")
    a, codes = a.cuda(), codes.cuda()
    for m in (1, 3, 4, 5, 7, 8):
        out = torch.full((m + 2, n), -99, device="cuda", dtype=a.dtype)
        x = a[:m]
        y = out[1:-1]
        if m == 1:
            # A singleton dimension can have an arbitrary stride while contiguous.
            x = x.as_strided(x.shape, (1, 1))
            y = y.as_strided(y.shape, (1, 1))
        assert mm(x, codes, scale, out=y) is y
        torch.testing.assert_close(
            y.cpu(), expected[:m], rtol=0, atol=0, equal_nan=True
        )
        assert (out[[0, -1]] == -99).all().item()


def check_rows(mm, rows, n, k):
    # Non-power-of-two, individually scaled channels catch incorrect C lane mapping.
    gen = torch.Generator().manual_seed(91 + n + k)
    a = torch.randn(max(rows), k, generator=gen).bfloat16()
    b = (torch.randn(n, k, generator=gen) * 16).clamp(-448, 448).to(torch.float8_e4m3fn)
    s = torch.linspace(0.0001, 0.003, n)
    ref = (a.float() @ b.float().T) * s
    a, b, s = a.cuda(), b.cuda(), s.cuda()
    for i, m in enumerate(rows):
        buf = torch.full((m + 2, n), -99, dtype=torch.bfloat16, device=a.device)
        out = buf[1:-1]
        out.fill_(float("nan"))
        assert (
            mm(
                a[:m],
                b if i % 2 else b.view(torch.uint8),
                s if i % 2 else s[:, None],
                out=out,
            )
            is out
        )
        torch.testing.assert_close(out.cpu().float(), ref[:m], rtol=0.004, atol=0.0001)
        assert (buf[[0, -1]] == -99).all().item()
    print(f"Passed N={n} K={k} rows={rows}", flush=True)


def check_launch_tiles(module):
    """Check row grouping, complete vector copies and K coverage at branch edges."""
    ms = (
        1,
        4,
        5,
        8,
        9,
        16,
        17,
        32,
        33,
        64,
        65,
        128,
        129,
        256,
        257,
        384,
        512,
        513,
        1024,
        1025,
    )
    ns = (16, 48, 64, 128, 5120, 5136, 5184, 5248, 14336, 16384)
    ks = (16, 32, 48, 64, 96, 128, 192, 384, 512, 1024, 1920, 2048, 2176, 5120, 6144)
    selected = set()
    for m, n, k in itertools.product(ms, ns, ks):
        tile = module["_select_tile"](m, n, k)
        selected.add(tile)
        assert n % tile.block_n == 0
        assert math.ceil(m / tile.block_m) % tile.group_m == 0
        assert k % (tile.stage_k * tile.split_k) == 0
        threads = tile.threads_per_split
        assert tile.threads_per_block == threads * tile.split_k
        if tile.dot:
            assert tile.lds_mode == "none" and tile.lds_buffer_stages == 0
            assert m <= tile.block_m and tile.waves_n == tile.block_n
            assert tile.stage_k == 32 * 16 and k % (2 * tile.stage_k) == 0
            continue
        assert tile.lds_mode in ("padding", "swizzle")
        assert tile.lds_buffer_stages in (1, 2)
        if tile.stagger_k:
            assert tile.split_k == 1 and tile.stagger_k % tile.stage_k == 0
        assert tile.block_m % (16 * tile.waves_m) == 0
        assert tile.block_n % (16 * tile.waves_n) == 0
        assert tile.block_m * tile.stage_k % (8 * threads) == 0
        vectors = tile.block_n * tile.stage_k // 16
        assert vectors % min(threads, vectors) == 0
    presets = [v for v in module.values() if isinstance(v, module["Config"])]
    assert len(presets) == len(selected) and set(presets) == selected
    return selected


def check_lds_modes(module):
    """Change only LDS addressing on a two-slot tile and a four-part split."""
    stream = fx.Stream(torch.cuda.current_stream())
    gen = torch.Generator().manual_seed(301)
    for config, k in ((module["_SHORT"], 192), (module["_SPLIT32"], 1024)):
        m, n = 31, 64
        a = torch.randint(-4, 5, (m, k), generator=gen).bfloat16()
        b = torch.randint(-8, 9, (n, k), generator=gen).to(torch.float8_e4m3fn)
        scales = torch.arange(1, n + 1, dtype=torch.float32) / 64
        expected = (a.float() @ b.float().T) * scales
        a, codes, scales = a.cuda(), b.view(torch.uint8).cuda(), scales.cuda()
        storage = torch.full((m + 2, n), -99, dtype=a.dtype, device=a.device)
        out = storage[1:-1]
        for mode in ("baseline", "padding", "swizzle"):
            out.fill_(float("nan"))
            tile = replace(config, lds_mode=mode)
            module["_compile_tile"](a, codes, scales, out, stream, tile)
            actual = out.cpu()
            torch.testing.assert_close(
                actual.float(), expected, rtol=0.004, atol=0.0001
            )
            # Changing the LDS layout must preserve the WMMA reduction order.
            if mode == "baseline":
                baseline = actual
            else:
                torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
            assert (storage[[0, -1]] == -99).all().item()
        print(f"Passed {config.name} baseline, padding and swizzle", flush=True)


def check_tile_ownership(module):
    """Probe every K position without a floating-point reduction in the reference."""
    mm = module["matmul_fp8"]
    cache = module["_compiled"]
    # Each pair of row counts must reuse one compiled specialization. Include
    # both N64 and N128 alignments, all four K parts and each row grouping.
    probes = (
        (1, 4, 32, 1024),
        (5, 8, 32, 1024),
        (9, 16, 64, 384),
        (9, 16, 64, 1024),
        (17, 31, 64, 192),
        (17, 32, 64, 1024),
        (17, 32, 5248, 2048),
        (33, 64, 64, 1024),
        (33, 64, 5184, 512),
        (33, 64, 5248, 2048),
        (65, 127, 192, 256),
        (65, 128, 256, 512),
        (129, 256, 256, 2048),
        (257, 384, 256, 2048),
        (385, 512, 256, 2048),
        (897, 1024, 256, 2048),
        (1, 19, 48, 48),
        (1, 19, 48, 96),
    )
    remaining = check_launch_tiles(module)
    gen = torch.Generator().manual_seed(314)
    for first, m, n, k in probes:
        schedule = module["select_schedule"](m, n, k)
        assert module["select_schedule"](first, n, k) == schedule
        remaining.discard(module["_select_tile"](m, n, k))
        codes = torch.randint(256, (n, k), dtype=torch.uint8, generator=gen)
        codes[(codes & 127) == 127] = 0
        # A finite E4M3FN significand has at most four bits. Multiplying it
        # by at most 17 fits the eight BF16 bits exactly (15 * 17 = 255).
        # Period 17 also distinguishes columns separated by a WMMA tile.
        scales = (1 + torch.arange(n) % 17).float() / 64
        scaled = codes.view(torch.float8_e4m3fn).float().T * scales
        ref = scaled.bfloat16()
        assert torch.equal(ref.float(), scaled)
        b, s = codes.cuda(), scales.cuda()
        # A one in position k selects B[:, k] exactly. Rotate the columns so
        # even the lowest-M dot kernels exercise every lane and vector element.
        a = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
        guarded = torch.full((m + 2, n), -99, device=a.device, dtype=a.dtype)
        out = guarded[1:-1]
        mm(a[:first], b, s, out=out[:first])
        warm_cache = cache.copy()
        for start in range(0, k, m):
            columns = (torch.arange(m) + start) % k
            a.zero_().scatter_(1, columns[:, None].cuda(), 1.0)
            out.fill_(float("nan"))
            mm(a, b, s, out=out)
            torch.testing.assert_close(out.cpu(), ref[columns], rtol=0, atol=0)
        assert cache == warm_cache, (schedule, first, m)
        assert (guarded[[0, -1]] == -99).all().item()
        print(
            f"Passed {schedule} K={k} ownership and M={first} to {m} reuse", flush=True
        )
    assert not remaining, f"missing ownership probes for {remaining}"


def check_rounding(mm):
    # -52 * 21/64 is halfway between two BF16 numbers. A negative zero in
    # the other product of the pair can move the FP32 sum by one ulp on gfx1151.
    for k in (16, 1024):
        a = torch.zeros(1, k, dtype=torch.bfloat16, device="cuda")
        a[0, 0] = 1
        b = torch.zeros(16, k, dtype=torch.uint8, device="cuda")
        b[:, 0] = 0xE5
        b[1::2, 1] = 0x80
        scale = torch.tensor(21 / 64, device="cuda")
        result = mm(a, b, scale).float()
        ref = torch.full_like(result, -52 * 21 / 64)
        torch.testing.assert_close(result, ref, rtol=0.004, atol=0.0001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "solutions",
        type=Path,
        nargs="*",
        default=sorted(Path(__file__).parent.glob("[0-9][0-9]-*/solution.py")),
    )
    args = parser.parse_args()
    if not args.solutions:
        parser.error("no solution files found")
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        for path in args.solutions:
            print(path, flush=True)
            lesson = runpy.run_path(str(path))
            mm = lesson["matmul_fp8"]
            print(lesson["solve"]())
            check_rejections(mm)
            check_codes(mm)
            check_tails(mm)
            check_rounding(mm)
            if "_select_tile" in lesson:
                check_lds_modes(lesson)
                check_tile_ownership(lesson)
            check_rows(mm, [1, 9, 33, 129, 257], 144, 192)
            check_rows(mm, [16, 32, 48, 128, 257], 5184, 512)
            check_rows(mm, [64, 65, 257, 512, 1025], 5248, 2048)
            check_rows(mm, [1, 5, 17, 32, 65], 48, 80)
            check_rows(mm, [3, 16, 17, 64, 513], 16, 32)
            check_rows(
                mm,
                [
                    1,
                    2,
                    3,
                    4,
                    5,
                    7,
                    8,
                    9,
                    12,
                    15,
                    16,
                    17,
                    24,
                    31,
                    32,
                    33,
                    48,
                    63,
                    64,
                    65,
                    80,
                    95,
                    96,
                    97,
                    127,
                    128,
                    129,
                    191,
                    192,
                    255,
                    256,
                    257,
                    384,
                    511,
                    512,
                    513,
                    1024,
                    1025,
                ],
                512,
                1024,
            )
            check_rows(mm, [1, 8, 13, 16, 32, 64, 128, 256, 512, 1024], 5120, 6144)
            check_rows(mm, [1, 8, 13, 16, 32, 64, 128, 256, 512, 1024], 14336, 5120)


if __name__ == "__main__":
    main()
