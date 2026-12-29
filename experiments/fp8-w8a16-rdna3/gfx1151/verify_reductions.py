"""Repeat GPU arithmetic on individually decoded, row-major BF16 dot products."""

import torch
import triton
import triton.language as tl


@triton.jit
def one_wmma(a, b, out, K: tl.constexpr):
    i = tl.program_id(0)
    # Repeat identical rows in a single wave. No staging, packing or swizzle.
    p = tl.arange(0, 16)
    acc = tl.full((16, 16), 0, tl.float32)
    for j in range(0, K, 16):
        x = tl.load(a + i * K + j + p)
        y = tl.load(b + i * K + j + p)
        lhs = tl.broadcast_to(x[None, :], 16, 16)
        rhs = tl.broadcast_to(y[:, None], 16, 16)
        acc = tl.dot(lhs, rhs, acc)
    offset = p[:, None] * 16 + p[None, :]
    tl.store(out + i + offset, acc, mask=offset == 0)


def wmma_result(a, b, cols, scale, tile):
    d, k = a.shape
    kstep = tile.stage_k
    split = tile.split_k
    indices = torch.arange(k, device=a.device).expand(d, k)
    if tile.stagger_k and k >= 16 * tile.stagger_k:
        offset = ((cols // tile.block_n) % 16) * tile.stagger_k
        indices = (indices + offset[:, None]) % k
    indices = indices.reshape(d, -1, split, kstep).transpose(1, 2).reshape(d, k)
    a = a.gather(1, indices).bfloat16()
    b = b.gather(1, indices).bfloat16()
    # The original selector has no intermediate FP32 reductions.
    span = getattr(tile, "accumulation_k", 0) or k // split
    assert k % (split * span) == 0
    count = k // (span * split)
    parts = a.new_empty((d, split, count), dtype=torch.float32)
    one_wmma[(parts.numel(),)](a, b, parts, span, num_warps=1, num_stages=1)
    sums = parts[:, :, 0]
    for j in range(1, count):
        sums = sums + parts[:, :, j]
    acc = sums[:, 0]
    for i in range(1, split):
        acc = acc + sums[:, i]
    return (acc * scale.float()).bfloat16().double()


@triton.jit
def one_dot(a, b, out, K: tl.constexpr):
    i = tl.program_id(0)
    lane = tl.arange(0, 32)
    x = tl.full((32,), 0, tl.float32)
    y = tl.full((32,), 0, tl.float32)
    for idx in range(0, K // 2, 256):
        for j in tl.static_range(4):
            offset = i * (K // 2) + idx + lane * 8 + j * 2
            x = tl.inline_asm_elementwise(
                "v_dot2_f32_bf16 $0, $1, $2, $3",
                constraints="=v,v,v,v",
                args=[tl.load(a + offset), tl.load(b + offset), x],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            y = tl.inline_asm_elementwise(
                "v_dot2_f32_bf16 $0, $1, $2, $3",
                constraints="=v,v,v,v",
                args=[tl.load(a + offset + 1), tl.load(b + offset + 1), y],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
    tl.store(out + i * 32 + lane, x + y)


def dot_result(a, b, scale):
    d, k = a.shape
    assert k % 512 == 0
    partial = torch.empty((d, 32), device=a.device, dtype=torch.float32)
    one_dot[(d,)](
        a.bfloat16().contiguous().view(torch.int32),
        b.bfloat16().contiguous().view(torch.int32),
        partial,
        k,
        num_warps=1,
        num_stages=1,
    )
    while partial.shape[1] > 1:
        partial = partial[:, ::2] + partial[:, 1::2]
    return (partial[:, 0] * scale.float()).bfloat16().double()


class ReductionAudit:
    """Check tolerance misses against two independent dot products."""

    def __init__(self, checked):
        self.checked = checked
        self.flagged = 0
        self.matched = 0
        self.outside_fp64 = 0
        self.max_error_over_abs_sum = 0.0
        self.extreme = {}

    def add(self, call, rows, columns, lhs, codes, scales, fp32, result, tile):
        """One decoded weight row per flagged output. Bound the working set."""
        assert 0 < rows.numel() <= 128
        w = codes.view(torch.float8_e4m3fn).float().double()
        terms = lhs.double() * w
        scale = scales.double()
        value = terms.sum(1) * scale
        absolute = terms.abs().sum(1) * scale.abs()
        naive = fp32.double()
        result = result.double()
        if tile.dot:
            independent = dot_result(lhs, w, scale)
        else:
            independent = wmma_result(lhs, w, columns, scale, tile)
        self.flagged += rows.numel()
        self.matched += (result == independent).sum().item()
        error = (result - value).abs()
        self.outside_fp64 += (error > 1e-4 + 0.004 * value.abs()).sum().item()
        conditioned = error / absolute.clamp_min(1e-300)
        self.max_error_over_abs_sum = max(
            self.max_error_over_abs_sum, conditioned.amax().item()
        )
        ratio = (result - naive).abs() / (1e-4 + 0.004 * naive.abs())
        worst = ratio.argmax().item()
        if ratio[worst].item() > self.extreme.get("ratio", 0):
            self.extreme = {
                "call": call,
                "row": rows[worst].item(),
                "column": columns[worst].item(),
                "ratio": ratio[worst].item(),
                "fp32": naive[worst].item(),
                "fp64": value[worst].item(),
                "bf16": result[worst].item(),
                "sum_abs": absolute[worst].item(),
                "independent": independent[worst].item(),
                "schedule": tile.name,
            }
        assert self.matched == self.flagged, self.extreme

    def record(self):
        return vars(self).copy()
