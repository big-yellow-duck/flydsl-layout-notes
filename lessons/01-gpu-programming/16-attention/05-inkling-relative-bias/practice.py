"""Decode an Inkling 2 Mini local layer with relative logits computed per tile."""

import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

WAVE = 32
REL_DIM = 16
CONV_WIDTH = 4
QK_CLIP = 22.627416997969522
REL_CLIP = 8.0
EPS = 1e-6


def _load_paged_lesson():
    path = Path(__file__).resolve().parents[1] / "04-wmma-paged-decode" / "solution.py"
    spec = importlib.util.spec_from_file_location("inkling_paged_wmma", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_paged = _load_paged_lesson()


@dataclass(frozen=True)
class InklingConfig:
    pages_per_split: int = 4
    keep_query: bool = False
    window: int = 1024
    transpose_value: bool = False
    merge_lanes: int = 1
    clamp_loads: bool = False
    stage_key: bool = False


def _default_inkling_config(batch, heads, kv_heads, dim, page_size):
    if (heads, kv_heads, dim, page_size) == (24, 8, 128, 16):
        return InklingConfig(
            min(32, 2 * batch), keep_query=True, merge_lanes=4, clamp_loads=True
        )
    return InklingConfig()


def _row_major(tensor, shape):
    order = tuple(reversed(range(len(shape))))
    return fx.make_view(fx.get_iter(tensor), fx.make_ordered_layout(shape, order))


def _sum_wave(value):
    for step in fx.range_constexpr(5):
        value = value + fx.shuffle_xor(value, 1 << step, WAVE)
    return value


def _clip_factor(sum_squares, threshold):
    return fx.minimumf(fx.Float32(1.0), threshold / (fx.sqrt(sum_squares) + EPS))


@flyc.kernel
def _inkling_prologue_impl(
    q: fx.Tensor,
    r: fx.Tensor,
    k: fx.Tensor,
    v: fx.Tensor,
    q_scale: fx.Tensor,
    r_scale: fx.Tensor,
    k_weight: fx.Tensor,
    v_weight: fx.Tensor,
    conv_cache: fx.Tensor,
    conv_table: fx.Tensor,
    key_cache: fx.Tensor,
    value_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    clipped_q: fx.Tensor,
    clipped_r: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    PAGES: fx.Constexpr,
    PAGE_SIZE: fx.Constexpr,
    CONV_PAGES: fx.Constexpr,
    CONV_CHANNELS: fx.Constexpr,
):
    q_view = _row_major(q, (B, H, D))
    r_view = _row_major(r, (B, H, REL_DIM))
    k_view = _row_major(k, (B, HV, D))
    v_view = _row_major(v, (B, HV, D))
    key_view = _row_major(key_cache, (PAGES, PAGE_SIZE, HV, D))
    value_view = _row_major(value_cache, (PAGES, PAGE_SIZE, HV, D))
    conv_view = _row_major(conv_cache, (CONV_PAGES, HV, CONV_WIDTH, CONV_CHANNELS))
    q_out_view = _row_major(clipped_q, (B, H, D))
    r_out_view = _row_major(clipped_r, (B, H, REL_DIM))

    task, request = fx.block_idx.x, fx.block_idx.y
    lane = fx.thread_idx.x
    if task < H:
        # One wave clips the scaled Q vector and its sixteen R channels.
        q_fragment = fx.make_rmem_tensor(D // WAVE, fx.Float32)
        q_squared = fx.Float32(0)
        for item in fx.range_constexpr(D // WAVE):
            channel = lane + item * WAVE
            value = q_view[request, task, channel].to(fx.Float32) * q_scale[
                task, channel
            ].to(fx.Float32)
            q_fragment[item] = value
            q_squared = fx.fma(value, value, q_squared)
        q_factor = _clip_factor(_sum_wave(q_squared), QK_CLIP)
        for item in fx.range_constexpr(D // WAVE):
            channel = lane + item * WAVE
            q_out_view[request, task, channel] = (q_fragment[item] * q_factor).to(
                fx.BFloat16
            )
        relative_channel = fx.Float32(0)
        if lane < REL_DIM:
            relative_channel = r_view[request, task, lane].to(fx.Float32) * r_scale[
                task, lane
            ].to(fx.Float32)
        # TODO 1. Compute the relative query's L2 clipping factor.
        r_factor = None
        if r_factor is None:
            raise NotImplementedError("Fill in r_factor.")
        if lane < REL_DIM:
            r_out_view[request, task, lane] = (relative_channel * r_factor).to(
                fx.BFloat16
            )
    else:
        position = lengths[request] - 1
        if position >= 0:
            stream_kind = (task - H) // HV
            head = (task - H) % HV
            projected, tap_weight, cache = k_view, k_weight, key_view
            if stream_kind == 1:
                projected, tap_weight, cache = v_view, v_weight, value_view
            conv_page = conv_table[request, position // CONV_WIDTH]
            attention_page = page_table[request, position // PAGE_SIZE]
            conv_fragment = fx.make_rmem_tensor(D // WAVE, fx.Float32)
            norm_squared = fx.Float32(0)
            for item in fx.range_constexpr(D // WAVE):
                channel = lane + item * WAVE
                current = projected[request, head, channel]
                conv_channel = stream_kind * D + channel
                accumulated = fx.Float32(0)
                for tap in fx.range_constexpr(CONV_WIDTH):
                    if fx.const_expr(tap == CONV_WIDTH - 1):
                        value = current.to(fx.Float32)
                    else:
                        # TODO 2. Translate the convolution tap to its earlier token position.
                        earlier = None
                        if earlier is None:
                            raise NotImplementedError("Fill in earlier.")
                        value = fx.Float32(0)
                        if earlier >= 0:
                            earlier_page = conv_table[request, earlier // CONV_WIDTH]
                            value = conv_view[
                                earlier_page, head, earlier % CONV_WIDTH, conv_channel
                            ].to(fx.Float32)
                    weight = tap_weight[head * D + channel, tap].to(fx.Float32)
                    accumulated = fx.fma(value, weight, accumulated)
                conv_view[conv_page, head, position % CONV_WIDTH, conv_channel] = (
                    current
                )
                value = (
                    (
                        (accumulated + current.to(fx.Float32))
                        * ((CONV_WIDTH + 1) ** -0.5)
                    )
                    .to(fx.BFloat16)
                    .to(fx.Float32)
                )
                conv_fragment[item] = value
                norm_squared = fx.fma(value, value, norm_squared)
            norm_squared = _sum_wave(norm_squared)
            factor = _clip_factor(norm_squared, QK_CLIP)
            if stream_kind == 1:
                factor = fx.rsqrt(norm_squared / D + EPS)
            for item in fx.range_constexpr(D // WAVE):
                channel = lane + item * WAVE
                cache[attention_page, position % PAGE_SIZE, head, channel] = (
                    conv_fragment[item] * factor
                ).to(fx.BFloat16)


@flyc.jit
def _launch_inkling_prologue_impl(
    q: fx.Tensor,
    r: fx.Tensor,
    k: fx.Tensor,
    v: fx.Tensor,
    q_scale: fx.Tensor,
    r_scale: fx.Tensor,
    k_weight: fx.Tensor,
    v_weight: fx.Tensor,
    conv_cache: fx.Tensor,
    conv_table: fx.Tensor,
    key_cache: fx.Tensor,
    value_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    clipped_q: fx.Tensor,
    clipped_r: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    PAGES: fx.Constexpr,
    PAGE_SIZE: fx.Constexpr,
    CONV_PAGES: fx.Constexpr,
    CONV_CHANNELS: fx.Constexpr,
    stream: fx.Stream,
):
    _inkling_prologue_impl(
        q,
        r,
        k,
        v,
        q_scale,
        r_scale,
        k_weight,
        v_weight,
        conv_cache,
        conv_table,
        key_cache,
        value_cache,
        page_table,
        lengths,
        clipped_q,
        clipped_r,
        B,
        H,
        HV,
        D,
        PAGES,
        PAGE_SIZE,
        CONV_PAGES,
        CONV_CHANNELS,
    ).launch(grid=(H + 2 * HV, B, 1), block=(WAVE, 1, 1), stream=stream)


def inkling_relative_decode(
    q,
    r,
    k,
    v,
    q_scale,
    r_scale,
    k_weight,
    v_weight,
    conv_cache,
    conv_table,
    key_cache,
    value_cache,
    page_table,
    lengths,
    gate,
    sinks,
    rel_projection,
    *,
    out=None,
    config=None,
):
    """Apply static convolution, append K/V, and decode one token per request.

    Requests own distinct live cache slots. Tables supply the live attention
    pages for the specified window and convolution pages for the four raw taps.
    """
    if q.ndim != 3 or key_cache.ndim != 4 or conv_cache.ndim != 4:
        raise ValueError("expected rank-three Q and rank-four paged caches")
    batch, heads, dim = q.shape
    pages, page_size, kv_heads, cache_dim = key_cache.shape
    conv_pages, conv_heads, conv_page_size, conv_channels = conv_cache.shape
    if dim not in (32, 64, 128, 256) or cache_dim != dim or conv_heads != kv_heads:
        raise ValueError("incompatible head dimensions or cache head counts")
    if conv_page_size != CONV_WIDTH or conv_channels < 2 * dim:
        raise ValueError("each convolution slot must have room for the K and V streams")
    if page_table.ndim != 2 or conv_table.ndim != 2 or lengths.shape != (batch,):
        raise ValueError("expected rank-two block tables and one length per request")
    if (
        min(
            pages,
            conv_pages,
            batch,
            heads,
            kv_heads,
            page_table.shape[1],
            conv_table.shape[1],
        )
        <= 0
    ):
        raise ValueError("expected positive batch, head, and page counts")
    tensors = (
        ("q", q, (batch, heads, dim)),
        ("r", r, (batch, heads, REL_DIM)),
        ("k", k, (batch, kv_heads, dim)),
        ("v", v, (batch, kv_heads, dim)),
        ("q_scale", q_scale, (heads, dim)),
        ("r_scale", r_scale, (heads, REL_DIM)),
        ("k_weight", k_weight, (kv_heads * dim, CONV_WIDTH)),
        ("v_weight", v_weight, (kv_heads * dim, CONV_WIDTH)),
        ("conv_cache", conv_cache, conv_cache.shape),
        ("key_cache", key_cache, key_cache.shape),
        ("value_cache", value_cache, key_cache.shape),
    )
    for name, tensor, shape in tensors:
        if (
            tensor.shape != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous BF16 with shape {shape}")
        if not tensor.is_cuda or tensor.device != q.device:
            raise ValueError(f"{name} must be on the same ROCm device as q")
    for table in (page_table, conv_table, lengths):
        if (
            table.shape[0] != batch
            or table.dtype != torch.int32
            or not table.is_contiguous()
            or table.device != q.device
        ):
            raise ValueError(
                "block tables and lengths must be contiguous int32 on the query device"
            )
    if config is None:
        config = _default_inkling_config(batch, heads, kv_heads, dim, page_size)
    if config.window <= 0:
        raise ValueError("this local-layer path needs a positive sliding window")
    clipped_q, clipped_r = torch.empty_like(q), torch.empty_like(r)
    stream = fx.Stream(torch.cuda.current_stream(q.device))
    _launch_inkling_prologue_impl(
        q,
        r,
        k,
        v,
        q_scale,
        r_scale,
        k_weight,
        v_weight,
        conv_cache,
        conv_table,
        key_cache,
        value_cache,
        page_table,
        lengths,
        clipped_q,
        clipped_r,
        batch,
        heads,
        kv_heads,
        dim,
        pages,
        page_size,
        conv_pages,
        conv_channels,
        stream,
    )
    plan = _paged.PagedWMMAConfig(
        config.pages_per_split,
        config.keep_query,
        config.transpose_value,
        config.merge_lanes,
        config.clamp_loads,
        config.stage_key,
    )
    # The coordinate function specializes the tile at compile time.
    # TODO 3. Select the projection column for these query and key positions.
    relative_coordinate = None
    if relative_coordinate is None:
        raise NotImplementedError("Fill in relative_coordinate.")
    return _paged.wmma_paged_decode(
        clipped_q,
        key_cache,
        value_cache,
        page_table,
        lengths,
        gate,
        out=out,
        config=plan,
        window=config.window,
        rel_query=clipped_r,
        rel_projection=rel_projection,
        relative_coordinate=relative_coordinate,
        sinks=sinks,
    )


def _reference(
    q,
    r,
    k,
    v,
    q_scale,
    r_scale,
    k_weight,
    v_weight,
    conv_cache,
    conv_table,
    key_cache,
    value_cache,
    page_table,
    lengths,
    gate,
    sinks,
    rel_projection,
    *,
    window=1024,
):
    def clip(x, threshold):
        return x * (threshold / (x.norm(dim=-1, keepdim=True) + EPS)).clamp(max=1)

    _, heads, dim = q.shape
    _, page_size, kv_heads, _ = key_cache.shape
    query = clip(q.float() * q_scale.float(), QK_CLIP).bfloat16().float()
    rel_query = clip(r.float() * r_scale.float(), REL_CLIP).bfloat16().float()
    conv_cache = conv_cache.clone()
    key_cache, value_cache = key_cache.clone(), value_cache.clone()
    output = torch.zeros_like(q)
    for request, length in enumerate(lengths.tolist()):
        if length == 0:
            continue
        pos = length - 1
        conv_page = int(conv_table[request, pos // CONV_WIDTH])
        kv_page = int(page_table[request, pos // page_size])
        for stream, (source, weight, cache) in enumerate(
            ((k, k_weight, key_cache), (v, v_weight, value_cache))
        ):
            start, end = stream * dim, (stream + 1) * dim
            history = []
            for earlier in range(pos - CONV_WIDTH + 1, pos):
                previous = torch.zeros_like(source[request])
                if earlier >= 0:
                    page = conv_table[request, earlier // CONV_WIDTH]
                    previous = conv_cache[page, :, earlier % CONV_WIDTH, start:end]
                history.append(previous)
            current = source[request]
            taps = torch.stack((*history, current), dim=-1).float()
            weight = weight.view(kv_heads, dim, CONV_WIDTH).float()
            convolved = ((taps * weight).sum(-1) + current.float()) * (
                CONV_WIDTH + 1
            ) ** -0.5
            convolved = convolved.bfloat16().float()
            if stream == 0:
                stored = clip(convolved, QK_CLIP)
            else:
                stored = convolved * torch.rsqrt(
                    convolved.square().mean(-1, keepdim=True) + EPS
                )
            cache[kv_page, pos % page_size] = stored.bfloat16()
            conv_cache[conv_page, :, pos % CONV_WIDTH, start:end] = current

        tokens = torch.arange(max(0, length - window), length, device=q.device)
        pages = page_table[request, tokens // page_size].long()
        keys = (
            key_cache[pages, tokens % page_size]
            .float()
            .repeat_interleave(heads // kv_heads, dim=1)
        )
        values = (
            value_cache[pages, tokens % page_size]
            .float()
            .repeat_interleave(heads // kv_heads, dim=1)
        )
        distance = length - 1 - tokens
        extent = rel_projection.shape[1]
        relative = (
            rel_query[request]
            @ rel_projection[:, distance.clamp(max=extent - 1)].float()
        )
        relative = relative.bfloat16().float().masked_fill(distance >= extent, 0)
        score = torch.einsum("hd,lhd->hl", query[request], keys) * dim**-0.5 + relative
        probabilities = torch.cat(
            (score, sinks[request, :, None].float()), dim=1
        ).softmax(-1)
        weighted = torch.einsum("hl,lhd->hd", probabilities[:, :-1], values)
        output[request] = (weighted * gate[request].float().sigmoid()).bfloat16()
    return output, conv_cache, key_cache, value_cache


def _fixtures(
    lengths,
    heads,
    kv_heads,
    dim,
    page_size,
    *,
    extent=1024,
    conv_channels=None,
    cache_window=None,
    seed=92,
):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    batch = len(lengths)

    def random(shape, scale=1):
        return (
            torch.randn(shape, device="cuda", generator=generator) * scale
        ).bfloat16()

    def pages(size, window):
        ends = [math.ceil(length / size) for length in lengths]
        starts = [
            max(0, length - window) // size if window is not None else 0
            for length in lengths
        ]
        total = sum(end - start for start, end in zip(starts, ends))
        table = torch.full(
            (batch, max(1, max(ends))), -1, dtype=torch.int32, device="cuda"
        )
        ids = torch.randperm(total, generator=generator, device="cuda").int() + 1
        offset = 0
        for row, (start, end) in enumerate(zip(starts, ends)):
            count = end - start
            table[row, start:end] = ids[offset : offset + count]
            offset += count
        return total + 1, table

    kv_pages, page_table = pages(page_size, cache_window)
    conv_pages, conv_table = pages(CONV_WIDTH, CONV_WIDTH)
    if conv_channels is None:
        conv_channels = 2 * dim
    return (
        random((batch, heads, dim)),
        random((batch, heads, REL_DIM), 0.5),
        random((batch, kv_heads, dim)),
        random((batch, kv_heads, dim)),
        random((heads, dim), 0.2) + 1,
        random((heads, REL_DIM), 0.2) + 1,
        random((kv_heads * dim, CONV_WIDTH), 0.2),
        random((kv_heads * dim, CONV_WIDTH), 0.2),
        random((conv_pages, kv_heads, CONV_WIDTH, conv_channels)),
        conv_table,
        random((kv_pages, page_size, kv_heads, dim)),
        random((kv_pages, page_size, kv_heads, dim)),
        page_table,
        torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        random((batch, heads, dim)),
        random((batch, heads)),
        random((REL_DIM, extent), 0.15),
    )


def solve():
    args = list(_fixtures([35, 2, 0], 6, 2, 32, 16, extent=20))
    # Position 18 is the first live key. Poison the first two rows of that
    # page and invalidate the preceding page to test exact window bounds.
    page = args[12][0, 1]
    args[10][page, :2], args[11][page, :2] = float("nan"), float("nan")
    args[12][0, 0] = -1
    expected = _reference(*args, window=17)
    output = inkling_relative_decode(*args, config=InklingConfig(1, False, 17))
    torch.cuda.synchronize()
    torch.testing.assert_close(output, expected[0], rtol=0.03, atol=0.005)
    torch.testing.assert_close(args[8], expected[1], rtol=0, atol=0)
    for actual, target in zip((args[10], args[11]), expected[2:]):
        torch.testing.assert_close(
            actual, target, rtol=0.009, atol=0.003, equal_nan=True
        )
    return "relative output and caches match for an unaligned window, a short request, and padding"


if __name__ == "__main__":
    try:
        print(f"Exercise passed: {solve()}")
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
