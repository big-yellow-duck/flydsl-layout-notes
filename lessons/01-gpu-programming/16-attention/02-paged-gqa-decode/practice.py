"""Walk a paged KV cache with one wave per grouped-query attention head."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

WAVE_SIZE = 32
LOG2E = 1.4426950408889634


def _row_major(tensor, shape):
    return fx.make_view(
        fx.get_iter(tensor),
        fx.make_ordered_layout(shape, tuple(reversed(range(len(shape))))),
    )


def _wave_sum(value):
    for step in fx.range_constexpr(5):
        value = value + fx.shuffle_xor(value, 1 << step, WAVE_SIZE)
    return value


def _lane_view(row_view, lane):
    wave_tiles = fx.flat_divide(row_view, (WAVE_SIZE,))
    return fx.slice(wave_tiles, (lane, None))


@flyc.kernel
def _paged_gqa_decode(
    q: fx.Tensor,
    k_cache: fx.Tensor,
    v_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    POOL_PAGES: fx.Constexpr,
    PAGE_SIZE: fx.Constexpr,
    MAX_PAGES: fx.Constexpr,
):
    q_global_view = _row_major(q, (B, H, D))
    k_global_view = _row_major(k_cache, (POOL_PAGES, PAGE_SIZE, HV, D))
    v_global_view = _row_major(v_cache, (POOL_PAGES, PAGE_SIZE, HV, D))
    table_global_view = _row_major(page_table, (B, MAX_PAGES))  # noqa: F841 -- used by TODO 1
    out_global_view = _row_major(out, (B, H, D))

    head, batch = fx.block_idx.x, fx.block_idx.y
    kv_head = head // (H // HV)
    lane = fx.thread_idx.x
    query_row = fx.slice(q_global_view, (batch, head, None))
    query_source = _lane_view(query_row, lane)
    query_fragment = fx.make_fragment_like(query_source)
    scalar_copy = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    fx.copy(scalar_copy, query_source, query_fragment)

    maximum = fx.Float32(float("-inf"))
    denominator = fx.Float32(0)
    numerator = fx.make_rmem_tensor(D // WAVE_SIZE, fx.Float32)
    numerator.fill(0)
    for key_token in range(lengths[batch]):
        # Decode follows the logical sequence. Each request has its own table.
        logical_page = key_token // PAGE_SIZE  # noqa: F841 -- used by TODO 1
        page_offset = key_token % PAGE_SIZE
        # TODO 1. Look up this request's logical page.
        physical_page = None
        if physical_page is None:
            raise NotImplementedError("Fill in physical_page.")
        key_row = fx.slice(k_global_view, (physical_page, page_offset, kv_head, None))
        value_row = fx.slice(v_global_view, (physical_page, page_offset, kv_head, None))
        key_source = _lane_view(key_row, lane)
        value_source = _lane_view(value_row, lane)
        key_fragment = fx.make_fragment_like(key_source)
        value_fragment = fx.make_fragment_like(value_source)
        fx.copy(scalar_copy, key_source, key_fragment)
        fx.copy(scalar_copy, value_source, value_fragment)

        score = fx.Float32(0)
        for item in fx.range_constexpr(D // WAVE_SIZE):
            score = fx.fma(
                query_fragment[item].to(fx.Float32),
                key_fragment[item].to(fx.Float32),
                score,
            )
        score = _wave_sum(score) * (D**-0.5 * LOG2E)

        # TODO 2. Keep the larger of the current score and the old maximum.
        next_maximum = None
        if next_maximum is None:
            raise NotImplementedError("Fill in next_maximum.")
        previous_weight = fx.exp2(maximum - next_maximum)
        # TODO 3. Express the new score's weight in the new exponent frame.
        key_weight = None
        if key_weight is None:
            raise NotImplementedError("Fill in key_weight.")
        denominator = denominator * previous_weight + key_weight
        for item in fx.range_constexpr(D // WAVE_SIZE):
            numerator[item] = fx.fma(
                key_weight,
                value_fragment[item].to(fx.Float32),
                numerator[item] * previous_weight,
            )
        maximum = next_maximum

    output_row = fx.slice(out_global_view, (batch, head, None))
    output_destination = _lane_view(output_row, lane)
    output_fragment = fx.make_fragment_like(output_destination)
    for item in fx.range_constexpr(D // WAVE_SIZE):
        normalized = numerator[item] / fx.maximumf(denominator, fx.Float32(1))
        gate_logit = gate[batch, head, lane + item * WAVE_SIZE].to(fx.Float32)
        output_fragment[item] = (normalized / (1.0 + fx.exp2(-gate_logit * LOG2E))).to(
            fx.BFloat16
        )
    fx.copy(scalar_copy, output_fragment, output_destination)


@flyc.jit
def _launch_paged_gqa_decode(
    q: fx.Tensor,
    k_cache: fx.Tensor,
    v_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    POOL_PAGES: fx.Constexpr,
    PAGE_SIZE: fx.Constexpr,
    MAX_PAGES: fx.Constexpr,
    stream: fx.Stream,
):
    _paged_gqa_decode(
        q,
        k_cache,
        v_cache,
        page_table,
        lengths,
        gate,
        out,
        B,
        H,
        HV,
        D,
        POOL_PAGES,
        PAGE_SIZE,
        MAX_PAGES,
    ).launch(grid=(H, B, 1), block=(WAVE_SIZE, 1, 1), stream=stream)


def paged_gqa_decode(q, k_cache, v_cache, page_table, lengths, gate, *, out=None):
    """Attend to each request's live KV tokens and apply a sigmoid output gate.

    The cache uses (pool_pages, page_size, kv_heads, head_dim). The caller
    supplies in-range page IDs for every live token and lengths within the table.
    """
    if q.ndim != 3 or k_cache.ndim != 4 or page_table.ndim != 2:
        raise ValueError(
            "expected rank-three Q, rank-four KV, and a rank-two page table"
        )
    batch, heads, dim = q.shape
    pages, page_size, kv_heads, kv_dim = k_cache.shape
    if min(batch, heads, pages, page_size, kv_heads, page_table.shape[1]) <= 0:
        raise ValueError("the query, cache, and table must have positive dimensions")
    if dim not in (32, 64, 128, 256) or dim != kv_dim or heads % kv_heads:
        raise ValueError(
            "expected head dims of 32, 64, 128, or 256 and an integer GQA ratio"
        )
    if out is None:
        out = torch.empty_like(q)
    tensors = (
        ("q", q, q.shape, torch.bfloat16),
        ("k_cache", k_cache, k_cache.shape, torch.bfloat16),
        ("v_cache", v_cache, k_cache.shape, torch.bfloat16),
        ("page_table", page_table, (batch, page_table.shape[1]), torch.int32),
        ("lengths", lengths, (batch,), torch.int32),
        ("gate", gate, q.shape, torch.bfloat16),
        ("out", out, q.shape, torch.bfloat16),
    )
    for name, tensor, shape, dtype in tensors:
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous with shape {shape} and dtype {dtype}"
            )
        if not tensor.is_cuda or tensor.device != q.device:
            raise ValueError(f"{name} must be on the same ROCm device as q")
    stream = fx.Stream(torch.cuda.current_stream(q.device))
    _launch_paged_gqa_decode(
        q,
        k_cache,
        v_cache,
        page_table,
        lengths,
        gate,
        out,
        batch,
        heads,
        kv_heads,
        dim,
        pages,
        page_size,
        page_table.shape[1],
        stream,
    )
    return out


def _reference(q, k_cache, v_cache, page_table, lengths, gate):
    _, heads, dim = q.shape
    _, page_size, kv_heads, _ = k_cache.shape
    group = heads // kv_heads
    result = torch.zeros_like(q)
    for request, length in enumerate(lengths.tolist()):
        if length == 0:
            continue
        pages = page_table[request, : math.ceil(length / page_size)].long()
        keys = k_cache[pages].reshape(-1, kv_heads, dim)[:length].float()
        values = v_cache[pages].reshape(-1, kv_heads, dim)[:length].float()
        queries = q[request].float().view(kv_heads, group, dim)
        probabilities = (
            torch.einsum("hgd,lhd->hgl", queries, keys) * dim**-0.5
        ).softmax(-1)
        attended = torch.einsum("hgl,lhd->hgd", probabilities, values).view(heads, dim)
        result[request] = (attended * gate[request].float().sigmoid()).bfloat16()
    return result


def _fixtures(lengths, heads, kv_heads, dim, page_size, *, seed=12, poison_tail=True):
    device = "cuda"
    batch = len(lengths)
    rng = torch.Generator(device=device).manual_seed(seed)
    counts = [math.ceil(length / page_size) for length in lengths]
    pool_pages = sum(counts) + 1
    table = torch.full(
        (batch, max(1, max(counts))), -1, dtype=torch.int32, device=device
    )
    shuffled = torch.randperm(pool_pages - 1, device=device, generator=rng).int() + 1
    offset = 0
    for row, count in enumerate(counts):
        table[row, :count] = shuffled[offset : offset + count]
        offset += count
    q = torch.randn(
        (batch, heads, dim), device=device, dtype=torch.bfloat16, generator=rng
    )
    gate = torch.randn(q.shape, device=device, dtype=q.dtype, generator=rng)
    kv_shape = (pool_pages, page_size, kv_heads, dim)
    k = torch.randn(kv_shape, device=device, dtype=q.dtype, generator=rng)
    v = torch.randn(kv_shape, device=device, dtype=q.dtype, generator=rng)
    if poison_tail:
        k[0], v[0] = float("nan"), float("nan")
        for row, length in enumerate(lengths):
            if length % page_size:
                k[table[row, counts[row] - 1], length % page_size :] = float("nan")
                v[table[row, counts[row] - 1], length % page_size :] = float("nan")
    return q, k, v, table, torch.tensor(lengths, dtype=torch.int32, device=device), gate


def solve():
    args = _fixtures([9, 4, 0], heads=4, kv_heads=2, dim=32, page_size=4)
    expected = _reference(*args)
    output = torch.full_like(expected, float("nan"))
    paged_gqa_decode(*args, out=output)
    torch.cuda.synchronize()
    torch.testing.assert_close(output, expected, rtol=0.009, atol=0.002)
    assert output[2].count_nonzero().item() == 0
    return "3 requests match dense attention across shuffled pages, a tail, and an empty row"


if __name__ == "__main__":
    try:
        print(f"Exercise passed: {solve()}")
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
