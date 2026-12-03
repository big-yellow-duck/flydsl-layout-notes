"""Reuse paged K/V within a group and merge independent softmax partitions."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

WAVE_SIZE = 32
LOG2E = 1.4426950408889634


def _row_major(tensor, shape):
    order = tuple(reversed(range(len(shape))))
    return fx.make_view(fx.get_iter(tensor), fx.make_ordered_layout(shape, order))


def _wave_sum(value):
    for step in fx.range_constexpr(5):
        value = value + fx.shuffle_xor(value, 1 << step, WAVE_SIZE)
    return value


def _lane_view(row, lane):
    return fx.slice(fx.flat_divide(row, (WAVE_SIZE,)), (lane, None))


def _gated(value, logit):
    return (value / (1.0 + fx.exp2(-logit.to(fx.Float32) * LOG2E))).to(fx.BFloat16)


@flyc.kernel
def _split_paged_gqa(
    q: fx.Tensor,
    k_cache: fx.Tensor,
    v_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    partial: fx.Tensor,
    statistics: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    PAGES: fx.Constexpr,
    PAGE_SIZE: fx.Constexpr,
    MAX_PAGES: fx.Constexpr,
    SPLITS: fx.Constexpr,
    PAGES_PER_SPLIT: fx.Constexpr,
):
    GROUP = H // HV
    ITEM_COUNT = D // WAVE_SIZE
    q_global_view = _row_major(q, (B, H, D))
    k_global_view = _row_major(k_cache, (PAGES, PAGE_SIZE, HV, D))
    v_global_view = _row_major(v_cache, (PAGES, PAGE_SIZE, HV, D))
    table_global_view = _row_major(page_table, (B, MAX_PAGES))
    if fx.const_expr(SPLITS > 1):
        partial_global_view = _row_major(partial, (B, H, SPLITS, D))
        statistics_global_view = _row_major(statistics, (B, H, SPLITS, 2))
    else:
        out_global_view = _row_major(out, (B, H, D))

    split, kv_head, batch = fx.block_idx.x, fx.block_idx.y, fx.block_idx.z
    lane = fx.thread_idx.x
    first_head = kv_head * GROUP
    query_fragment = fx.make_rmem_tensor((GROUP, ITEM_COUNT), fx.Float32)
    numerator = fx.make_rmem_tensor((GROUP, ITEM_COUNT), fx.Float32)
    maximum = fx.make_rmem_tensor(GROUP, fx.Float32)
    denominator = fx.make_rmem_tensor(GROUP, fx.Float32)
    numerator.fill(0)
    maximum.fill(float("-inf"))
    denominator.fill(0)

    scalar_copy = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    for query_head in fx.range_constexpr(GROUP):
        query_row = fx.slice(q_global_view, (batch, first_head + query_head, None))
        query_source = _lane_view(query_row, lane)
        query_values = fx.make_fragment_like(query_source)
        fx.copy(scalar_copy, query_source, query_values)
        for item in fx.range_constexpr(ITEM_COUNT):
            query_fragment[query_head, item] = query_values[item].to(fx.Float32)

    length = lengths[batch]
    # TODO 1. Find this split's first logical page.
    first_page = None
    if first_page is None:
        raise NotImplementedError("Fill in first_page.")
    last_page = fx.min(first_page + PAGES_PER_SPLIT, fx.ceildiv(length, PAGE_SIZE))
    for logical_page in range(first_page, last_page):
        physical_page = table_global_view[batch, logical_page]
        key_page = fx.slice(k_global_view, (physical_page, None, kv_head, None))
        value_page = fx.slice(v_global_view, (physical_page, None, kv_head, None))
        live_tokens = fx.min(PAGE_SIZE, length - logical_page * PAGE_SIZE)
        for page_token in range(live_tokens):
            key_source = _lane_view(fx.slice(key_page, (page_token, None)), lane)
            value_source = _lane_view(fx.slice(value_page, (page_token, None)), lane)
            key_fragment = fx.make_fragment_like(key_source)
            value_fragment = fx.make_fragment_like(value_source)
            fx.copy(scalar_copy, key_source, key_fragment)
            fx.copy(scalar_copy, value_source, value_fragment)

            # Every query in the group uses the same K/V fragments. Each one
            # keeps its own maximum, denominator, and output numerator.
            for query_head in fx.range_constexpr(GROUP):
                score = fx.Float32(0)
                for item in fx.range_constexpr(ITEM_COUNT):
                    score = fx.fma(
                        query_fragment[query_head, item],
                        key_fragment[item].to(fx.Float32),
                        score,
                    )
                score = _wave_sum(score) * (D**-0.5 * LOG2E)
                next_maximum = fx.maximumf(maximum[query_head], score)
                prev_weight = fx.exp2(maximum[query_head] - next_maximum)
                key_weight = fx.exp2(score - next_maximum)
                denominator[query_head] = (
                    denominator[query_head] * prev_weight + key_weight
                )
                maximum[query_head] = next_maximum
                for item in fx.range_constexpr(ITEM_COUNT):
                    numerator[query_head, item] = fx.fma(
                        key_weight,
                        value_fragment[item].to(fx.Float32),
                        numerator[query_head, item] * prev_weight,
                    )

    for query_head in fx.range_constexpr(GROUP):
        head = first_head + query_head
        if fx.const_expr(SPLITS > 1):
            if lane == 0:
                statistics_global_view[batch, head, split, 0] = maximum[query_head]
                statistics_global_view[batch, head, split, 1] = denominator[query_head]
            partial_row = fx.slice(partial_global_view, (batch, head, split, None))
            partial_destination = _lane_view(partial_row, lane)
            partial_source = fx.slice(numerator, (query_head, None))
            partial_copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
            fx.copy(partial_copy, partial_source, partial_destination)
        else:
            output_row = fx.slice(out_global_view, (batch, head, None))
            output_destination = _lane_view(output_row, lane)
            output_fragment = fx.make_fragment_like(output_destination)
            reciprocal = 1.0 / fx.maximumf(denominator[query_head], fx.Float32(1))
            for item in fx.range_constexpr(ITEM_COUNT):
                logit = gate[batch, head, lane + item * WAVE_SIZE]
                output_fragment[item] = _gated(
                    numerator[query_head, item] * reciprocal, logit
                )
            fx.copy(scalar_copy, output_fragment, output_destination)


@flyc.kernel
def _merge_split_paged_gqa_impl(
    partial: fx.Tensor,
    statistics: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    SPLITS: fx.Constexpr,
):
    statistics_global_view = _row_major(statistics, (B, H, SPLITS, 2))
    partial_global_view = _row_major(partial, (B, H, SPLITS, D))
    output_global_view = _row_major(out, (B, H, D))
    head, batch = fx.block_idx.x, fx.block_idx.y
    lane = fx.thread_idx.x
    running_maximum = fx.Float32(float("-inf"))
    running_denominator = fx.Float32(0)
    merged = fx.make_rmem_tensor(D // WAVE_SIZE, fx.Float32)
    merged.fill(0)
    partial_copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    for split in range(SPLITS):
        split_denominator = statistics_global_view[batch, head, split, 1]
        if split_denominator > 0.0:
            split_maximum = statistics_global_view[batch, head, split, 0]
            next_maximum = fx.maximumf(running_maximum, split_maximum)
            running_weight = fx.exp2(running_maximum - next_maximum)
            # TODO 2. Rescale the incoming split using the merged maximum.
            split_weight = None
            if split_weight is None:
                raise NotImplementedError("Fill in split_weight.")
            running_denominator = (
                running_denominator * running_weight + split_denominator * split_weight
            )
            running_maximum = next_maximum
            partial_row = fx.slice(partial_global_view, (batch, head, split, None))
            partial_source = _lane_view(partial_row, lane)
            partial_fragment = fx.make_fragment_like(partial_source)
            fx.copy(partial_copy, partial_source, partial_fragment)
            for item in fx.range_constexpr(D // WAVE_SIZE):
                merged[item] = fx.fma(
                    split_weight, partial_fragment[item], merged[item] * running_weight
                )

    output_row = fx.slice(output_global_view, (batch, head, None))
    output_destination = _lane_view(output_row, lane)
    output_fragment = fx.make_fragment_like(output_destination)
    output_copy = fx.make_copy_atom(fx.UniversalCopy16b(), fx.BFloat16)
    reciprocal = 1.0 / fx.maximumf(running_denominator, fx.Float32(1))
    for item in fx.range_constexpr(D // WAVE_SIZE):
        logit = gate[batch, head, lane + item * WAVE_SIZE]
        output_fragment[item] = _gated(merged[item] * reciprocal, logit)
    fx.copy(output_copy, output_fragment, output_destination)


@flyc.jit
def _launch_merge_split_paged_gqa_impl(
    partial: fx.Tensor,
    statistics: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    SPLITS: fx.Constexpr,
    stream: fx.Stream,
):
    _merge_split_paged_gqa_impl(partial, statistics, gate, out, B, H, D, SPLITS).launch(
        grid=(H, B, 1), block=(WAVE_SIZE, 1, 1), stream=stream
    )


@flyc.jit
def _launch_split_paged_gqa(
    q: fx.Tensor,
    k_cache: fx.Tensor,
    v_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    partial: fx.Tensor,
    statistics: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    PAGES: fx.Constexpr,
    PAGE_SIZE: fx.Constexpr,
    MAX_PAGES: fx.Constexpr,
    SPLITS: fx.Constexpr,
    PAGES_PER_SPLIT: fx.Constexpr,
    stream: fx.Stream,
):
    _split_paged_gqa(
        q,
        k_cache,
        v_cache,
        page_table,
        lengths,
        gate,
        out,
        partial,
        statistics,
        B,
        H,
        HV,
        D,
        PAGES,
        PAGE_SIZE,
        MAX_PAGES,
        SPLITS,
        PAGES_PER_SPLIT,
    ).launch(grid=(SPLITS, HV, B), block=(WAVE_SIZE, 1, 1), stream=stream)


def split_paged_gqa(
    q, k_cache, v_cache, page_table, lengths, gate, *, pages_per_split=4, out=None
):
    """Decode from paged BF16 K/V and apply the output gate after combining splits."""
    if q.ndim != 3 or k_cache.ndim != 4 or page_table.ndim != 2:
        raise ValueError(
            "expected rank-three Q, rank-four KV, and a rank-two page table"
        )
    batch, heads, dim = q.shape
    pages, page_size, kv_heads, kv_dim = k_cache.shape
    max_pages = page_table.shape[1]
    if min(batch, heads, pages, page_size, kv_heads, max_pages, pages_per_split) <= 0:
        raise ValueError("query, cache, table, and split dimensions must be positive")
    if (
        dim not in (32, 64, 128, 256)
        or dim != kv_dim
        or heads % kv_heads
        or heads // kv_heads > 8
    ):
        raise ValueError(
            "use equal power-of-two head dims between 32 and 256 and a GQA ratio in [1, 8]"
        )
    if out is None:
        out = torch.empty_like(q)
    tensors = (
        ("q", q, q.shape, torch.bfloat16),
        ("k_cache", k_cache, k_cache.shape, torch.bfloat16),
        ("v_cache", v_cache, k_cache.shape, torch.bfloat16),
        ("page_table", page_table, (batch, max_pages), torch.int32),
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
    splits = math.ceil(max_pages / pages_per_split)
    partial, statistics = out, out
    if splits > 1:
        partial = q.new_empty((batch, heads, splits, dim), dtype=torch.float32)
        statistics = q.new_empty((batch, heads, splits, 2), dtype=torch.float32)
    stream = fx.Stream(torch.cuda.current_stream(q.device))
    _launch_split_paged_gqa(
        q,
        k_cache,
        v_cache,
        page_table,
        lengths,
        gate,
        out,
        partial,
        statistics,
        batch,
        heads,
        kv_heads,
        dim,
        pages,
        page_size,
        max_pages,
        splits,
        pages_per_split,
        stream,
    )
    if splits > 1:
        _launch_merge_split_paged_gqa_impl(
            partial, statistics, gate, out, batch, heads, dim, splits, stream
        )
    return out


def solve():
    generator = torch.Generator(device="cuda").manual_seed(84)

    def random(shape):
        return torch.randn(
            shape, dtype=torch.bfloat16, device="cuda", generator=generator
        )

    q, gate = random((3, 6, 32)), random((3, 6, 32))
    keys, values = random((6, 4, 2, 32)), random((6, 4, 2, 32))
    table = torch.tensor(
        [[5, 2, 1], [4, -1, -1], [-1, -1, -1]], dtype=torch.int32, device="cuda"
    )
    lengths = torch.tensor([9, 4, 0], dtype=torch.int32, device="cuda")
    keys[1, 1:], values[1, 1:] = float("nan"), float("nan")
    expected = torch.zeros_like(q)
    for batch, length in enumerate((9, 4)):
        pages = table[batch, : math.ceil(length / 4)].long()
        dense_k = (
            keys[pages].reshape(-1, 2, 32)[:length].float().repeat_interleave(3, dim=1)
        )
        dense_v = (
            values[pages]
            .reshape(-1, 2, 32)[:length]
            .float()
            .repeat_interleave(3, dim=1)
        )
        scores = torch.einsum("hd,lhd->hl", q[batch].float(), dense_k) * 32**-0.5
        full = torch.einsum("hl,lhd->hd", scores.softmax(-1), dense_v)
        expected[batch] = (full * gate[batch].float().sigmoid()).bfloat16()
    for pages_per_split in (1, 2, 3):
        output = split_paged_gqa(
            q, keys, values, table, lengths, gate, pages_per_split=pages_per_split
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=0.009, atol=0.002)
    return "three split widths agree with dense attention, including empty splits and a masked tail"


if __name__ == "__main__":
    try:
        print(f"Exercise passed: {solve()}")
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
