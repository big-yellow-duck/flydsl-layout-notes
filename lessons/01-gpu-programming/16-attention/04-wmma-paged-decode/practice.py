"""Project a page of K/V across a GQA group with RDNA3.5 WMMA."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

WAVE_SIZE = 32
TILE = 16
COPY_WIDTH = 8
REL_DIM = 16
LOG2E = 1.4426950408889634


@dataclass(frozen=True)
class PagedWMMAConfig:
    pages_per_split: int = 4
    keep_query: bool = False
    transpose_value: bool = False
    merge_lanes: int = 1
    clamp_loads: bool = False
    stage_key: bool = False


def _default_paged_config(batch, heads, kv_heads, dim, page_size, max_pages):
    if (heads, kv_heads, dim, page_size) != (24, 4, 256, 16):
        return PagedWMMAConfig()
    if batch == 1 and max_pages <= 64:
        return PagedWMMAConfig(4, merge_lanes=4, clamp_loads=True)
    if batch == 1 and max_pages <= 512 or batch > 1 and max_pages <= 64:
        return PagedWMMAConfig(16, merge_lanes=4, clamp_loads=True)
    pages_per_split = 64 if batch == 1 else 80
    return PagedWMMAConfig(
        pages_per_split, merge_lanes=4, clamp_loads=True, stage_key=True
    )


def _row_major(tensor, shape):
    order = tuple(reversed(range(len(shape))))
    return fx.make_view(fx.get_iter(tensor), fx.make_ordered_layout(shape, order))


def _row_slice(row, width, tile):
    divided = fx.flat_divide(row, (width,))
    return fx.slice(divided, (None, tile))


def _sum_half(value):
    for step in fx.range_constexpr(4):
        value = value + fx.shuffle_xor(value, 1 << step, WAVE_SIZE)
    return value


def _max_half(value):
    for step in fx.range_constexpr(4):
        value = fx.maximumf(value, fx.shuffle_xor(value, 1 << step, WAVE_SIZE))
    return value


def _sigmoid(logit):
    return 1.0 / (1.0 + fx.exp2(-logit.to(fx.Float32) * LOG2E))


def _gated(value, gate, has_sink):
    if has_sink:
        return (value * _sigmoid(gate)).to(fx.BFloat16)
    rounded_value = value.to(fx.BFloat16).to(fx.Float32)
    rounded_gate = _sigmoid(gate).to(fx.BFloat16).to(fx.Float32)
    return (rounded_value * rounded_gate).to(fx.BFloat16)


@flyc.kernel
def _append_kv_impl(
    new_k: fx.Tensor,
    new_v: fx.Tensor,
    k_cache: fx.Tensor,
    v_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    B: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    PAGES: fx.Constexpr,
    N: fx.Constexpr,
    MAX_PAGES: fx.Constexpr,
):
    key_global_view = _row_major(new_k, (B, HV, D))
    value_global_view = _row_major(new_v, (B, HV, D))
    key_cache_global_view = _row_major(k_cache, (PAGES, N, HV, D))
    value_cache_global_view = _row_major(v_cache, (PAGES, N, HV, D))
    page_table_global_view = _row_major(page_table, (B, MAX_PAGES))
    kv_head, request = fx.block_idx.x, fx.block_idx.y
    lane = fx.thread_idx.x
    position = lengths[request] - 1
    if (position >= 0) & (lane < D // COPY_WIDTH):
        physical_page = page_table_global_view[request, position // N]
        offset = position % N
        key_row = fx.slice(key_global_view, (request, kv_head, None))
        value_row = fx.slice(value_global_view, (request, kv_head, None))
        key_cache_row = fx.slice(
            key_cache_global_view, (physical_page, offset, kv_head, None)
        )
        value_cache_row = fx.slice(
            value_cache_global_view, (physical_page, offset, kv_head, None)
        )
        key_source = _row_slice(key_row, COPY_WIDTH, lane)
        value_source = _row_slice(value_row, COPY_WIDTH, lane)
        key_destination = _row_slice(key_cache_row, COPY_WIDTH, lane)
        value_destination = _row_slice(value_cache_row, COPY_WIDTH, lane)
        copy_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
        key_fragment, value_fragment = (
            fx.make_fragment_like(key_source),
            fx.make_fragment_like(value_source),
        )
        fx.copy(copy_atom, key_source, key_fragment)
        fx.copy(copy_atom, value_source, value_fragment)
        fx.copy(copy_atom, key_fragment, key_destination)
        fx.copy(copy_atom, value_fragment, value_destination)


@flyc.jit
def _launch_append_kv_impl(
    new_k: fx.Tensor,
    new_v: fx.Tensor,
    k_cache: fx.Tensor,
    v_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    B: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    PAGES: fx.Constexpr,
    N: fx.Constexpr,
    MAX_PAGES: fx.Constexpr,
    stream: fx.Stream,
):
    _append_kv_impl(
        new_k,
        new_v,
        k_cache,
        v_cache,
        page_table,
        lengths,
        B,
        HV,
        D,
        PAGES,
        N,
        MAX_PAGES,
    ).launch(grid=(HV, B, 1), block=(WAVE_SIZE, 1, 1), stream=stream)


@flyc.kernel
def _wmma_paged_decode(
    q: fx.Tensor,
    k_cache: fx.Tensor,
    v_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    partial: fx.Tensor,
    statistics: fx.Tensor,
    rel_query: fx.Tensor,
    rel_projection: fx.Tensor,
    sinks: fx.Tensor,
    new_k: fx.Tensor,
    new_v: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    PAGES: fx.Constexpr,
    N: fx.Constexpr,
    MAX_PAGES: fx.Constexpr,
    SPLITS: fx.Constexpr,
    PAGES_PER_SPLIT: fx.Constexpr,
    WINDOW: fx.Constexpr,
    REL_EXTENT: fx.Constexpr,
    KEEP_QUERY: fx.Constexpr,
    TRANSPOSE_VALUE: fx.Constexpr,
    CLAMP_LOADS: fx.Constexpr,
    APPEND_KV: fx.Constexpr,
    STAGE_KEY: fx.Constexpr,
    RELATIVE_COORDINATE: fx.Constexpr,
):
    GROUP = H // HV
    ROWS = (GROUP + 1) // 2
    CHANNEL_TILES = D // TILE
    VALUE_LDS_STRIDE = TILE + 8 if TRANSPOSE_VALUE else TILE
    q_global_view = _row_major(q, (B, H, D))
    k_global_view = _row_major(k_cache, (PAGES, N, HV, D))
    v_global_view = _row_major(v_cache, (PAGES, N, HV, D))
    page_table_global_view = _row_major(page_table, (B, MAX_PAGES))
    if fx.const_expr(REL_EXTENT > 0):
        rel_query_global_view = _row_major(rel_query, (B, H, REL_DIM))
        rel_projection_global_view = _row_major(rel_projection, (REL_DIM, REL_EXTENT))
    if fx.const_expr(APPEND_KV):
        new_k_global_view = _row_major(new_k, (B, HV, D))
        new_v_global_view = _row_major(new_v, (B, HV, D))
    out_global_view = _row_major(out, (B, H, D))
    partial_global_view, stats_global_view = partial, statistics
    if fx.const_expr(SPLITS > 1):
        partial_global_view = _row_major(partial, (B, H, SPLITS, D))
        stats_global_view = _row_major(statistics, (B, H, SPLITS, 2))

    @fx.struct
    class WaveStorage:
        value: fx.Array[fx.BFloat16, VALUE_LDS_STRIDE * D, 16]
        p_tile: fx.Array[fx.BFloat16, TILE * TILE, 16]

    lds = fx.SharedAllocator().allocate(WaveStorage).peek()
    if fx.const_expr(TRANSPOSE_VALUE):
        value_lds = lds.value.view(
            fx.make_layout((D, VALUE_LDS_STRIDE), (VALUE_LDS_STRIDE, 1))
        )
    else:
        value_lds = lds.value.view(fx.make_layout((TILE, D), (D, 1)))
    if fx.const_expr(STAGE_KEY):
        key_lds = lds.value.view(fx.make_layout((TILE, D), (D, 1)))
    probability_lds = lds.p_tile.view(fx.make_layout((TILE, TILE), (TILE, 1)))
    split, kv_head, request = fx.block_idx.x, fx.block_idx.y, fx.block_idx.z
    lane = fx.thread_idx.x
    lane_column, row_parity = lane % TILE, lane // TILE
    group_start = kv_head * GROUP
    length = lengths[request]
    first_key = fx.Int32(0)
    if fx.const_expr(WINDOW > 0):
        first_key = fx.max(length - WINDOW, 0)
    first_page = first_key // N + split * PAGES_PER_SPLIT
    last_page = fx.min(first_page + PAGES_PER_SPLIT, fx.ceildiv(length, N))

    mma = fx.make_mma_atom(fx.rocdl.WMMA(TILE, TILE, TILE, fx.BFloat16, fx.Float32))
    vector_copy = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    # The two half waves use identical A/B fragments. Each half produces
    # one parity of C's rows. Valid query registers stop at ROWS.
    q_row = fx.slice(
        q_global_view, (request, group_start + fx.min(lane_column, GROUP - 1), None)
    )

    def load_query(channel_tile, destination):
        source = _row_slice(q_row, TILE, channel_tile)
        if fx.const_expr(CLAMP_LOADS):
            fx.copy(vector_copy, source, destination)
        else:
            destination.fill(0)
            if lane_column < GROUP:
                fx.copy(vector_copy, source, destination)

    if fx.const_expr(KEEP_QUERY):
        q_registers = fx.make_rmem_tensor(
            fx.make_layout((TILE, CHANNEL_TILES), (1, TILE)), fx.BFloat16
        )
        for channel_tile in fx.range_constexpr(CHANNEL_TILES):
            q_destination = fx.slice(q_registers, (None, channel_tile))
            load_query(channel_tile, q_destination)

    if fx.const_expr(REL_EXTENT > 0):
        r_fragment = fx.make_rmem_tensor(TILE, fx.BFloat16)
        r_fragment.fill(0)
        if lane_column < GROUP:
            r_row = fx.slice(
                rel_query_global_view, (request, group_start + lane_column, None)
            )
            fx.copy(vector_copy, r_row, r_fragment)

    def read_values(value_page, page_token, key_base, value_token, value_vector):
        value_fragment = fx.make_rmem_tensor(COPY_WIDTH, fx.BFloat16)
        safe_token = value_token
        if fx.const_expr(CLAMP_LOADS):
            first_live = fx.max(first_key - key_base, 0)
            last_live = fx.min(length - key_base - 1, TILE - 1)
            safe_token = fx.min(fx.max(value_token, first_live), last_live)
        cached_value_row = fx.slice(value_page, (page_token + safe_token, None))
        value_row = cached_value_row
        if fx.const_expr(APPEND_KV):  # noqa: SIM102 -- keep the static feature guard
            if key_base + safe_token == length - 1:
                value_row = fx.slice(new_v_global_view, (request, kv_head, None))
        value_source = _row_slice(value_row, COPY_WIDTH, value_vector)
        if fx.const_expr(CLAMP_LOADS):
            fx.copy(vector_copy, value_source, value_fragment)
        else:
            value_index = key_base + value_token
            value_fragment.fill(0)
            if (value_index >= first_key) & (value_index < length):
                fx.copy(vector_copy, value_source, value_fragment)
        if fx.const_expr(APPEND_KV):  # noqa: SIM102 -- keep the static feature guard
            if key_base + value_token == length - 1:
                destination = _row_slice(cached_value_row, COPY_WIDTH, value_vector)
                fx.copy(vector_copy, value_fragment, destination)
        return value_fragment

    max_fragment = fx.make_rmem_tensor(ROWS, fx.Float32)
    sum_fragment = fx.make_rmem_tensor(ROWS, fx.Float32)
    numerator = fx.make_rmem_tensor((ROWS, CHANNEL_TILES), fx.Float32)
    max_fragment.fill(float("-inf"))
    sum_fragment.fill(0)
    numerator.fill(0)
    for logical_page in range(first_page, last_page):
        physical_page = page_table_global_view[request, logical_page]
        key_page = fx.slice(k_global_view, (physical_page, None, kv_head, None))
        value_page = fx.slice(v_global_view, (physical_page, None, kv_head, None))
        for tile in range(N // TILE):
            page_token = tile * TILE
            key_base = logical_page * N + page_token
            if (key_base + TILE > first_key) & (key_base < length):
                token = key_base + lane_column
                valid_key = (token >= first_key) & (token < length)
                scores = fx.make_rmem_tensor(TILE // 2, fx.Float32)
                scores.fill(0)
                key_column = lane_column
                if fx.const_expr(CLAMP_LOADS):
                    first_live = fx.max(first_key - key_base, 0)
                    last_live = fx.min(length - key_base - 1, TILE - 1)
                    key_column = fx.min(fx.max(lane_column, first_live), last_live)
                cached_key_row = fx.slice(key_page, (page_token + key_column, None))
                key_row = cached_key_row
                if fx.const_expr(STAGE_KEY):
                    for vector in fx.range_constexpr(
                        TILE * D // (WAVE_SIZE * COPY_WIDTH)
                    ):
                        index = lane + vector * WAVE_SIZE
                        key_token = index // (D // COPY_WIDTH)
                        channel_vector = index % (D // COPY_WIDTH)
                        safe_key = key_token
                        if fx.const_expr(CLAMP_LOADS):
                            safe_key = fx.min(fx.max(key_token, first_live), last_live)
                        cached_row = fx.slice(key_page, (page_token + safe_key, None))
                        projected_row = cached_row
                        if fx.const_expr(APPEND_KV):  # noqa: SIM102 -- keep the static feature guard
                            if key_base + safe_key == length - 1:
                                projected_row = fx.slice(
                                    new_k_global_view, (request, kv_head, None)
                                )
                        source = _row_slice(projected_row, COPY_WIDTH, channel_vector)
                        fragment = fx.make_rmem_tensor(COPY_WIDTH, fx.BFloat16)
                        if fx.const_expr(CLAMP_LOADS):
                            fx.copy(vector_copy, source, fragment)
                        else:
                            fragment.fill(0)
                            if (key_base + key_token >= first_key) & (
                                key_base + key_token < length
                            ):
                                fx.copy(vector_copy, source, fragment)
                        if fx.const_expr(APPEND_KV):  # noqa: SIM102 -- keep the static feature guard
                            if key_base + key_token == length - 1:
                                cache_destination = _row_slice(
                                    cached_row, COPY_WIDTH, channel_vector
                                )
                                fx.copy(vector_copy, fragment, cache_destination)
                        destination_row = fx.slice(key_lds, (key_token, None))
                        destination = _row_slice(
                            destination_row, COPY_WIDTH, channel_vector
                        )
                        fx.copy(vector_copy, fragment, destination)
                    fx.barrier()
                    key_row = fx.slice(key_lds, (lane_column, None))
                elif fx.const_expr(APPEND_KV):
                    if key_base + key_column == length - 1:
                        key_row = fx.slice(new_k_global_view, (request, kv_head, None))
                for channel_tile in fx.range_constexpr(CHANNEL_TILES):
                    if fx.const_expr(KEEP_QUERY):
                        q_fragment = fx.slice(q_registers, (None, channel_tile))
                    else:
                        q_fragment = fx.make_rmem_tensor(TILE, fx.BFloat16)
                        load_query(channel_tile, q_fragment)
                    k_fragment = fx.make_rmem_tensor(TILE, fx.BFloat16)
                    k_source = _row_slice(key_row, TILE, channel_tile)
                    if fx.const_expr(CLAMP_LOADS or STAGE_KEY):
                        fx.copy(vector_copy, k_source, k_fragment)
                    else:
                        k_fragment.fill(0)
                        if valid_key:
                            fx.copy(vector_copy, k_source, k_fragment)
                    if fx.const_expr(APPEND_KV and not STAGE_KEY):  # noqa: SIM102 -- keep the static feature guard
                        if (token == length - 1) & (row_parity == 0):
                            k_destination = _row_slice(
                                cached_key_row, TILE, channel_tile
                            )
                            fx.copy(vector_copy, k_fragment, k_destination)
                    fx.gemm(mma, scores, q_fragment, k_fragment, scores)

                if fx.const_expr(REL_EXTENT > 0):
                    relative_coordinate = RELATIVE_COORDINATE(length - 1, token)
                    distance = relative_coordinate[1]
                    rel_fragment = fx.make_rmem_tensor(TILE, fx.BFloat16)
                    rel_score = fx.make_rmem_tensor(TILE // 2, fx.Float32)
                    rel_fragment.fill(0)
                    rel_score.fill(0)
                    if valid_key & (distance < REL_EXTENT):
                        projection_column = fx.slice(
                            rel_projection_global_view, relative_coordinate
                        )
                        for channel in fx.range_constexpr(REL_DIM):
                            rel_fragment[channel] = projection_column[channel]
                    fx.gemm(mma, rel_score, r_fragment, rel_fragment, rel_score)

                old_weight = fx.make_rmem_tensor(ROWS, fx.Float32)
                for row in fx.range_constexpr(ROWS):
                    score = fx.Float32(float("-inf"))
                    if valid_key:
                        score = scores[row] * (D**-0.5 * LOG2E)
                        if fx.const_expr(REL_EXTENT > 0):
                            score = (
                                score
                                + rel_score[row].to(fx.BFloat16).to(fx.Float32) * LOG2E
                            )
                    # TODO 1. Combine the half-wave maximum with the running maximum.
                    next_maximum = None
                    if next_maximum is None:
                        raise NotImplementedError("Fill in next_maximum.")
                    old_weight[row] = fx.exp2(max_fragment[row] - next_maximum)
                    probability = fx.exp2(score - next_maximum)
                    max_fragment[row] = next_maximum
                    sum_fragment[row] = sum_fragment[row] * old_weight[row] + _sum_half(
                        probability
                    )
                    # TODO 2. Map the accumulator register and the half-wave to a query row.
                    query_row = None
                    if query_row is None:
                        raise NotImplementedError("Fill in query_row.")
                    probability_lds[query_row, lane_column] = probability.to(
                        fx.BFloat16
                    )

                # Store whole V rows in LDS. The epilogue of the tile reads
                # V columns for the second WMMA, without transposing global KV.
                if fx.const_expr(STAGE_KEY):
                    fx.barrier()

                if fx.const_expr(TRANSPOSE_VALUE):
                    pair_copy = fx.make_copy_atom(fx.UniversalCopy32b(), fx.BFloat16)
                    for vector in fx.range_constexpr(
                        TILE * D // (2 * WAVE_SIZE * COPY_WIDTH)
                    ):
                        vector_index = lane + vector * WAVE_SIZE
                        token_pair = vector_index // (D // COPY_WIDTH)
                        value_vector = vector_index % (D // COPY_WIDTH)
                        first = read_values(
                            value_page,
                            page_token,
                            key_base,
                            2 * token_pair,
                            value_vector,
                        )
                        second = read_values(
                            value_page,
                            page_token,
                            key_base,
                            2 * token_pair + 1,
                            value_vector,
                        )
                        for item in fx.range_constexpr(COPY_WIDTH):
                            pair = fx.make_rmem_tensor(2, fx.BFloat16)
                            pair[0], pair[1] = first[item], second[item]
                            channel_row = fx.slice(
                                value_lds, (value_vector * COPY_WIDTH + item, None)
                            )
                            destination = _row_slice(channel_row, 2, token_pair)
                            fx.copy(pair_copy, pair, destination)
                else:
                    for vector in fx.range_constexpr(
                        TILE * D // (WAVE_SIZE * COPY_WIDTH)
                    ):
                        vector_index = lane + vector * WAVE_SIZE
                        # TODO 3. Find the token row owned by this V copy vector.
                        value_token = None
                        if value_token is None:
                            raise NotImplementedError("Fill in value_token.")
                        value_vector = vector_index % (D // COPY_WIDTH)
                        value_fragment = read_values(
                            value_page, page_token, key_base, value_token, value_vector
                        )
                        value_row_lds = fx.slice(value_lds, (value_token, None))
                        value_destination = _row_slice(
                            value_row_lds, COPY_WIDTH, value_vector
                        )
                        fx.copy(vector_copy, value_fragment, value_destination)
                fx.barrier()

                p_fragment = fx.make_rmem_tensor(TILE, fx.BFloat16)
                p_source = fx.slice(
                    probability_lds, (fx.min(lane_column, GROUP - 1), None)
                )
                if fx.const_expr(CLAMP_LOADS):
                    fx.copy(vector_copy, p_source, p_fragment)
                else:
                    p_fragment.fill(0)
                    if lane_column < GROUP:
                        fx.copy(vector_copy, p_source, p_fragment)
                for channel_tile in fx.range_constexpr(CHANNEL_TILES):
                    channel = channel_tile * TILE + lane_column
                    v_fragment = fx.make_rmem_tensor(TILE, fx.BFloat16)
                    if fx.const_expr(TRANSPOSE_VALUE):
                        v_source = _row_slice(
                            fx.slice(value_lds, (channel, None)), TILE, 0
                        )
                        fx.copy(vector_copy, v_source, v_fragment)
                    else:
                        v_source = fx.slice(value_lds, (None, channel))
                        for key in fx.range_constexpr(TILE):
                            v_fragment[key] = v_source[key]
                    o_fragment = fx.make_rmem_tensor(TILE // 2, fx.Float32)
                    o_fragment.fill(0)
                    for row in fx.range_constexpr(ROWS):
                        o_fragment[row] = numerator[row, channel_tile] * old_weight[row]
                    fx.gemm(mma, o_fragment, p_fragment, v_fragment, o_fragment)
                    for row in fx.range_constexpr(ROWS):
                        numerator[row, channel_tile] = o_fragment[row]
                fx.barrier()

    for row in fx.range_constexpr(ROWS):
        local_head = 2 * row + row_parity
        if local_head < GROUP:
            head = group_start + local_head
            if fx.const_expr(SPLITS > 1):
                if lane_column == 0:
                    stats_global_view[request, head, split, 0] = max_fragment[row]
                    stats_global_view[request, head, split, 1] = sum_fragment[row]
                for channel_tile in fx.range_constexpr(CHANNEL_TILES):
                    channel = channel_tile * TILE + lane_column
                    partial_global_view[request, head, split, channel] = numerator[
                        row, channel_tile
                    ]
            else:
                denominator = sum_fragment[row]
                if fx.const_expr(REL_EXTENT > 0):
                    sink = sinks[request, head].to(fx.Float32) * LOG2E
                    # Avoid infinities for empty requests when forming the LSE.
                    norm = fx.Float32(0)
                    if denominator > 0.0:
                        norm = 1.0 / (denominator + fx.exp2(sink - max_fragment[row]))
                else:
                    norm = 1.0 / fx.maximumf(denominator, fx.Float32(1))
                for channel_tile in fx.range_constexpr(CHANNEL_TILES):
                    channel = channel_tile * TILE + lane_column
                    output_value = numerator[row, channel_tile] * norm
                    out_global_view[request, head, channel] = _gated(
                        output_value, gate[request, head, channel], REL_EXTENT > 0
                    )


@flyc.kernel
def _merge_wmma_paged_decode_impl(
    statistics: fx.Tensor,
    partial: fx.Tensor,
    sinks: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    SPLITS: fx.Constexpr,
    HAS_SINK: fx.Constexpr,
):
    stats_global_view = _row_major(statistics, (B, H, SPLITS, 2))
    part_global_view = _row_major(partial, (B, H, SPLITS, D))
    out_global_view = _row_major(out, (B, H, D))
    tile, head, request = fx.block_idx.x, fx.block_idx.y, fx.block_idx.z
    channel = tile * WAVE_SIZE + fx.thread_idx.x
    maximum = fx.Float32(float("-inf"))
    denominator = fx.Float32(0)
    if fx.const_expr(HAS_SINK):
        # The sink is one additional logit with a zero value vector.
        maximum = sinks[request, head].to(fx.Float32) * LOG2E
        denominator = fx.Float32(1)
    numerator = fx.Float32(0)
    for split in range(SPLITS):
        split_sum = stats_global_view[request, head, split, 1]
        if split_sum > 0.0:
            split_maximum = stats_global_view[request, head, split, 0]
            next_maximum = fx.maximumf(maximum, split_maximum)
            prev_weight = fx.exp2(maximum - next_maximum)
            split_weight = fx.exp2(split_maximum - next_maximum)
            denominator = denominator * prev_weight + split_sum * split_weight
            value = part_global_view[request, head, split, channel]
            numerator = fx.fma(split_weight, value, numerator * prev_weight)
            maximum = next_maximum
    value = numerator / fx.maximumf(denominator, fx.Float32(1))
    out_global_view[request, head, channel] = _gated(
        value, gate[request, head, channel], HAS_SINK
    )


@flyc.jit
def _launch_merge_wmma_paged_decode_impl(
    statistics: fx.Tensor,
    partial: fx.Tensor,
    sinks: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    SPLITS: fx.Constexpr,
    HAS_SINK: fx.Constexpr,
    stream: fx.Stream,
):
    _merge_wmma_paged_decode_impl(
        statistics, partial, sinks, gate, out, B, H, D, SPLITS, HAS_SINK
    ).launch(grid=(D // WAVE_SIZE, H, B), block=(WAVE_SIZE, 1, 1), stream=stream)


@flyc.kernel
def _merge_parallel_paged_decode_impl(
    statistics: fx.Tensor,
    partial: fx.Tensor,
    sinks: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    SPLITS: fx.Constexpr,
    HAS_SINK: fx.Constexpr,
    SPLIT_LANES: fx.Constexpr,
):
    CHANNEL_LANES = WAVE_SIZE // SPLIT_LANES
    stats_view = _row_major(statistics, (B, H, SPLITS, 2))
    part_view = _row_major(partial, (B, H, SPLITS, D))
    out_view = _row_major(out, (B, H, D))
    tile, head, request = fx.block_idx.x, fx.block_idx.y, fx.block_idx.z
    lane = fx.thread_idx.x
    split_lane = lane // CHANNEL_LANES
    channel_lane = lane % CHANNEL_LANES
    channel = 2 * (tile * CHANNEL_LANES + channel_lane)
    sink = fx.Float32(float("-inf"))
    if fx.const_expr(HAS_SINK):
        sink = sinks[request, head].to(fx.Float32) * LOG2E
    m = sink
    for group in range(fx.ceildiv(SPLITS, SPLIT_LANES)):
        split = group * SPLIT_LANES + split_lane
        if split < SPLITS:  # noqa: SIM102 -- guard the stats load
            if stats_view[request, head, split, 1] > 0.0:
                m = fx.maximumf(m, stats_view[request, head, split, 0])
    for step in fx.range_constexpr(SPLIT_LANES.bit_length() - 1):
        m = fx.maximumf(m, fx.shuffle_xor(m, CHANNEL_LANES << step, WAVE_SIZE))

    # A wave with no live split keeps zero numerator and mass.
    denominator = fx.Float32(0)
    first, second = fx.Float32(0), fx.Float32(0)
    pair_copy = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float32)
    for group in range(fx.ceildiv(SPLITS, SPLIT_LANES)):
        split = group * SPLIT_LANES + split_lane
        if split < SPLITS:
            split_mass = stats_view[request, head, split, 1]
            if split_mass > 0.0:
                score = stats_view[request, head, split, 0]
                weight = fx.exp2(score - m)
                denominator = fx.fma(weight, split_mass, denominator)
                row = fx.slice(part_view, (request, head, split, None))
                source = _row_slice(row, 2, channel // 2)
                fragment = fx.make_rmem_tensor(2, fx.Float32)
                fx.copy(pair_copy, source, fragment)
                first = fx.fma(weight, fragment[0], first)
                second = fx.fma(weight, fragment[1], second)
    for step in fx.range_constexpr(SPLIT_LANES.bit_length() - 1):
        xor = CHANNEL_LANES << step
        denominator += fx.shuffle_xor(denominator, xor, WAVE_SIZE)
        first += fx.shuffle_xor(first, xor, WAVE_SIZE)
        second += fx.shuffle_xor(second, xor, WAVE_SIZE)
    if split_lane == 0:
        if fx.const_expr(HAS_SINK):
            denominator += fx.exp2(sink - m)
        reciprocal = 1.0 / fx.maximumf(denominator, fx.Float32(1))
        out_view[request, head, channel] = _gated(
            first * reciprocal, gate[request, head, channel], HAS_SINK
        )
        out_view[request, head, channel + 1] = _gated(
            second * reciprocal, gate[request, head, channel + 1], HAS_SINK
        )


@flyc.jit
def _launch_merge_parallel_paged_decode_impl(
    statistics: fx.Tensor,
    partial: fx.Tensor,
    sinks: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    D: fx.Constexpr,
    SPLITS: fx.Constexpr,
    HAS_SINK: fx.Constexpr,
    SPLIT_LANES: fx.Constexpr,
    stream: fx.Stream,
):
    channels_per_tile = 2 * WAVE_SIZE // SPLIT_LANES
    _merge_parallel_paged_decode_impl(
        statistics,
        partial,
        sinks,
        gate,
        out,
        B,
        H,
        D,
        SPLITS,
        HAS_SINK,
        SPLIT_LANES,
    ).launch(
        grid=(D // channels_per_tile, H, B), block=(WAVE_SIZE, 1, 1), stream=stream
    )


@flyc.jit
def _launch_wmma_paged_decode(
    q: fx.Tensor,
    k_cache: fx.Tensor,
    v_cache: fx.Tensor,
    page_table: fx.Tensor,
    lengths: fx.Tensor,
    gate: fx.Tensor,
    out: fx.Tensor,
    partial: fx.Tensor,
    statistics: fx.Tensor,
    rel_query: fx.Tensor,
    rel_projection: fx.Tensor,
    sinks: fx.Tensor,
    new_k: fx.Tensor,
    new_v: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    PAGES: fx.Constexpr,
    N: fx.Constexpr,
    MAX_PAGES: fx.Constexpr,
    SPLITS: fx.Constexpr,
    PAGES_PER_SPLIT: fx.Constexpr,
    WINDOW: fx.Constexpr,
    REL_EXTENT: fx.Constexpr,
    KEEP_QUERY: fx.Constexpr,
    TRANSPOSE_VALUE: fx.Constexpr,
    CLAMP_LOADS: fx.Constexpr,
    APPEND_KV: fx.Constexpr,
    STAGE_KEY: fx.Constexpr,
    RELATIVE_COORDINATE: fx.Constexpr,
    stream: fx.Stream,
):
    _wmma_paged_decode(
        q,
        k_cache,
        v_cache,
        page_table,
        lengths,
        gate,
        out,
        partial,
        statistics,
        rel_query,
        rel_projection,
        sinks,
        new_k,
        new_v,
        B,
        H,
        HV,
        D,
        PAGES,
        N,
        MAX_PAGES,
        SPLITS,
        PAGES_PER_SPLIT,
        WINDOW,
        REL_EXTENT,
        KEEP_QUERY,
        TRANSPOSE_VALUE,
        CLAMP_LOADS,
        APPEND_KV,
        STAGE_KEY,
        RELATIVE_COORDINATE,
    ).launch(grid=(SPLITS, HV, B), block=(WAVE_SIZE, 1, 1), stream=stream)


def wmma_paged_decode(
    q,
    k_cache,
    v_cache,
    page_table,
    lengths,
    gate,
    *,
    out=None,
    config=None,
    window=0,
    rel_query=None,
    rel_projection=None,
    relative_coordinate=None,
    sinks=None,
    new_k=None,
    new_v=None,
    fuse_append=False,
):
    """Optionally append projected K/V and return a gated BF16 output per head."""
    if q.ndim != 3 or k_cache.ndim != 4 or page_table.ndim != 2:
        raise ValueError(
            "expected rank-three Q, rank-four KV, and a rank-two page table"
        )
    batch, heads, dim = q.shape
    pool_pages, page_size, kv_heads, kv_dim = k_cache.shape
    max_pages = page_table.shape[1]
    if min(batch, heads, kv_heads, pool_pages, max_pages) <= 0:
        raise ValueError("positive batch, head, and page counts are required")
    if (
        dim not in (32, 64, 128, 256)
        or kv_dim != dim
        or page_size not in (16, 32, 64, 128)
    ):
        raise ValueError(
            "expected an equal supported head dimension and page size in [16, 32, 64, 128]"
        )
    if heads % kv_heads or not 1 <= heads // kv_heads <= 8 or window < 0:
        raise ValueError(
            "expected an integer GQA ratio in [1, 8] and a nonnegative window"
        )
    if out is None:
        out = torch.empty_like(q)
    tensors = [
        ("q", q, q.shape, torch.bfloat16),
        ("k_cache", k_cache, k_cache.shape, torch.bfloat16),
        ("v_cache", v_cache, k_cache.shape, torch.bfloat16),
        ("page_table", page_table, (batch, max_pages), torch.int32),
        ("lengths", lengths, (batch,), torch.int32),
        ("gate", gate, q.shape, torch.bfloat16),
        ("out", out, q.shape, torch.bfloat16),
    ]
    if (new_k is None) != (new_v is None):
        raise ValueError("pass both new_k and new_v to append the current token")
    if new_k is not None:
        tensors += [
            ("new_k", new_k, (batch, kv_heads, dim), torch.bfloat16),
            ("new_v", new_v, (batch, kv_heads, dim), torch.bfloat16),
        ]
    extent = 0
    if rel_projection is not None:
        if rel_projection.ndim != 2 or rel_projection.shape[0] != REL_DIM:
            raise ValueError("relative projection must have shape (16, extent)")
        extent = rel_projection.shape[1]
        if (
            extent <= 0
            or rel_query is None
            or sinks is None
            or not callable(relative_coordinate)
        ):
            raise ValueError(
                "relative projection requires columns, a coordinate function, a relative query, and sinks"
            )
        tensors += [
            ("rel_query", rel_query, (batch, heads, REL_DIM), torch.bfloat16),
            ("rel_projection", rel_projection, (REL_DIM, extent), torch.bfloat16),
            ("sinks", sinks, (batch, heads), torch.bfloat16),
        ]
    elif rel_query is not None or sinks is not None or relative_coordinate is not None:
        raise ValueError("relative score inputs require a relative projection")
    for name, tensor, shape, dtype in tensors:
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous with shape {shape} and dtype {dtype}"
            )
        if not tensor.is_cuda or tensor.device != q.device:
            raise ValueError(f"{name} must be on the same ROCm device as q")
    aligned = (
        (q, k_cache, v_cache) if new_k is None else (q, k_cache, v_cache, new_k, new_v)
    )
    if any(tensor.data_ptr() % 16 for tensor in aligned):
        raise ValueError("Q and all K/V buffers must be 16-byte aligned")
    if config is None:
        config = _default_paged_config(
            batch, heads, kv_heads, dim, page_size, max_pages
        )
    if config.pages_per_split <= 0:
        raise ValueError("pages_per_split must be positive")
    if config.merge_lanes not in (1, 2, 4, 8, 16):
        raise ValueError("merge_lanes must be 1, 2, 4, 8, or 16")
    active_pages = (
        min(max_pages, math.ceil((window + page_size - 1) / page_size))
        if window
        else max_pages
    )
    splits = math.ceil(active_pages / config.pages_per_split)
    partial, statistics = out, out
    if splits > 1:
        partial = q.new_empty((batch, heads, splits, dim), dtype=torch.float32)
        statistics = q.new_empty((batch, heads, splits, 2), dtype=torch.float32)
    stream = fx.Stream(torch.cuda.current_stream(q.device))
    if new_k is not None and not fuse_append:
        _launch_append_kv_impl(
            new_k,
            new_v,
            k_cache,
            v_cache,
            page_table,
            lengths,
            batch,
            kv_heads,
            dim,
            pool_pages,
            page_size,
            max_pages,
            stream,
        )
    inline_append = new_k is not None and fuse_append
    _launch_wmma_paged_decode(
        q,
        k_cache,
        v_cache,
        page_table,
        lengths,
        gate,
        out,
        partial,
        statistics,
        rel_query if extent else q,
        rel_projection if extent else q,
        sinks if extent else q,
        new_k if inline_append else q,
        new_v if inline_append else q,
        batch,
        heads,
        kv_heads,
        dim,
        pool_pages,
        page_size,
        max_pages,
        splits,
        config.pages_per_split,
        window,
        extent,
        config.keep_query,
        config.transpose_value,
        config.clamp_loads,
        inline_append,
        config.stage_key,
        relative_coordinate if extent else False,
        stream,
    )
    if splits > 1 and config.merge_lanes == 1:
        _launch_merge_wmma_paged_decode_impl(
            statistics,
            partial,
            sinks if extent else q,
            gate,
            out,
            batch,
            heads,
            dim,
            splits,
            extent > 0,
            stream,
        )
    elif splits > 1:
        _launch_merge_parallel_paged_decode_impl(
            statistics,
            partial,
            sinks if extent else q,
            gate,
            out,
            batch,
            heads,
            dim,
            splits,
            extent > 0,
            config.merge_lanes,
            stream,
        )
    return out


def solve():
    generator = torch.Generator(device="cuda").manual_seed(3)

    def random(shape):
        return torch.randn(
            shape, dtype=torch.bfloat16, device="cuda", generator=generator
        )

    q, gate = random((2, 6, 32)), random((2, 6, 32))
    key_cache, value_cache = random((3, 16, 2, 32)), random((3, 16, 2, 32))
    table = torch.tensor([[2, 1], [-1, -1]], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([19, 0], dtype=torch.int32, device="cuda")
    key_cache[1, 3:], value_cache[1, 3:] = float("nan"), float("nan")
    k = (
        key_cache[table[0].long()]
        .reshape(-1, 2, 32)[:19]
        .float()
        .repeat_interleave(3, dim=1)
    )
    v = (
        value_cache[table[0].long()]
        .reshape(-1, 2, 32)[:19]
        .float()
        .repeat_interleave(3, dim=1)
    )
    weights = (torch.einsum("hd,lhd->hl", q[0].float(), k) * 32**-0.5).softmax(-1)
    expected = torch.zeros_like(q)
    attended = torch.einsum("hl,lhd->hd", weights, v)
    expected[0] = attended.bfloat16() * gate[0].sigmoid()
    for config in (
        PagedWMMAConfig(1),
        PagedWMMAConfig(2, keep_query=True),
        PagedWMMAConfig(1, transpose_value=True, merge_lanes=4),
        PagedWMMAConfig(1, merge_lanes=4, clamp_loads=True),
        PagedWMMAConfig(1, merge_lanes=4, clamp_loads=True, stage_key=True),
    ):
        output = wmma_paged_decode(
            q, key_cache, value_cache, table, lengths, gate, config=config
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=0.027, atol=0.004)
    current_k, current_v = random((2, 2, 32)), random((2, 2, 32))
    k[-1] = current_k[0].float().repeat_interleave(3, dim=0)
    v[-1] = current_v[0].float().repeat_interleave(3, dim=0)
    scores = torch.einsum("hd,lhd->hl", q[0].float(), k) * 32**-0.5
    attended = torch.einsum("hl,lhd->hd", scores.softmax(-1), v)
    expected[0] = attended.bfloat16() * gate[0].sigmoid()
    for fuse_append in (False, True):
        updated_keys, updated_values = key_cache.clone(), value_cache.clone()
        output = wmma_paged_decode(
            q,
            updated_keys,
            updated_values,
            table,
            lengths,
            gate,
            new_k=current_k,
            new_v=current_v,
            fuse_append=fuse_append,
            config=PagedWMMAConfig(1, merge_lanes=4, clamp_loads=True),
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=0.027, atol=0.004)
        torch.testing.assert_close(updated_keys[1, 2], current_k[0], rtol=0, atol=0)
        torch.testing.assert_close(updated_values[1, 2], current_v[0], rtol=0, atol=0)
    return "split and single-pass WMMA agree, including both cache append paths and an empty request"


if __name__ == "__main__":
    try:
        print(f"Exercise passed: {solve()}")
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
