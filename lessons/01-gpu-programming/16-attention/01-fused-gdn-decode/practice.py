"""Fuse Qwen's short convolution, FP32 delta update, and gated RMSNorm."""

from contextlib import nullcontext
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.kernel_function import CompilationContext

WAVE_SIZE = 32
LOG2E = 1.4426950408889634


@dataclass(frozen=True)
class FusedGDNConfig:
    threads: int = 256
    key_lanes: int = 8
    state_width: int = 4
    share_dynamics: bool = False
    load_policy: int = 0
    store_policy: int = 0
    batch_first: bool = False
    parallel_dot: bool = False
    separate_convolution: bool = False
    fuse_stream_norm: bool = False
    row_pack: int = 1
    preload_state: bool = False
    prepare_waves: int = 1
    prepare_vectorized: bool = False
    pointer_state_copy: bool = False
    state_waves_per_eu: int = 0
    dpp_reduction: int = 0
    fuse_value_convolution: bool = False
    norm_waves: int = 0
    compact_qk: bool = False
    late_qk_scale: bool = False


def _default_gdn_config(batch, key_heads, value_heads, dim):
    if (key_heads, value_heads, dim) == (16, 48, 128):
        state_bytes = batch * value_heads * dim * dim * 4
        if state_bytes > 32 * 1024**2:
            return FusedGDNConfig(
                512,
                32,
                2,
                load_policy=2,
                store_policy=2,
                parallel_dot=True,
                separate_convolution=True,
                prepare_waves=8,
                prepare_vectorized=True,
                state_waves_per_eu=8,
                dpp_reduction=True,
                norm_waves=1,
                compact_qk=True,
            )
        return FusedGDNConfig(share_dynamics=True, load_policy=2, store_policy=2)
    return FusedGDNConfig()


def _wave_sum(value, lanes, use_dpp=False):
    if use_dpp:
        # ROW_XMASK swaps partners within each 16-lane row.
        for step in fx.range_constexpr(min(lanes, 16).bit_length() - 1):
            bits = value.bitcast(fx.Int32).ir_value()
            partner = fx.rocdl.update_dpp(
                bits.type, bits, bits, 0x160 | (1 << step), 0xF, 0xF, False
            )
            value = value + fx.Int32(partner).bitcast(fx.Float32)
        if lanes == WAVE_SIZE:
            if use_dpp == 2:
                # Select columns 0 through 15, in order, from the opposite row.
                bits = value.bitcast(fx.Int32).ir_value()
                low_selectors = fx.Int32(0x76543210).ir_value()
                high_selectors = fx.Int32(-0x01234568).ir_value()
                partner = fx.rocdl.permlanex16(
                    bits.type, bits, bits, low_selectors, high_selectors, False, False
                )
                value = value + fx.Int32(partner).bitcast(fx.Float32)
            else:
                value = value + fx.shuffle_xor(value, 16, WAVE_SIZE)
        return value
    for step in fx.range_constexpr(lanes.bit_length() - 1):
        value = value + fx.shuffle_xor(value, 1 << step, WAVE_SIZE)
    return value


def _silu(x):
    return x / (1.0 + fx.exp2(-x * LOG2E))


def _row_major(tensor, shape):
    order = tuple(reversed(range(len(shape))))
    return fx.make_view(fx.get_iter(tensor), fx.make_ordered_layout(shape, order))


def _row_vector(divided_row, index):
    return fx.slice(divided_row, (None, index))


def _head_dynamics(ba, a_log, dt_bias, token, head, heads):
    dt = ba[token, heads + head].to(fx.Float32) + dt_bias[head].to(fx.Float32)
    softplus = fx.maximumf(dt, fx.Float32(0)) + fx.log1p(fx.exp2(-fx.absf(dt) * LOG2E))
    retention = fx.exp2(-fx.exp2(a_log[head] * LOG2E) * softplus * LOG2E)
    b = ba[token, head].to(fx.Float32)
    beta = 1.0 / (1.0 + fx.exp2(-b * LOG2E))
    return retention, beta


def _convolve_value(history, projections, weights, slot, token, channel):
    tap_copy = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
    tap_source = fx.slice(weights, (channel, None))
    taps = fx.make_fragment_like(tap_source)
    fx.copy(tap_copy, tap_source, taps)
    oldest = history[slot, 0, channel]
    middle = history[slot, 1, channel]
    newest = history[slot, 2, channel]
    current = projections[token, channel]
    value = oldest.to(fx.Float32) * taps[0].to(fx.Float32)
    value = fx.fma(middle.to(fx.Float32), taps[1].to(fx.Float32), value)
    value = fx.fma(newest.to(fx.Float32), taps[2].to(fx.Float32), value)
    value = fx.fma(current.to(fx.Float32), taps[3].to(fx.Float32), value)
    history[slot, 0, channel] = middle
    history[slot, 1, channel] = newest
    history[slot, 2, channel] = current
    return _silu(value).to(fx.BFloat16).to(fx.Float32)


@flyc.kernel
def _fused_gdn_decode(
    qkvz: fx.Tensor,
    ba: fx.Tensor,
    history: fx.Tensor,
    state: fx.Tensor,
    slots: fx.Tensor,
    conv_weight: fx.Tensor,
    a_log: fx.Tensor,
    dt_bias: fx.Tensor,
    norm_weight: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    SLOTS: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    THREADS: fx.Constexpr,
    KEY_LANES: fx.Constexpr,
    STATE_WIDTH: fx.Constexpr,
    NORM_EPS: fx.Constexpr,
    SHARE_DYNAMICS: fx.Constexpr,
    LOAD_POLICY: fx.Constexpr,
    STORE_POLICY: fx.Constexpr,
    BATCH_FIRST: fx.Constexpr,
    PARALLEL_DOT: fx.Constexpr,
):
    RATIO = HV // H
    CHANNELS = (2 * H + HV) * D
    WAVES = THREADS // WAVE_SIZE
    ROWS_PER_BLOCK = THREADS // KEY_LANES
    VALUES_PER_LANE = D // KEY_LANES
    # The global views retain the layouts of the projection outputs and caches.
    qkvz_global_view = _row_major(qkvz, (B, CHANNELS + HV * D))
    ba_global_view = _row_major(ba, (B, 2 * HV))
    history_global_view = _row_major(history, (SLOTS, 3, CHANNELS))
    state_global_view = _row_major(state, (SLOTS, HV, D, D))
    weight_global_view = _row_major(conv_weight, (CHANNELS, 4))
    out_global_view = _row_major(out, (B, HV, D))
    state_buffer_view = fx.rocdl.make_buffer_tensor(state_global_view)

    @fx.struct
    class DecodeShared:
        conv: fx.Array[fx.Float32, (RATIO + 2) * D, 16]
        core: fx.Array[fx.Float32, RATIO * D, 16]
        dynamics: fx.Array[fx.Float32, 2 * RATIO, 16]

    shared = fx.SharedAllocator().allocate(DecodeShared).peek()
    conv_lds = shared.conv.view(fx.make_layout((RATIO + 2, D), (D, 1)))
    core_lds = shared.core.view(fx.make_layout((RATIO, D), (D, 1)))
    dynamics_lds = shared.dynamics.view(fx.make_layout((RATIO, 2), (2, 1)))

    if fx.const_expr(BATCH_FIRST):
        token, key_head = fx.block_idx.x, fx.block_idx.y
    else:
        token, key_head = fx.block_idx.y, fx.block_idx.x
    slot = slots[token]
    thread = fx.thread_idx.x
    lane = thread % WAVE_SIZE
    wave = thread // WAVE_SIZE
    if (slot > 0) & (slot < SLOTS):
        # One wave prepares a complete Q, K, or V vector. Only this block
        # updates the history channels shared by the value heads in its group.
        if fx.const_expr(SHARE_DYNAMICS):  # noqa: SIM102 -- retain the static feature guard
            if thread < RATIO:
                head_id = key_head * RATIO + thread
                head_retention, head_beta = _head_dynamics(
                    ba_global_view, a_log, dt_bias, token, head_id, HV
                )
                dynamics_lds[thread, 0] = head_retention
                dynamics_lds[thread, 1] = head_beta
        tap_copy = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
        for part_tile in fx.range_constexpr(fx.ceildiv(RATIO + 2, WAVES).value):
            part = wave + part_tile * WAVES
            if part < RATIO + 2:
                channel_base = fx.Int32(0)
                if part < 2:
                    channel_base = (part * H + key_head) * D
                else:
                    channel_base = (2 * H + key_head * RATIO + part - 2) * D

                conv_fragment = fx.make_rmem_tensor(D // WAVE_SIZE, fx.Float32)
                norm_square = fx.Float32(0)
                for item in fx.range_constexpr(D // WAVE_SIZE):
                    channel = channel_base + lane + item * WAVE_SIZE
                    weight_row = fx.slice(weight_global_view, (channel, None))
                    weight_fragment = fx.make_fragment_like(weight_row)
                    fx.copy(tap_copy, weight_row, weight_fragment)
                    oldest = history_global_view[slot, 0, channel]
                    middle = history_global_view[slot, 1, channel]
                    newest = history_global_view[slot, 2, channel]
                    current = qkvz_global_view[token, channel]
                    value = oldest.to(fx.Float32) * weight_fragment[0].to(fx.Float32)
                    value = fx.fma(
                        middle.to(fx.Float32), weight_fragment[1].to(fx.Float32), value
                    )
                    value = fx.fma(
                        newest.to(fx.Float32), weight_fragment[2].to(fx.Float32), value
                    )
                    value = fx.fma(
                        current.to(fx.Float32), weight_fragment[3].to(fx.Float32), value
                    )
                    conv_value = _silu(value).to(fx.BFloat16).to(fx.Float32)
                    conv_fragment[item] = conv_value
                    norm_square = fx.fma(conv_value, conv_value, norm_square)
                    history_global_view[slot, 0, channel] = middle
                    history_global_view[slot, 1, channel] = newest
                    history_global_view[slot, 2, channel] = current

                factor = fx.Float32(1.0)
                if part < 2:
                    factor = fx.rsqrt(_wave_sum(norm_square, WAVE_SIZE) + 1e-6)
                    if part == 0:
                        factor = factor * (D**-0.5)
                for item in fx.range_constexpr(D // WAVE_SIZE):
                    conv_lds[part, lane + item * WAVE_SIZE] = (
                        conv_fragment[item] * factor
                    )
        fx.barrier()

        # Each subgroup holds one value row. Adjacent key lanes own adjacent
        # STATE_WIDTH-wide vectors of that row, with repeats across the key axis.
        state_lane_layout = fx.make_layout((1, KEY_LANES), (KEY_LANES, 1))
        state_value_layout = fx.make_layout((STATE_WIDTH, 1), (1, STATE_WIDTH))
        state_tile, state_tv = fx.make_layout_tv(state_lane_layout, state_value_layout)
        load_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy(STATE_WIDTH * 32, LOAD_POLICY), fx.Float32
        )
        store_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy(STATE_WIDTH * 32, STORE_POLICY), fx.Float32
        )
        if fx.const_expr(STATE_WIDTH == 4):
            shared_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)
        elif fx.const_expr(STATE_WIDTH == 2):
            shared_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Float32)
        else:
            shared_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        key_lane = lane % KEY_LANES
        qk_copy = fx.make_tiled_copy(shared_atom, state_tv, state_tile).get_slice(
            key_lane
        )

        q_shared_row = fx.slice(conv_lds, (0, None))
        k_shared_row = fx.slice(conv_lds, (1, None))
        q_shared_vectors = fx.flat_divide(q_shared_row, (STATE_WIDTH,))
        k_shared_vectors = fx.flat_divide(k_shared_row, (STATE_WIDTH,))
        q_source = qk_copy.partition_S(q_shared_vectors)
        k_source = qk_copy.partition_S(k_shared_vectors)
        q_fragment = fx.make_fragment_like(q_source)
        k_fragment = fx.make_fragment_like(k_source)
        fx.copy(shared_atom, q_source, q_fragment)
        fx.copy(shared_atom, k_source, k_fragment)
        q_dot_k = fx.Float32(0)
        if fx.const_expr(PARALLEL_DOT):
            for item in fx.range_constexpr(VALUES_PER_LANE):
                q_dot_k = fx.fma(q_fragment[item], k_fragment[item], q_dot_k)
            q_dot_k = _wave_sum(q_dot_k, KEY_LANES)

        for row_tile in fx.range_constexpr(fx.ceildiv(RATIO * D, ROWS_PER_BLOCK).value):
            # TODO 1. Assign a value row to this key-lane subgroup and tile.
            local_row = None
            if local_row is None:
                raise NotImplementedError("Fill in local_row.")
            if local_row < RATIO * D:
                local_head, value_channel = local_row // D, local_row % D
                value_head = key_head * RATIO + local_head
                state_row = fx.slice(  # noqa: F841 -- used by TODO 2
                    state_buffer_view, (slot, value_head, value_channel, None)
                )
                # TODO 2. Expose the STATE_WIDTH axis of the selected state row.
                state_vectors = None
                if state_vectors is None:
                    raise NotImplementedError("Fill in state_vectors.")
                state_copy = fx.make_tiled_copy(
                    load_atom, state_tv, state_tile
                ).get_slice(key_lane)
                state_source = state_copy.partition_S(state_vectors)
                state_destination = state_copy.partition_D(state_vectors)
                state_fragment = fx.make_fragment_like(state_source)
                fx.copy(load_atom, state_source, state_fragment)

                if fx.const_expr(SHARE_DYNAMICS):
                    retention = dynamics_lds[local_head, 0]
                    beta = dynamics_lds[local_head, 1]
                else:
                    retention, beta = _head_dynamics(
                        ba_global_view, a_log, dt_bias, token, value_head, HV
                    )
                prediction = fx.Float32(0)
                previous_output = fx.Float32(0)
                for item in fx.range_constexpr(VALUES_PER_LANE):
                    decayed = state_fragment[item] * retention
                    state_fragment[item] = decayed
                    prediction = fx.fma(decayed, k_fragment[item], prediction)
                    if fx.const_expr(PARALLEL_DOT):
                        previous_output = fx.fma(
                            decayed, q_fragment[item], previous_output
                        )
                prediction = _wave_sum(prediction, KEY_LANES)
                residual = (conv_lds[local_head + 2, value_channel] - prediction) * beta

                output_value = fx.Float32(0)
                for item in fx.range_constexpr(VALUES_PER_LANE):
                    # TODO 3. Apply the rank-one correction to this state value.
                    next_state = None
                    if next_state is None:
                        raise NotImplementedError("Fill in next_state.")
                    state_fragment[item] = next_state
                    if fx.const_expr(not PARALLEL_DOT):
                        output_value = fx.fma(
                            next_state, q_fragment[item], output_value
                        )
                if fx.const_expr(PARALLEL_DOT):
                    output_value = fx.fma(
                        residual, q_dot_k, _wave_sum(previous_output, KEY_LANES)
                    )
                else:
                    output_value = _wave_sum(output_value, KEY_LANES)
                fx.copy(store_atom, state_fragment, state_destination)
                if key_lane == 0:
                    core_lds[local_head, value_channel] = output_value.to(
                        fx.BFloat16
                    ).to(fx.Float32)
        fx.barrier()

        # A wave gathers its head's value channels for gated RMSNorm.
        for head_tile in fx.range_constexpr(fx.ceildiv(RATIO, WAVES).value):
            local_head = wave + head_tile * WAVES
            if local_head < RATIO:
                value_head = key_head * RATIO + local_head
                norm_square = fx.Float32(0)
                core_fragment = fx.make_rmem_tensor(D // WAVE_SIZE, fx.Float32)
                for item in fx.range_constexpr(D // WAVE_SIZE):
                    value_channel = lane + item * WAVE_SIZE
                    core_value = core_lds[local_head, value_channel]
                    core_fragment[item] = core_value
                    norm_square = fx.fma(core_value, core_value, norm_square)
                factor = fx.rsqrt(_wave_sum(norm_square, WAVE_SIZE) / D + NORM_EPS)
                for item in fx.range_constexpr(D // WAVE_SIZE):
                    value_channel = lane + item * WAVE_SIZE
                    z = qkvz_global_view[
                        token, CHANNELS + value_head * D + value_channel
                    ]
                    weight = norm_weight[value_channel].to(fx.Float32)
                    normalized = core_fragment[item] * factor * weight
                    out_global_view[token, value_head, value_channel] = (
                        normalized * _silu(z.to(fx.Float32))
                    ).to(fx.BFloat16)
    else:
        for tile in fx.range_constexpr(fx.ceildiv(RATIO * D, THREADS).value):
            local_row = thread + tile * THREADS
            if local_row < RATIO * D:
                out_global_view[
                    token, key_head * RATIO + local_row // D, local_row % D
                ] = fx.BFloat16(0)


@flyc.jit
def _launch_fused_gdn_decode(
    qkvz: fx.Tensor,
    ba: fx.Tensor,
    history: fx.Tensor,
    state: fx.Tensor,
    slots: fx.Tensor,
    conv_weight: fx.Tensor,
    a_log: fx.Tensor,
    dt_bias: fx.Tensor,
    norm_weight: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    SLOTS: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    THREADS: fx.Constexpr,
    KEY_LANES: fx.Constexpr,
    STATE_WIDTH: fx.Constexpr,
    NORM_EPS: fx.Constexpr,
    SHARE_DYNAMICS: fx.Constexpr,
    LOAD_POLICY: fx.Constexpr,
    STORE_POLICY: fx.Constexpr,
    BATCH_FIRST: fx.Constexpr,
    PARALLEL_DOT: fx.Constexpr,
    stream: fx.Stream,
):
    grid = (B, H, 1) if BATCH_FIRST else (H, B, 1)
    _fused_gdn_decode(
        qkvz,
        ba,
        history,
        state,
        slots,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        out,
        B,
        SLOTS,
        H,
        HV,
        D,
        THREADS,
        KEY_LANES,
        STATE_WIDTH,
        NORM_EPS,
        SHARE_DYNAMICS,
        LOAD_POLICY,
        STORE_POLICY,
        BATCH_FIRST,
        PARALLEL_DOT,
    ).launch(grid=grid, block=(THREADS, 1, 1), stream=stream)


@flyc.kernel
def _prepare_streaming_gdn_impl(
    qkvz: fx.Tensor,
    ba: fx.Tensor,
    history: fx.Tensor,
    slots: fx.Tensor,
    conv_weight: fx.Tensor,
    a_log: fx.Tensor,
    dt_bias: fx.Tensor,
    convolved: fx.Tensor,
    dynamics: fx.Tensor,
    qk_norm: fx.Tensor,
    B: fx.Constexpr,
    SLOTS: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    WAVES: fx.Constexpr,
    VECTORIZED: fx.Constexpr,
    FUSE_VALUE: fx.Constexpr,
    COMPACT_QK: fx.Constexpr,
):
    CHANNELS = (2 * H + HV) * D
    PREPARED_HEADS = 2 * H if FUSE_VALUE else 2 * H + HV
    WIDTH = 4 if VECTORIZED and D % 128 == 0 else 1
    WEIGHT_WIDTH = min(WIDTH * 4, 8)
    VECTORS = D // (WAVE_SIZE * WIDTH)
    projections = _row_major(qkvz, (B, CHANNELS + HV * D))
    history_view = _row_major(history, (SLOTS, 3, CHANNELS))
    weight_view = _row_major(conv_weight, (CHANNELS, 4))
    convolved_view = _row_major(convolved, (B, PREPARED_HEADS, D))
    dynamics_view = _row_major(dynamics, (B, HV, 2))
    qk_norm_view = qk_norm
    if fx.const_expr(COMPACT_QK):
        qk_norm_view = _row_major(qk_norm, (B, 2 * H))
    weight_channels = fx.make_view(
        fx.get_iter(weight_view), fx.make_layout((CHANNELS * 4,), (1,))
    )
    weight_vectors = fx.flat_divide(weight_channels, (WEIGHT_WIDTH,))
    thread = fx.thread_idx.x
    head = fx.block_idx.x * WAVES + thread // WAVE_SIZE
    token = fx.block_idx.y
    slot = slots[token]
    lane = thread % WAVE_SIZE
    if (slot > 0) & (slot < SLOTS) & (head < PREPARED_HEADS):
        history_rows = tuple(
            fx.flat_divide(fx.slice(history_view, (slot, tap, None)), (WIDTH,))
            for tap in range(3)
        )
        current_row = fx.flat_divide(fx.slice(projections, (token, None)), (WIDTH,))
        output_row = fx.flat_divide(
            fx.slice(convolved_view, (token, head, None)), (WIDTH,)
        )
        activation_copy = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 16), fx.BFloat16)
        tap_copy = fx.make_copy_atom(fx.UniversalCopy(WEIGHT_WIDTH * 16), fx.BFloat16)
        output_copy = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 32), fx.Float32)
        conv_fragment = fx.make_rmem_tensor(
            fx.make_layout((WIDTH, VECTORS), (1, WIDTH)), fx.Float32
        )
        squared = fx.Float32(0)
        for vector in fx.range_constexpr(VECTORS):
            index = head * (D // WIDTH) + lane + vector * WAVE_SIZE
            history_sources = tuple(_row_vector(row, index) for row in history_rows)
            current_source = _row_vector(current_row, index)
            oldest, middle, newest, current = (
                fx.make_rmem_tensor(WIDTH, fx.BFloat16) for _ in range(4)
            )
            fx.copy(activation_copy, history_sources[0], oldest)
            fx.copy(activation_copy, history_sources[1], middle)
            fx.copy(activation_copy, history_sources[2], newest)
            fx.copy(activation_copy, current_source, current)
            taps = fx.make_rmem_tensor(4 * WIDTH, fx.BFloat16)
            tap_registers = fx.flat_divide(taps, (WEIGHT_WIDTH,))
            for group in fx.range_constexpr(4 * WIDTH // WEIGHT_WIDTH):
                tap_source = _row_vector(
                    weight_vectors, index * (4 * WIDTH // WEIGHT_WIDTH) + group
                )
                fx.copy(tap_copy, tap_source, _row_vector(tap_registers, group))
            for item in fx.range_constexpr(WIDTH):
                value = oldest[item].to(fx.Float32) * taps[4 * item].to(fx.Float32)
                value = fx.fma(
                    middle[item].to(fx.Float32),
                    taps[4 * item + 1].to(fx.Float32),
                    value,
                )
                value = fx.fma(
                    newest[item].to(fx.Float32),
                    taps[4 * item + 2].to(fx.Float32),
                    value,
                )
                value = fx.fma(
                    current[item].to(fx.Float32),
                    taps[4 * item + 3].to(fx.Float32),
                    value,
                )
                value = _silu(value).to(fx.BFloat16).to(fx.Float32)
                conv_fragment[item, vector] = value
                squared = fx.fma(value, value, squared)
            fx.copy(activation_copy, middle, history_sources[0])
            fx.copy(activation_copy, newest, history_sources[1])
            fx.copy(activation_copy, current, history_sources[2])
        factor = fx.Float32(1)
        if head < 2 * H:
            factor = fx.rsqrt(_wave_sum(squared, WAVE_SIZE) + 1e-6)
            if head < H:
                factor *= D**-0.5
        if fx.const_expr(COMPACT_QK):  # noqa: SIM102 -- retain the static storage variant
            if (head < 2 * H) & (lane == 0):
                qk_norm_view[token, head] = factor
        for vector in fx.range_constexpr(VECTORS):
            result = fx.slice(conv_fragment, (None, vector))
            destination = _row_vector(output_row, lane + vector * WAVE_SIZE)
            if fx.const_expr(COMPACT_QK):
                packed = fx.make_rmem_tensor(WIDTH, fx.BFloat16)
                for item in fx.range_constexpr(WIDTH):
                    packed[item] = result[item].to(fx.BFloat16)
                fx.copy(activation_copy, packed, destination)
            else:
                for item in fx.range_constexpr(WIDTH):
                    result[item] = result[item] * factor
                fx.copy(output_copy, result, destination)
        if fx.const_expr(FUSE_VALUE):
            if (head < H) & (lane < HV // H):
                value_head = head * (HV // H) + lane
                retention, beta = _head_dynamics(
                    ba, a_log, dt_bias, token, value_head, HV
                )
                dynamics_view[token, value_head, 0] = retention
                dynamics_view[token, value_head, 1] = beta
        else:
            if (head >= 2 * H) & (lane == 0):
                value_head = head - 2 * H
                retention, beta = _head_dynamics(
                    ba, a_log, dt_bias, token, value_head, HV
                )
                dynamics_view[token, value_head, 0] = retention
                dynamics_view[token, value_head, 1] = beta


@flyc.jit
def _launch_prepare_streaming_gdn_impl(
    qkvz: fx.Tensor,
    ba: fx.Tensor,
    history: fx.Tensor,
    slots: fx.Tensor,
    conv_weight: fx.Tensor,
    a_log: fx.Tensor,
    dt_bias: fx.Tensor,
    convolved: fx.Tensor,
    dynamics: fx.Tensor,
    qk_norm: fx.Tensor,
    B: fx.Constexpr,
    SLOTS: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    WAVES: fx.Constexpr,
    VECTORIZED: fx.Constexpr,
    FUSE_VALUE: fx.Constexpr,
    COMPACT_QK: fx.Constexpr,
    stream: fx.Stream,
):
    heads = 2 * H if FUSE_VALUE else 2 * H + HV
    _prepare_streaming_gdn_impl(
        qkvz,
        ba,
        history,
        slots,
        conv_weight,
        a_log,
        dt_bias,
        convolved,
        dynamics,
        qk_norm,
        B,
        SLOTS,
        H,
        HV,
        D,
        WAVES,
        VECTORIZED,
        FUSE_VALUE,
        COMPACT_QK,
    ).launch(
        grid=((heads + WAVES - 1) // WAVES, B, 1),
        block=(WAVE_SIZE * WAVES, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _stream_gdn_state_impl(
    convolved: fx.Tensor,
    dynamics: fx.Tensor,
    qk_norm: fx.Tensor,
    slots: fx.Tensor,
    state: fx.Tensor,
    core: fx.Tensor,
    qkvz: fx.Tensor,
    norm_weight: fx.Tensor,
    out: fx.Tensor,
    history: fx.Tensor,
    conv_weight: fx.Tensor,
    B: fx.Constexpr,
    SLOTS: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    THREADS: fx.Constexpr,
    KEY_LANES: fx.Constexpr,
    WIDTH: fx.Constexpr,
    LOAD_POLICY: fx.Constexpr,
    STORE_POLICY: fx.Constexpr,
    BATCH_FIRST: fx.Constexpr,
    FUSE_NORM: fx.Constexpr,
    EPS: fx.Constexpr,
    ROW_PACK: fx.Constexpr,
    PRELOAD_STATE: fx.Constexpr,
    POINTER_COPY: fx.Constexpr,
    DPP_REDUCTION: fx.Constexpr,
    PARALLEL_DOT: fx.Constexpr,
    FUSE_VALUE: fx.Constexpr,
    COMPACT_QK: fx.Constexpr,
    SCALE_AFTER_DOT: fx.Constexpr,
):
    ROWS = THREADS // KEY_LANES
    ITEMS = D // KEY_LANES
    PREPARED_HEADS = 2 * H if FUSE_VALUE else 2 * H + HV
    convolved_view = _row_major(convolved, (B, PREPARED_HEADS, D))
    qk_norm_view = qk_norm
    if fx.const_expr(COMPACT_QK):
        qk_norm_view = _row_major(qk_norm, (B, 2 * H))
    if fx.const_expr(FUSE_VALUE):
        CHANNELS = (2 * H + HV) * D
        history_view = _row_major(history, (SLOTS, 3, CHANNELS))
        weights_view = _row_major(conv_weight, (CHANNELS, 4))
        projections = _row_major(qkvz, (B, CHANNELS + HV * D))
    state_global_view = _row_major(state, (SLOTS, HV, D, D))
    state_view = state_global_view
    if fx.const_expr(not POINTER_COPY):
        state_view = fx.rocdl.make_buffer_tensor(state_global_view)
    row_tile = fx.Int32(0)
    norm_lds = core
    if fx.const_expr(FUSE_NORM):
        value_head, token = fx.block_idx.x, fx.block_idx.y

        @fx.struct
        class NormShared:
            activation: fx.Array[fx.BFloat16, D, 16]

        shared = fx.SharedAllocator().allocate(NormShared).peek()
        norm_lds = shared.activation.view(fx.make_layout((D,), (1,)))
    elif fx.const_expr(BATCH_FIRST):
        value_head, token, row_tile = fx.block_idx.x, fx.block_idx.y, fx.block_idx.z
    else:
        row_tile, value_head, token = fx.block_idx.x, fx.block_idx.y, fx.block_idx.z
    thread = fx.thread_idx.x
    row_base = row_tile * ROW_PACK * ROWS + thread // KEY_LANES
    key_lane = thread % KEY_LANES
    key_head = value_head // (HV // H)
    slot = slots[token]
    if (slot > 0) & (slot < SLOTS):
        thread_layout = fx.make_layout((1, KEY_LANES), (KEY_LANES, 1))
        value_layout = fx.make_layout((WIDTH, 1), (1, WIDTH))
        tile, tv = fx.make_layout_tv(thread_layout, value_layout)
        load_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy(WIDTH * 32, LOAD_POLICY), fx.Float32
        )
        store_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy(WIDTH * 32, STORE_POLICY), fx.Float32
        )
        plain_atom = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 32), fx.Float32)
        if fx.const_expr(POINTER_COPY):
            load_atom = plain_atom
            store_atom = plain_atom
        row_groups = D // ROWS if FUSE_NORM else ROW_PACK

        def load_state(row):
            row_view = fx.slice(state_view, (slot, value_head, row, None))
            state_vectors = fx.flat_divide(row_view, (WIDTH,))
            state_copy = fx.make_tiled_copy(load_atom, tv, tile).get_slice(key_lane)
            source = state_copy.partition_S(state_vectors)
            destination = state_copy.partition_D(state_vectors)
            state_fragment = fx.make_fragment_like(source)
            fx.copy(load_atom, source, state_fragment)
            return state_fragment, destination

        if fx.const_expr(PRELOAD_STATE):
            loaded = tuple(
                load_state(row_base + group * ROWS) for group in range(row_groups)
            )

        prepared_atom = plain_atom
        if fx.const_expr(COMPACT_QK):
            prepared_atom = fx.make_copy_atom(fx.UniversalCopy(WIDTH * 16), fx.BFloat16)
        prepared_copy = fx.make_tiled_copy(prepared_atom, tv, tile).get_slice(key_lane)
        q_row = fx.slice(convolved_view, (token, key_head, None))
        k_row = fx.slice(convolved_view, (token, H + key_head, None))
        q_source = prepared_copy.partition_S(fx.flat_divide(q_row, (WIDTH,)))
        k_source = prepared_copy.partition_S(fx.flat_divide(k_row, (WIDTH,)))
        stored_q, stored_k = (
            fx.make_fragment_like(q_source),
            fx.make_fragment_like(k_source),
        )
        fx.copy(prepared_atom, q_source, stored_q)
        fx.copy(prepared_atom, k_source, stored_k)
        q_fragment, k_fragment = stored_q, stored_k
        if fx.const_expr(COMPACT_QK):
            q_factor = qk_norm_view[token, key_head]
            k_factor = qk_norm_view[token, H + key_head]
            q_fragment = fx.make_rmem_tensor(ITEMS, fx.Float32)
            k_fragment = fx.make_rmem_tensor(ITEMS, fx.Float32)
            for item in fx.range_constexpr(ITEMS):
                a = stored_q[item].to(fx.Float32)
                b = stored_k[item].to(fx.Float32)
                if fx.const_expr(not SCALE_AFTER_DOT):
                    a = a * q_factor
                    b = b * k_factor
                q_fragment[item] = a
                k_fragment[item] = b
        q_dot_k = fx.Float32(0)
        if fx.const_expr(PARALLEL_DOT):
            for item in fx.range_constexpr(ITEMS):
                q_dot_k = fx.fma(q_fragment[item], k_fragment[item], q_dot_k)
            q_dot_k = _wave_sum(q_dot_k, KEY_LANES, DPP_REDUCTION)

        retention = dynamics[token, value_head, 0]
        beta = dynamics[token, value_head, 1]
        for group in fx.range_constexpr(row_groups):
            row = row_base + group * ROWS
            if fx.const_expr(PRELOAD_STATE):
                state_fragment, destination = loaded[group]
            else:
                state_fragment, destination = load_state(row)
            if fx.const_expr(FUSE_VALUE):
                v = fx.Float32(0)
                if key_lane == 0:
                    channel = (2 * H + value_head) * D + row
                    v = _convolve_value(
                        history_view, projections, weights_view, slot, token, channel
                    )
                v = fx.shuffle_idx(v, thread % WAVE_SIZE - key_lane, WAVE_SIZE)
            else:
                v = convolved_view[token, 2 * H + value_head, row].to(fx.Float32)
            prediction = fx.Float32(0)
            previous_output = fx.Float32(0)
            for item in fx.range_constexpr(ITEMS):
                updated = state_fragment[item] * retention
                state_fragment[item] = updated
                prediction = fx.fma(updated, k_fragment[item], prediction)
                if fx.const_expr(PARALLEL_DOT):
                    previous_output = fx.fma(updated, q_fragment[item], previous_output)
            prediction = _wave_sum(prediction, KEY_LANES, DPP_REDUCTION)
            if fx.const_expr(SCALE_AFTER_DOT):
                prediction = prediction * k_factor
            residual = (v - prediction) * beta
            if fx.const_expr(SCALE_AFTER_DOT):
                residual = residual * k_factor
            output = fx.Float32(0)
            for item in fx.range_constexpr(ITEMS):
                updated = fx.fma(residual, k_fragment[item], state_fragment[item])
                state_fragment[item] = updated
                if fx.const_expr(not PARALLEL_DOT):
                    output = fx.fma(updated, q_fragment[item], output)
            if fx.const_expr(PARALLEL_DOT):
                output = fx.fma(
                    residual,
                    q_dot_k,
                    _wave_sum(previous_output, KEY_LANES, DPP_REDUCTION),
                )
            else:
                output = _wave_sum(output, KEY_LANES, DPP_REDUCTION)
            if fx.const_expr(SCALE_AFTER_DOT):
                output = output * q_factor
            fx.copy(store_atom, state_fragment, destination)
            if key_lane == 0:
                if fx.const_expr(FUSE_NORM):
                    norm_lds[row] = output.to(fx.BFloat16)
                else:
                    core[token, value_head, row] = output.to(fx.BFloat16)
        if fx.const_expr(FUSE_NORM):
            fx.barrier()
            if thread < WAVE_SIZE:
                _normalize_state_row(
                    norm_lds,
                    qkvz,
                    norm_weight,
                    out,
                    token,
                    value_head,
                    thread,
                    H,
                    HV,
                    D,
                    EPS,
                )
    else:
        if fx.const_expr(FUSE_NORM):
            if thread < WAVE_SIZE:
                for item in fx.range_constexpr(D // WAVE_SIZE):
                    out[token, value_head, thread + item * WAVE_SIZE] = fx.BFloat16(0)
        elif key_lane == 0:
            for group in fx.range_constexpr(ROW_PACK):
                core[token, value_head, row_base + group * ROWS] = fx.BFloat16(0)


@flyc.jit
def _launch_stream_gdn_state_impl(
    convolved: fx.Tensor,
    dynamics: fx.Tensor,
    qk_norm: fx.Tensor,
    slots: fx.Tensor,
    state: fx.Tensor,
    core: fx.Tensor,
    qkvz: fx.Tensor,
    norm_weight: fx.Tensor,
    out: fx.Tensor,
    history: fx.Tensor,
    conv_weight: fx.Tensor,
    B: fx.Constexpr,
    SLOTS: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    THREADS: fx.Constexpr,
    KEY_LANES: fx.Constexpr,
    WIDTH: fx.Constexpr,
    LOAD_POLICY: fx.Constexpr,
    STORE_POLICY: fx.Constexpr,
    BATCH_FIRST: fx.Constexpr,
    FUSE_NORM: fx.Constexpr,
    EPS: fx.Constexpr,
    ROW_PACK: fx.Constexpr,
    PRELOAD_STATE: fx.Constexpr,
    POINTER_COPY: fx.Constexpr,
    DPP_REDUCTION: fx.Constexpr,
    PARALLEL_DOT: fx.Constexpr,
    FUSE_VALUE: fx.Constexpr,
    COMPACT_QK: fx.Constexpr,
    SCALE_AFTER_DOT: fx.Constexpr,
    stream: fx.Stream,
):
    row_tiles = D * KEY_LANES // (THREADS * ROW_PACK)
    row_grid = (HV, B, row_tiles) if BATCH_FIRST else (row_tiles, HV, B)
    grid = (HV, B, 1) if FUSE_NORM else row_grid
    _stream_gdn_state_impl(
        convolved,
        dynamics,
        qk_norm,
        slots,
        state,
        core,
        qkvz,
        norm_weight,
        out,
        history,
        conv_weight,
        B,
        SLOTS,
        H,
        HV,
        D,
        THREADS,
        KEY_LANES,
        WIDTH,
        LOAD_POLICY,
        STORE_POLICY,
        BATCH_FIRST,
        FUSE_NORM,
        EPS,
        ROW_PACK,
        PRELOAD_STATE,
        POINTER_COPY,
        DPP_REDUCTION,
        PARALLEL_DOT,
        FUSE_VALUE,
        COMPACT_QK,
        SCALE_AFTER_DOT,
    ).launch(grid=grid, block=(THREADS, 1, 1), stream=stream)


def _normalize_state_row(row, qkvz, norm_weight, out, token, head, lane, H, HV, D, eps):
    fragment = fx.make_rmem_tensor(D // WAVE_SIZE, fx.Float32)
    squared = fx.Float32(0)
    for item in fx.range_constexpr(D // WAVE_SIZE):
        dim = lane + item * WAVE_SIZE
        value = row[dim].to(fx.Float32)
        fragment[item] = value
        squared = fx.fma(value, value, squared)
    factor = fx.rsqrt(_wave_sum(squared, WAVE_SIZE) / D + eps)
    for item in fx.range_constexpr(D // WAVE_SIZE):
        dim = lane + item * WAVE_SIZE
        gate = qkvz[token, (2 * H + HV + head) * D + dim].to(fx.Float32)
        result = fragment[item] * factor * norm_weight[dim].to(fx.Float32) * _silu(gate)
        out[token, head, dim] = result.to(fx.BFloat16)


def _normalize_state_vectors(row, gate, weight, output, gate_offset, lane, dim, eps):
    width = 4
    vectors = dim // (WAVE_SIZE * width)
    copy_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
    core_vectors = fx.flat_divide(row, (width,))
    gate_vectors = fx.flat_divide(gate, (width,))
    weight_vectors = fx.flat_divide(weight, (width,))
    output_vectors = fx.flat_divide(output, (width,))
    fragment = fx.make_rmem_tensor(
        fx.make_layout((width, vectors), (1, width)), fx.BFloat16
    )
    squared = fx.Float32(0)
    for tile in fx.range_constexpr(vectors):
        vector = lane + tile * WAVE_SIZE
        values = fx.slice(fragment, (None, tile))
        fx.copy(copy_atom, _row_vector(core_vectors, vector), values)
        for item in fx.range_constexpr(width):
            value = values[item].to(fx.Float32)
            squared = fx.fma(value, value, squared)
    factor = fx.rsqrt(_wave_sum(squared, WAVE_SIZE, True) / dim + eps)
    for tile in fx.range_constexpr(vectors):
        vector = lane + tile * WAVE_SIZE
        values = fx.slice(fragment, (None, tile))
        gate_fragment = fx.make_rmem_tensor(width, fx.BFloat16)
        weight_fragment = fx.make_rmem_tensor(width, fx.BFloat16)
        fx.copy(
            copy_atom, _row_vector(gate_vectors, gate_offset + vector), gate_fragment
        )
        fx.copy(copy_atom, _row_vector(weight_vectors, vector), weight_fragment)
        for item in fx.range_constexpr(width):
            result = (
                values[item].to(fx.Float32)
                * factor
                * weight_fragment[item].to(fx.Float32)
            )
            values[item] = (result * _silu(gate_fragment[item].to(fx.Float32))).to(
                fx.BFloat16
            )
        fx.copy(copy_atom, values, _row_vector(output_vectors, vector))


@flyc.kernel
def _norm_streamed_gdn_impl(
    core: fx.Tensor,
    qkvz: fx.Tensor,
    slots: fx.Tensor,
    norm_weight: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    SLOTS: fx.Constexpr,
    EPS: fx.Constexpr,
    PACKED_WAVES: fx.Constexpr,
):
    WAVES = max(1, PACKED_WAVES)
    thread = fx.thread_idx.x
    head = fx.block_idx.x * WAVES + thread // WAVE_SIZE
    token = fx.block_idx.y
    lane = thread % WAVE_SIZE
    slot = slots[token]
    if head < HV:
        if (slot > 0) & (slot < SLOTS):
            row = fx.slice(core, (token, head, None))
            if fx.const_expr(PACKED_WAVES and D % 128 == 0):
                projections = _row_major(qkvz, (B, (2 * H + 2 * HV) * D))
                out_view = _row_major(out, (B, HV, D))
                gate = fx.slice(projections, (token, None))
                output = fx.slice(out_view, (token, head, None))
                gate_offset = (2 * H + HV + head) * (D // 4)
                _normalize_state_vectors(
                    row, gate, norm_weight, output, gate_offset, lane, D, EPS
                )
            else:
                _normalize_state_row(
                    row, qkvz, norm_weight, out, token, head, lane, H, HV, D, EPS
                )
        else:
            for item in fx.range_constexpr(D // WAVE_SIZE):
                out[token, head, lane + item * WAVE_SIZE] = fx.BFloat16(0)


@flyc.jit
def _launch_norm_streamed_gdn_impl(
    core: fx.Tensor,
    qkvz: fx.Tensor,
    slots: fx.Tensor,
    norm_weight: fx.Tensor,
    out: fx.Tensor,
    B: fx.Constexpr,
    H: fx.Constexpr,
    HV: fx.Constexpr,
    D: fx.Constexpr,
    SLOTS: fx.Constexpr,
    EPS: fx.Constexpr,
    PACKED_WAVES: fx.Constexpr,
    stream: fx.Stream,
):
    waves = max(1, PACKED_WAVES)
    _norm_streamed_gdn_impl(
        core,
        qkvz,
        slots,
        norm_weight,
        out,
        B,
        H,
        HV,
        D,
        SLOTS,
        EPS,
        PACKED_WAVES,
    ).launch(
        grid=((HV + waves - 1) // waves, B, 1),
        block=(WAVE_SIZE * waves, 1, 1),
        stream=stream,
    )


def fused_gdn_decode(
    qkvz,
    ba,
    history,
    state,
    slots,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    *,
    out=None,
    config=None,
    norm_eps=1e-6,
):
    """Return BF16 output and update the supplied convolution and FP32 caches.

    The tensors use the flat Qwen layout. Live rows must have distinct positive
    slot IDs. Invalid IDs produce zero output and do not touch either cache.
    """
    if qkvz.ndim != 2 or history.ndim != 3 or ba.ndim != 2 or state.ndim != 4:
        raise ValueError("expected packed projections and rank-three/four state caches")
    batch, projection_channels = qkvz.shape
    slot_count, value_heads, dim, key_dim = state.shape
    key_channels = projection_channels - 2 * dim * value_heads
    if dim not in (32, 64, 128) or dim != key_dim or key_channels <= 0:
        raise ValueError("expected equal key and value dimensions of 32, 64, or 128")
    if key_channels % (2 * dim):
        raise ValueError("projection must contain whole Q/K heads")
    key_heads = key_channels // (2 * dim)
    if not 1 <= value_heads // key_heads <= 4 or value_heads % key_heads:
        raise ValueError("expected one to four value heads per key head")
    if batch <= 0 or slot_count <= 1:
        raise ValueError("expected a positive batch and at least one live cache slot")
    channels = (2 * key_heads + value_heads) * dim
    if out is None:
        out = torch.empty(
            (batch, value_heads, dim), device=qkvz.device, dtype=torch.bfloat16
        )
    tensors = (
        ("qkvz", qkvz, (batch, projection_channels), torch.bfloat16),
        ("ba", ba, (batch, 2 * value_heads), torch.bfloat16),
        ("history", history, (slot_count, 3, channels), torch.bfloat16),
        ("state", state, (slot_count, value_heads, dim, dim), torch.float32),
        ("slots", slots, (batch,), torch.int32),
        ("conv_weight", conv_weight, (channels, 4), torch.bfloat16),
        ("a_log", a_log, (value_heads,), torch.float32),
        ("dt_bias", dt_bias, (value_heads,), torch.bfloat16),
        ("norm_weight", norm_weight, (dim,), torch.bfloat16),
        ("out", out, (batch, value_heads, dim), torch.bfloat16),
    )
    for name, tensor, shape, dtype in tensors:
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(
                f"{name} must be contiguous with shape {shape} and dtype {dtype}"
            )
        if not tensor.is_cuda or tensor.device != qkvz.device:
            raise ValueError(f"{name} must be on the same ROCm device as qkvz")
    if config is None:
        config = _default_gdn_config(batch, key_heads, value_heads, dim)
    if config.threads not in (32, 64, 128, 192, 256, 384, 512, 768, 1024):
        raise ValueError("unsupported thread count")
    if config.key_lanes not in (4, 8, 16, 32) or config.state_width not in (1, 2, 4):
        raise ValueError("unsupported row-lane count or state copy width")
    if dim % (config.key_lanes * config.state_width):
        raise ValueError("state copy width and key lanes must divide the key dimension")
    if state.data_ptr() % (4 * config.state_width):
        raise ValueError("state pointer must be aligned to the state copy width")
    if config.load_policy not in (0, 1, 2, 3) or config.store_policy not in (
        0,
        1,
        2,
        3,
    ):
        raise ValueError("state copy policies must be gfx11 encodings in [0, 3]")
    if norm_eps <= 0:
        raise ValueError("norm_eps must be positive")
    if config.fuse_stream_norm and (
        not config.separate_convolution or config.batch_first
    ):
        raise ValueError("fuse_stream_norm requires the per-head streamed launch")
    if config.row_pack not in (1, 2, 4, 8):
        raise ValueError("row_pack must be 1, 2, 4, or 8")
    if (config.row_pack > 1 or config.preload_state) and (
        not config.separate_convolution or config.fuse_stream_norm
    ):
        raise ValueError("packed tiles require the standalone streamed state kernel")
    if config.prepare_waves not in (1, 2, 4, 8):
        raise ValueError("prepare_waves must be 1, 2, 4, or 8")
    if config.pointer_state_copy and (config.load_policy or config.store_policy):
        raise ValueError("cache policies require buffer-backed state copies")
    if not 0 <= config.state_waves_per_eu <= 16:
        raise ValueError("state_waves_per_eu must be in [0, 16]")
    if config.dpp_reduction not in (0, 1, 2):
        raise ValueError("dpp_reduction must be 0, 1, or 2")
    if config.norm_waves not in (0, 1, 2, 4, 8):
        raise ValueError("norm_waves must be 0, 1, 2, 4, or 8")
    if config.compact_qk and not config.separate_convolution:
        raise ValueError("compact Q/K staging requires the streamed state kernel")
    if config.late_qk_scale and not config.compact_qk:
        raise ValueError(
            "late Q/K normalization requires separate normalization factors"
        )

    stream = fx.Stream(torch.cuda.current_stream(qkvz.device))
    if config.separate_convolution:
        rows = config.threads // config.key_lanes
        if dim % (rows * config.row_pack) or config.share_dynamics:
            raise ValueError(
                "streamed decode needs whole row tiles and its own head preparation"
            )
        prepared_heads = 2 * key_heads
        if not config.fuse_value_convolution:
            prepared_heads += value_heads
        convolution_dtype = torch.bfloat16 if config.compact_qk else torch.float32
        convolved = qkvz.new_empty(
            (batch, prepared_heads, dim), dtype=convolution_dtype
        )
        dynamics = qkvz.new_empty((batch, value_heads, 2), dtype=torch.float32)
        qk_norm = (
            qkvz.new_empty((batch, 2 * key_heads), dtype=torch.float32)
            if config.compact_qk
            else dynamics
        )
        core = out if config.fuse_stream_norm else torch.empty_like(out)
        _launch_prepare_streaming_gdn_impl(
            qkvz,
            ba,
            history,
            slots,
            conv_weight,
            a_log,
            dt_bias,
            convolved,
            dynamics,
            qk_norm,
            batch,
            slot_count,
            key_heads,
            value_heads,
            dim,
            config.prepare_waves,
            config.prepare_vectorized,
            config.fuse_value_convolution,
            config.compact_qk,
            stream,
        )
        hints = (
            CompilationContext.compile_hints(
                {"waves_per_eu": config.state_waves_per_eu}
            )
            if config.state_waves_per_eu
            else nullcontext()
        )
        with hints:
            _launch_stream_gdn_state_impl(
                convolved,
                dynamics,
                qk_norm,
                slots,
                state,
                core,
                qkvz,
                norm_weight,
                out,
                history,
                conv_weight,
                batch,
                slot_count,
                key_heads,
                value_heads,
                dim,
                config.threads,
                config.key_lanes,
                config.state_width,
                config.load_policy,
                config.store_policy,
                config.batch_first,
                config.fuse_stream_norm,
                norm_eps,
                config.row_pack,
                config.preload_state,
                config.pointer_state_copy,
                config.dpp_reduction,
                config.parallel_dot,
                config.fuse_value_convolution,
                config.compact_qk,
                config.late_qk_scale,
                stream,
            )
        if not config.fuse_stream_norm:
            _launch_norm_streamed_gdn_impl(
                core,
                qkvz,
                slots,
                norm_weight,
                out,
                batch,
                key_heads,
                value_heads,
                dim,
                slot_count,
                norm_eps,
                config.norm_waves,
                stream,
            )
        return out
    _launch_fused_gdn_decode(
        qkvz,
        ba,
        history,
        state,
        slots,
        conv_weight,
        a_log,
        dt_bias,
        norm_weight,
        out,
        batch,
        slot_count,
        key_heads,
        value_heads,
        dim,
        config.threads,
        config.key_lanes,
        config.state_width,
        norm_eps,
        config.share_dynamics,
        config.load_policy,
        config.store_policy,
        config.batch_first,
        config.parallel_dot,
        stream,
    )
    return out


def _reference(
    qkvz,
    ba,
    history,
    state,
    slots,
    conv_weight,
    a_log,
    dt_bias,
    norm_weight,
    norm_eps=1e-6,
    *,
    truncate_tap_products=False,
):
    _, value_heads, dim, _ = state.shape
    key_heads = (qkvz.shape[1] - 2 * value_heads * dim) // (2 * dim)
    channels = conv_weight.shape[0]
    output = qkvz.new_zeros((qkvz.shape[0], value_heads, dim))
    next_history, next_state = history.clone(), state.clone()
    live = (slots > 0) & (slots < state.shape[0])
    live_slots = slots[live].long()
    current, z = qkvz[live].split((channels, value_heads * dim), dim=1)
    taps = torch.cat((history[live_slots], current.unsqueeze(1)), dim=1)
    tap_products = taps.float() * conv_weight.T.float()
    if truncate_tap_products:
        # Match the BF16 dot result in the gfx1151 Triton convolution paths.
        product_bits = tap_products.view(torch.int32)
        tap_products = (product_bits & -0x10000).view(torch.float32)
    mixed = torch.nn.functional.silu(tap_products.sum(1)).bfloat16().float()
    q, k, v = mixed.split((key_heads * dim, key_heads * dim, value_heads * dim), dim=1)
    q = q.reshape(-1, key_heads, dim)
    k = k.reshape(-1, key_heads, dim)
    v = v.reshape(-1, value_heads, dim)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * dim**-0.5
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q = q.repeat_interleave(value_heads // key_heads, 1)
    k = k.repeat_interleave(value_heads // key_heads, 1)
    b, a = ba[live].float().chunk(2, dim=-1)
    decay = torch.exp(-a_log.exp() * torch.nn.functional.softplus(a + dt_bias.float()))
    old = state[live_slots] * decay[..., None, None]
    delta = (v - torch.einsum("bhvk,bhk->bhv", old, k)) * b.sigmoid()[..., None]
    updated = old + delta[..., None] * k.unsqueeze(-2)
    core = torch.einsum("bhvk,bhk->bhv", updated, q).bfloat16().float()
    normalized = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + norm_eps)
    gated = (
        normalized
        * norm_weight.float()
        * torch.nn.functional.silu(z.reshape_as(core).float())
    )
    output[live] = gated.bfloat16()
    next_history[live_slots] = taps[:, 1:]
    next_state[live_slots] = updated
    return output, next_history, next_state


def _fixtures(batch, key_heads, value_heads, dim, *, seed=42, padding=False):
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def random(shape, dtype=torch.bfloat16, scale=0.25):
        return (torch.randn(shape, device="cuda", generator=rng) * scale).to(dtype)

    channels = (2 * key_heads + value_heads) * dim
    slots = torch.arange(batch, 0, -1, device="cuda", dtype=torch.int32)
    if padding:
        slots[0] = 0
    return (
        random((batch, channels + value_heads * dim)),
        random((batch, 2 * value_heads)),
        random((batch + 1, 3, channels)),
        random((batch + 1, value_heads, dim, dim), torch.float32, 0.04),
        slots,
        random((channels, 4)),
        random((value_heads,), torch.float32),
        random((value_heads,)),
        random((dim,), scale=0.05) + 1.0,
    )


def solve():
    for dim, config in (
        (32, FusedGDNConfig()),
        (32, FusedGDNConfig(share_dynamics=True, parallel_dot=True)),
        (32, FusedGDNConfig(64, 8, 4, separate_convolution=True)),
        (
            32,
            FusedGDNConfig(128, 8, 4, separate_convolution=True, fuse_stream_norm=True),
        ),
        (
            32,
            FusedGDNConfig(
                64, 8, 4, separate_convolution=True, row_pack=2, preload_state=True
            ),
        ),
        (
            128,
            FusedGDNConfig(
                128,
                32,
                4,
                separate_convolution=True,
                prepare_waves=4,
                prepare_vectorized=True,
                pointer_state_copy=True,
                dpp_reduction=2,
                parallel_dot=True,
                norm_waves=4,
                compact_qk=True,
                late_qk_scale=True,
            ),
        ),
        (
            32,
            FusedGDNConfig(
                64,
                8,
                4,
                separate_convolution=True,
                prepare_waves=2,
                fuse_value_convolution=True,
                compact_qk=True,
            ),
        ),
    ):
        args = list(_fixtures(3, 2, 6, dim, padding=True))
        expected_history, expected_state = args[2].clone(), args[3].clone()
        target = args[0].new_empty((3, 6, dim))
        for _ in range(2):
            reference_args = (
                args[0],
                args[1],
                expected_history,
                expected_state,
                *args[4:],
            )
            expected, expected_history, expected_state = _reference(*reference_args)
            output = fused_gdn_decode(*args, config=config, out=target)
            torch.cuda.synchronize()
            assert output is target
            torch.testing.assert_close(output, expected, rtol=0.018, atol=0.004)
            torch.testing.assert_close(args[2], expected_history, rtol=0, atol=0)
            torch.testing.assert_close(args[3], expected_state, rtol=2e-4, atol=2e-5)
            assert output[0].count_nonzero().item() == 0
            args[0] = -args[0]
    return (
        "two decode steps match the reference, including both caches and the padded row"
    )


if __name__ == "__main__":
    try:
        print(f"Exercise passed: {solve()}")
    except NotImplementedError as error:
        raise SystemExit(f"Practice not finished: {error}") from None
