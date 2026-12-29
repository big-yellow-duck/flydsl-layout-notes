"""NVFP4 MoE · interleave routes inside a strip of output columns."""

import math
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

WAVE = 32
THREADS = 128
GROUP_K = 16


def unpack(weight, scales, factors):
    """Independently decode both nibbles and round the scaled weight once."""
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    lut = torch.tensor(
        (*levels, *(-v for v in levels)), device=weight.device, dtype=torch.float32
    )
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2)
    blocks = scales.view(torch.float8_e4m3fn).float() * factors[:, None, None]
    return (lut[codes.long()] * blocks.repeat_interleave(16, dim=-1)).bfloat16()


def reference(
    x,
    w13,
    w2,
    w13_block_scale,
    w2_block_scale,
    w13_tensor_scale,
    w2_tensor_scale,
    topk_weights,
    topk_ids,
):
    """Check each selected expert with PyTorch matmuls."""
    w_gate_up = unpack(w13, w13_block_scale, w13_tensor_scale)
    w_down = unpack(w2, w2_block_scale, w2_tensor_scale)
    top_k = topk_ids.shape[1]
    tokens, hidden = x.shape
    experts = w_down.shape[0]
    routes = torch.zeros((tokens, top_k, hidden), device=x.device, dtype=torch.float32)

    for expert in range(experts):
        # Gather the tokens that chose this expert.
        token, slot = torch.where(topk_ids == expert)
        if token.numel() == 0:
            continue

        rows = x[token].float()

        # Project to gate and up, then apply SwiGLU.
        gate_up = torch.mm(rows, w_gate_up[expert].float().T)
        gate, up = gate_up.bfloat16().chunk(2, dim=1)
        activated = torch.nn.functional.silu(gate) * up

        # Project back to hidden width and restore each route to its slot.
        routes[token, slot] = torch.mm(activated.float(), w_down[expert].float().T)

    # Weight each route, then sum the slots for each token.
    valid = (topk_ids >= 0) & (topk_ids < experts)
    coefficients = torch.where(valid, topk_weights, 0.0)
    weighted = (routes * coefficients.unsqueeze(-1)).bfloat16()
    return weighted.float().sum(dim=1).bfloat16()


def make_inputs(tokens, hidden, experts, intermediate, top_k):
    """Create a small checkpoint on the current device."""
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(20261222)

    def weights(n, k):
        codes = torch.randint(
            256,
            (experts, n, k // 2),
            device=device,
            dtype=torch.uint8,
            generator=generator,
        )
        scales = torch.randint(
            1,
            66,
            (experts, n, k // 16),
            device=device,
            dtype=torch.uint8,
            generator=generator,
        )
        factors = (
            0.35 + 0.3 * torch.rand(experts, device=device, generator=generator)
        ) / math.sqrt(k)
        return codes, scales, factors

    x = torch.randn(
        tokens, hidden, dtype=torch.bfloat16, device=device, generator=generator
    )
    w13, w13_block_scale, w13_tensor_scale = weights(2 * intermediate, hidden)
    w2, w2_block_scale, w2_tensor_scale = weights(hidden, intermediate)
    values, ids = torch.rand(tokens, experts, device=device, generator=generator).topk(
        top_k
    )
    return (
        x,
        w13,
        w2,
        w13_block_scale,
        w2_block_scale,
        w13_tensor_scale,
        w2_tensor_scale,
        values.softmax(dim=-1),
        ids.int(),
    )


class LayerShape(NamedTuple):
    tokens: int
    hidden: int
    experts: int
    intermediate: int
    top_k: int

    @property
    def routes(self) -> int:
        return self.tokens * self.top_k


def _groups_per_window(input_width):
    # Each K16 group contributes eight packed bytes and one scale byte.
    groups = input_width // GROUP_K
    return 4 if groups % 4 == 0 else 2 if groups % 2 == 0 else 1


def _check_alignment(name, tensor, alignment):
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} must be {alignment}-byte aligned")


def _validate_inputs(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_block_scale: torch.Tensor,
    w2_block_scale: torch.Tensor,
    palette: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> LayerShape:
    operands = (
        ("x", x, torch.bfloat16, 2),
        ("w13", w13, torch.uint8, 3),
        ("w2", w2, torch.uint8, 3),
        ("w13_block_scale", w13_block_scale, torch.uint8, 3),
        ("w2_block_scale", w2_block_scale, torch.uint8, 3),
        ("palette", palette, torch.int32, 3),
        ("topk_weights", topk_weights, torch.float32, 2),
        ("topk_ids", topk_ids, torch.int32, 2),
    )
    for name, tensor, dtype, ndim in operands:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if tensor.ndim != ndim:
            raise ValueError(f"{name} must have {ndim} dimensions")
        _check_storage(name, tensor, x.device)

    tokens, hidden = x.shape
    experts, _, packed_i = w2.shape
    intermediate = packed_i * 2
    top_k = topk_ids.shape[1]
    if not 1 <= top_k <= experts:
        raise ValueError("top_k must be between 1 and the number of experts")
    if min(hidden, intermediate) <= 0 or hidden % 16 or intermediate % 16:
        raise ValueError("H and I must be positive multiples of 16")
    _check_alignment("x", x, 16)
    for name, w, s, n, k in (
        ("w13", w13, w13_block_scale, 2 * intermediate, hidden),
        ("w2", w2, w2_block_scale, hidden, intermediate),
    ):
        if w.shape != (experts, n, k // 2) or s.shape != (experts, n, k // GROUP_K):
            raise ValueError("Expected checkpoint [E,N,K/2] and scale [E,N,K/16] bytes")
        steps = _groups_per_window(k)
        _check_alignment(name, w, 16 if steps > 1 else 8)
        _check_alignment(f"{name}_block_scale", s, steps)
    if palette.shape != (2 * experts, 256, 4):
        raise ValueError("Expected palette [2E,256,4]")
    _check_alignment("palette", palette, 16)
    if topk_ids.shape != (tokens, top_k) or topk_weights.shape != topk_ids.shape:
        raise ValueError("Routing tensors must share shape [T,top_k]")
    if not torch.version.hip or torch.is_autocast_enabled("cuda"):
        raise RuntimeError("NVFP4 MoE requires ROCm with autocast disabled")
    return LayerShape(tokens, hidden, experts, intermediate, top_k)


def _check_storage(name: str, tensor: torch.Tensor, device: torch.device) -> None:
    if (
        not tensor.is_cuda
        or tensor.device != device
        or tensor.layout != torch.strided
        or not tensor.is_contiguous()
        or tensor.is_neg()
    ):
        raise ValueError(f"{name} must be contiguous on the same ROCm device as x")


def _check_buffer(
    name: str,
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if tensor.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    _check_storage(name, tensor, device)


def _silu(gate):
    # vLLM's pointwise activation rounds SiLU before multiplying by up.
    value = gate / (1.0 + fx.exp2(gate * -1.4426950408889634))
    return value.to(fx.BFloat16).to(fx.Float32)


def _output_coordinates(rows, columns, threads):
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, columns))
    )
    coordinate_tiles = fx.flat_divide(coordinates, (1, threads))
    block_coordinates = fx.slice(
        coordinate_tiles, (0, None, fx.block_idx.y, fx.block_idx.x)
    )
    coordinate = block_coordinates[fx.thread_idx.x]
    return fx.get_scalar(coordinate[0]), fx.get_scalar(coordinate[1])


@flyc.kernel
def _moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
):
    token, channel = _output_coordinates(T, H, THREADS)
    if channel < H:
        total = fx.Float32(0)
        for slot in fx.range_constexpr(TOP_K):
            route = token * TOP_K + slot
            expert = ids[route]
            if (expert >= 0) & (expert < E):
                total = total + contributions[route, channel].to(fx.Float32)
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _launch_moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_nvfp4(contributions, ids, out, T, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


def _expert_rows(packed, scales, expert):
    # Widen before applying the expert stride, before any buffer descriptor
    # is built. Offsets within the resulting matrices still fit in int32.
    index64 = expert.to(fx.Int64)
    weights = fx.slice(packed, (index64, None, None))
    factors = fx.slice(scales, (index64, None, None))
    return weights, factors


def prepare_palette(
    w13_tensor_scale: torch.Tensor, w2_tensor_scale: torch.Tensor
) -> torch.Tensor:
    """Pack both projections once per layer, in gate/up then down order."""
    device = w13_tensor_scale.device
    experts = w13_tensor_scale.numel()
    for name, scale in (("w13", w13_tensor_scale), ("w2", w2_tensor_scale)):
        _check_buffer(name, scale, (experts,), torch.float32, device)

    factors = torch.cat((w13_tensor_scale, w2_tensor_scale))
    keys = torch.arange(256, device=device, dtype=torch.uint8)
    scales = factors[:, None] * keys.view(torch.float8_e4m3fn).float()
    levels = factors.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = (scales[..., None] * levels).bfloat16()
    # Match the canonical BF16 NaN for both E4M3FN NaN codes.
    values.view(torch.int16)[:, 127::128] = 0x7FC0

    # _decode_word selects from eight low bytes followed by eight high bytes.
    pairs = values.view(torch.uint8).unflatten(-1, (8, 2))
    packed = pairs.transpose(-2, -1).contiguous().flatten(-2)
    return packed.view(torch.int32)


def _permute(hi, lo, selector):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(selector))
    )


def _decode_word(word, palette):
    # Interleave the two nibble streams into selectors for four adjacent K.
    decoded = fx.make_rmem_tensor(4, fx.Uint32)
    for half in fx.range_constexpr(2):
        codes = _permute(word >> 4, word, 0x05010400 + half * 0x02020202)
        indices = codes & 0x07070707
        low = _permute(palette[1], palette[0], indices)
        signs = (codes << 4) & 0x80808080
        high = _permute(palette[3], palette[2], indices) ^ signs
        decoded[2 * half] = _permute(high, low, 0x05010400)
        decoded[2 * half + 1] = _permute(high, low, 0x07030602)
    return decoded.load()


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _panel(block, band, strip_width, routes):
    # TODO 1. Fill in panel_number. See the lesson README.
    panel_number = None
    if panel_number is None:
        raise NotImplementedError("Fill in panel_number.")
    return panel_number


def _projection_shape(input_width, lane_limit):
    # A power-of-two lane group must partition the complete K windows.
    steps = _groups_per_window(input_width)
    chunks = input_width // (GROUP_K * steps)
    return steps, min(lane_limit, chunks & -chunks)


def _column_coordinates(routes, output_width, top_k, lanes_per_column):
    """Map the block and lane to a route, reduction lane, store column and safe read column."""
    lane = fx.thread_idx.x
    columns_per_wave = WAVE // lanes_per_column
    k_lane = lane % lanes_per_column
    num_panels = (output_width + columns_per_wave - 1) // columns_per_wave
    tokens = routes // top_k
    max_strip_width = 64
    if tokens <= 3:
        strip_width = num_panels
    else:
        strip_width = min(max_strip_width, num_panels & -num_panels)

    band = fx.block_idx.x // strip_width
    route = band % routes
    panel = _panel(fx.block_idx.x, band, strip_width, routes)
    output_column = panel * columns_per_wave + lane // lanes_per_column
    # Tail lanes read a valid weight row but skip the output store.
    safe_column = output_column
    if output_width % columns_per_wave:
        safe_column = fx.min(output_column, output_width - 1)
    return route, k_lane, output_column, safe_column


def _projection_block_view(projection_global_expert_view, block_columns, width, panel):
    projection_global_block_tiles = fx.flat_divide(
        projection_global_expert_view, (block_columns, width)
    )
    return fx.slice(projection_global_block_tiles, (None, None, panel, 0))


def _load_lane_bytes(operand_global_lane_view, count, load):
    operand_register_fragment = fx.make_rmem_tensor(count, fx.Uint8)
    fx.copy(load, operand_global_lane_view, operand_register_fragment)
    return operand_register_fragment


def _load_buffer_activation(a_global_group_view):
    # One K16 group is two 128-bit buffer loads of eight BF16 values.
    a_register_fragment = fx.make_rmem_tensor(GROUP_K, fx.BFloat16)
    a_global_vector_tiles = fx.flat_divide(a_global_group_view, (8,))
    a_register_vector_tiles = fx.flat_divide(a_register_fragment, (8,))
    load_a = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.BFloat16)
    for i in fx.range_constexpr(2):
        a_global_vector_view = fx.slice(a_global_vector_tiles, (None, i))
        a_register_vector_view = fx.slice(a_register_vector_tiles, (None, i))
        fx.copy(load_a, a_global_vector_view, a_register_vector_view)
    return a_register_fragment.load().bitcast(fx.Uint32)


def _load_activation_group(a_global_group_view):
    a_register_fragment = fx.make_rmem_tensor(GROUP_K, fx.BFloat16)
    load = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    fx.copy(load, a_global_group_view, a_register_fragment)
    return a_register_fragment.load().bitcast(fx.Uint32)


def _dequantize_group(w_register_group_view, scale_byte, palette_global_expert_view):
    key = fx.Int32(scale_byte) & 255
    palette_global_group_view = fx.slice(palette_global_expert_view, (key, None))
    palette_register_fragment = fx.make_rmem_tensor(4, fx.Int32)
    load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    fx.copy(load_palette, palette_global_group_view, palette_register_fragment)
    values = palette_register_fragment.load().bitcast(fx.Uint32)
    words = w_register_group_view.load().bitcast(fx.Uint32)
    return _decode_word(words[0], values), _decode_word(words[1], values)


def _dot_group(activation, weights, result):
    for word in fx.range_constexpr(2):
        for pair in fx.range_constexpr(4):
            idx = pair % 2
            result[idx] = _dot_bf16_pair(
                activation[word * 4 + pair], weights[word][pair], result[idx]
            )


def _weight_groups(packed, scales, expert, steps):
    weights, factors = _expert_rows(packed, scales, expert)
    return fx.flat_divide(weights, (1, 8 * steps)), fx.flat_divide(factors, (1, steps))


def _weight_copy_atoms(STEPS):
    # A four-group window needs two 128-bit copies of packed weights.
    weight_copy = fx.UniversalCopy128b() if STEPS > 1 else fx.UniversalCopy64b()
    if STEPS == 4:
        scale_copy = fx.UniversalCopy32b()
    elif STEPS == 2:
        scale_copy = fx.UniversalCopy16b()
    else:
        scale_copy = fx.UniversalCopy8b()
    return fx.make_copy_atom(weight_copy, fx.Uint8), fx.make_copy_atom(
        scale_copy, fx.Uint8
    )


def _read_group(groups, scales_view, col, block, STEPS):
    load_w, load_s = _weight_copy_atoms(STEPS)
    octets = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
    codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
    source = fx.slice(groups, (0, None, col, block))
    fx.copy(load_w, source, octets)
    src = fx.slice(scales_view, (0, None, col, block))
    fx.copy(load_s, src, codes)
    return octets, codes


def _project_group(activation, palette_rows, octets, codes, step, expert, result):
    load_palette = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    words = octets.load().bitcast(fx.Uint32)
    key = fx.Int32(codes[step]) & 255
    source = fx.slice(palette_rows, (0, 0, None, expert, key, 0))
    entry = fx.make_rmem_tensor(4, fx.Int32)
    fx.copy(load_palette, source, entry)
    values = entry.load().bitcast(fx.Uint32)
    for word in fx.range_constexpr(2):
        weight = _decode_word(words[step * 2 + word], values)
        for pair in fx.range_constexpr(4):
            idx = pair % 2
            result[idx] = _dot_bf16_pair(
                activation[word * 4 + pair], weight[pair], result[idx]
            )


def _combine(result, lanes_per_column):
    value = result[0] + result[1]
    for i in fx.range_constexpr(lanes_per_column.bit_length() - 1):
        value = value + fx.Float32(fx.shuffle_xor(value, 1 << i, WAVE))
    return value


@flyc.kernel
def _gate_up_impl(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    block_scales: fx.Tensor,
    palette: fx.Tensor,
    expert_ids: fx.Tensor,
    output: fx.Tensor,
    T: fx.Constexpr,
    E: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    TOP_K: fx.Constexpr,
    STEPS: fx.Constexpr,
    lanes_per_column: fx.Constexpr,
):
    # Bound activation reads to T contiguous rows of H BF16 values.
    a_buffer = fx.rocdl.make_buffer_tensor(a, max_size=False)
    a_global_view = fx.make_view(fx.get_iter(a_buffer), fx.make_layout((T, H), (H, 1)))
    # Logical (E, 2 * I, H) FP4 weights share one byte per pair along H.
    w_gate_up_global_view = b_packed  # (E, 2 * I, H // 2) bytes
    s_gate_up_global_view = block_scales  # (E, 2 * I, H // GROUP_K) bytes
    palette_global_view = fx.rocdl.make_buffer_tensor(palette, max_size=False)
    expert_ids_global_view = expert_ids  # (T, TOP_K)
    output_global_view = output  # (T, TOP_K, I)

    # Map this wave to a route and column panel, then assign each lane its work.
    route, k_lane, output_column, safe_column = _column_coordinates(
        T * TOP_K, I, TOP_K, lanes_per_column
    )
    token = route // TOP_K
    slot = route % TOP_K
    expert = expert_ids_global_view[token, slot]
    if (expert >= 0) & (expert < E):
        # Split the expert's two projections in their checkpoint storage units.
        w_gate_up_global_expert_view, s_gate_up_global_expert_view = _expert_rows(
            w_gate_up_global_view, s_gate_up_global_view, expert
        )
        palette_global_expert_view = fx.slice(palette_global_view, (expert, None, None))
        w_gate_up_global_expert_tiles = fx.flat_divide(
            w_gate_up_global_expert_view, (I, H // 2)
        )
        s_gate_up_global_expert_tiles = fx.flat_divide(
            s_gate_up_global_expert_view, (I, H // GROUP_K)
        )
        w_gate_global_expert_view = fx.slice(
            w_gate_up_global_expert_tiles, (None, None, 0, 0)
        )
        w_up_global_expert_view = fx.slice(
            w_gate_up_global_expert_tiles, (None, None, 1, 0)
        )
        s_gate_global_expert_view = fx.slice(
            s_gate_up_global_expert_tiles, (None, None, 0, 0)
        )
        s_up_global_expert_view = fx.slice(
            s_gate_up_global_expert_tiles, (None, None, 1, 0)
        )

        # A wave shares one token row and owns a panel of intermediate columns.
        a_global_block_tiles = fx.flat_divide(a_global_view, (1, H))
        a_global_block_view = fx.slice(a_global_block_tiles, (None, None, token, 0))
        block_columns = min(I, WAVE // lanes_per_column)
        panel = safe_column // block_columns
        row = safe_column % block_columns
        w_gate_global_block_view = _projection_block_view(
            w_gate_global_expert_view, block_columns, H // 2, panel
        )
        w_up_global_block_view = _projection_block_view(
            w_up_global_expert_view, block_columns, H // 2, panel
        )
        s_gate_global_block_view = _projection_block_view(
            s_gate_global_expert_view, block_columns, H // GROUP_K, panel
        )
        s_up_global_block_view = _projection_block_view(
            s_up_global_expert_view, block_columns, H // GROUP_K, panel
        )

        # Each lane window covers the same H positions in all five operands.
        lane_h = GROUP_K * STEPS
        a_global_lane_tiles = fx.flat_divide(a_global_block_view, (1, lane_h))
        w_gate_global_lane_tiles = fx.flat_divide(
            w_gate_global_block_view, (1, lane_h // 2)
        )
        w_up_global_lane_tiles = fx.flat_divide(
            w_up_global_block_view, (1, lane_h // 2)
        )
        s_gate_global_lane_tiles = fx.flat_divide(s_gate_global_block_view, (1, STEPS))
        s_up_global_lane_tiles = fx.flat_divide(s_up_global_block_view, (1, STEPS))
        load_weight, load_scale = _weight_copy_atoms(STEPS)
        gate_sum = fx.make_rmem_tensor(2, fx.Float32)
        up_sum = fx.make_rmem_tensor(2, fx.Float32)
        gate_sum.fill(0)
        up_sum.fill(0)
        for chunk in range(H // (lane_h * lanes_per_column)):
            window = chunk * lanes_per_column + k_lane
            a_global_lane_view = fx.slice(a_global_lane_tiles, (0, None, 0, window))
            lane_coord = (0, None, row, window)
            w_gate_global_lane_view = fx.slice(w_gate_global_lane_tiles, lane_coord)
            s_gate_global_lane_view = fx.slice(s_gate_global_lane_tiles, lane_coord)
            w_up_global_lane_view = fx.slice(w_up_global_lane_tiles, lane_coord)
            s_up_global_lane_view = fx.slice(s_up_global_lane_tiles, lane_coord)

            w_gate_register_fragment = _load_lane_bytes(
                w_gate_global_lane_view, lane_h // 2, load_weight
            )
            s_gate_register_fragment = _load_lane_bytes(
                s_gate_global_lane_view, STEPS, load_scale
            )
            w_up_register_fragment = _load_lane_bytes(
                w_up_global_lane_view, lane_h // 2, load_weight
            )
            s_up_register_fragment = _load_lane_bytes(
                s_up_global_lane_view, STEPS, load_scale
            )

            # Each K16 step reuses one activation group for both projections.
            a_global_group_tiles = fx.flat_divide(a_global_lane_view, (GROUP_K,))
            w_gate_register_group_tiles = fx.flat_divide(
                w_gate_register_fragment, (GROUP_K // 2,)
            )
            w_up_register_group_tiles = fx.flat_divide(
                w_up_register_fragment, (GROUP_K // 2,)
            )
            for step in fx.range_constexpr(STEPS):
                a_global_group_view = fx.slice(a_global_group_tiles, (None, step))
                a_register_fragment = _load_buffer_activation(a_global_group_view)
                w_gate_register_group_view = fx.slice(
                    w_gate_register_group_tiles, (None, step)
                )
                gate_weights = _dequantize_group(
                    w_gate_register_group_view,
                    s_gate_register_fragment[step],
                    palette_global_expert_view,
                )
                _dot_group(a_register_fragment, gate_weights, gate_sum)
                w_up_register_group_view = fx.slice(
                    w_up_register_group_tiles, (None, step)
                )
                up_weights = _dequantize_group(
                    w_up_register_group_view,
                    s_up_register_fragment[step],
                    palette_global_expert_view,
                )
                _dot_group(a_register_fragment, up_weights, up_sum)

        gate = _combine(gate_sum, lanes_per_column)
        up = _combine(up_sum, lanes_per_column)
        if (k_lane == 0) & (output_column < I):
            gate_value = gate.to(fx.BFloat16).to(fx.Float32)
            up_value = up.to(fx.BFloat16).to(fx.Float32)
            output_global_view[token, slot, output_column] = (
                _silu(gate_value) * up_value
            ).to(fx.BFloat16)


@flyc.jit
def _launch_gate_up_impl(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    block_scales: fx.Tensor,
    palette: fx.Tensor,
    expert_ids: fx.Tensor,
    output: fx.Tensor,
    T: fx.Constexpr,
    E: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    R = T * TOP_K
    STEPS, lanes_per_column = _projection_shape(H, 32)
    _gate_up_impl(
        a,
        b_packed,
        block_scales,
        palette,
        expert_ids,
        output,
        T,
        E,
        H,
        I,
        TOP_K,
        STEPS,
        lanes_per_column,
    ).launch(
        grid=(R * fx.ceildiv(I, WAVE // lanes_per_column), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _down_impl(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    block_scales: fx.Tensor,
    palette: fx.Tensor,
    route_weights: fx.Tensor,
    expert_ids: fx.Tensor,
    output: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    TOP_K: fx.Constexpr,
    STEPS: fx.Constexpr,
    lanes_per_column: fx.Constexpr,
):
    route, k_lane, output_column, safe_column = _column_coordinates(
        R, H, TOP_K, lanes_per_column
    )
    a_global_group_tiles = fx.flat_divide(a, (1, GROUP_K))
    palette_rows = fx.flat_divide(palette, (1, 1, 4))
    expert = expert_ids[route]
    if (expert >= 0) & (expert < E):
        groups, scales_view = _weight_groups(b_packed, block_scales, expert, STEPS)
        down_sum = fx.make_rmem_tensor(2, fx.Float32)
        down_sum.fill(0)
        for chunk in range(I // (GROUP_K * STEPS * lanes_per_column)):
            block = chunk * lanes_per_column + k_lane
            data, codes = _read_group(groups, scales_view, safe_column, block, STEPS)
            for step in fx.range_constexpr(STEPS):
                a_global_group_view = fx.slice(
                    a_global_group_tiles, (0, None, route, block * STEPS + step)
                )
                activation = _load_activation_group(a_global_group_view)
                _project_group(
                    activation, palette_rows, data, codes, step, expert, down_sum
                )

        down = _combine(down_sum, lanes_per_column)
        if (k_lane == 0) & (output_column < H):
            output[route, output_column] = (down * route_weights[route]).to(fx.BFloat16)


@flyc.jit
def _launch_down_impl(
    a: fx.Tensor,
    b_packed: fx.Tensor,
    block_scales: fx.Tensor,
    palette: fx.Tensor,
    route_weights: fx.Tensor,
    expert_ids: fx.Tensor,
    output: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    H: fx.Constexpr,
    I: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    STEPS, lanes_per_column = _projection_shape(I, 8)
    _down_impl(
        a,
        b_packed,
        block_scales,
        palette,
        route_weights,
        expert_ids,
        output,
        R,
        E,
        H,
        I,
        TOP_K,
        STEPS,
        lanes_per_column,
    ).launch(
        grid=(R * fx.ceildiv(H, WAVE // lanes_per_column), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


def workspace_shapes(shape: LayerShape):
    """Return BF16 shapes for workspace13, workspace2 and output."""
    return (
        (shape.routes, shape.intermediate),
        (shape.routes, shape.hidden),
        (shape.tokens, shape.hidden),
    )


def _view_fp8_scales_as_uint8(scales: torch.Tensor) -> torch.Tensor:
    """View E4M3FN storage as byte indices without copying the checkpoint."""
    if isinstance(scales, torch.Tensor) and scales.dtype == torch.float8_e4m3fn:
        return scales.view(torch.uint8)
    return scales


def moe_nvfp4(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_block_scale: torch.Tensor,
    w2_block_scale: torch.Tensor,
    palette: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor | None = None,
    workspace13: torch.Tensor | None = None,
    workspace2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the fused gate/up (w13) and weighted down (w2) projections.

    Each block scale holds one E4M3FN value per 16 weights along K.
    Pass the palette built from both projection scales at weight load time.
    For inference only. Output may reuse workspace13 after down projection.
    Keep all other writable regions separate from each other and the inputs.
    """
    w13_block_scale, w2_block_scale = (
        _view_fp8_scales_as_uint8(w13_block_scale),
        _view_fp8_scales_as_uint8(w2_block_scale),
    )
    shape = _validate_inputs(
        x,
        w13,
        w2,
        w13_block_scale,
        w2_block_scale,
        palette,
        topk_weights,
        topk_ids,
    )
    output = torch.empty_like(x) if out is None else out
    _check_buffer("out", output, x.shape, x.dtype, x.device)
    if shape.tokens == 0:
        return output
    largest_route_buffer = shape.routes * max(shape.hidden, shape.intermediate)
    if max(largest_route_buffer, shape.hidden * shape.intermediate) >= 2**31:
        raise ValueError("Intra-expert and workspace indices must fit in signed int32")

    size13, size2, _ = workspace_shapes(shape)
    if workspace13 is None:
        workspace13 = x.new_empty(size13)
    else:
        _check_buffer("workspace13", workspace13, size13, x.dtype, x.device)
        _check_alignment("workspace13", workspace13, 16)
    if workspace2 is None:
        workspace2 = x.new_empty(size2)
    else:
        _check_buffer("workspace2", workspace2, size2, x.dtype, x.device)
    # Gate/up writes one intermediate vector per token and selected slot.
    activated = workspace13.view(shape.tokens, shape.top_k, shape.intermediate)
    expert_ids = topk_ids.view(-1)
    route_weights = topk_weights.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        _launch_gate_up_impl(
            a=x,
            b_packed=w13,
            block_scales=w13_block_scale,
            palette=palette[: shape.experts],
            expert_ids=topk_ids,
            output=activated,
            T=shape.tokens,
            E=shape.experts,
            H=shape.hidden,
            I=shape.intermediate,
            TOP_K=shape.top_k,
            stream=stream,
        )
        _launch_down_impl(
            a=workspace13,
            b_packed=w2,
            block_scales=w2_block_scale,
            palette=palette[shape.experts :],
            route_weights=route_weights,
            expert_ids=expert_ids,
            output=workspace2,
            R=shape.routes,
            E=shape.experts,
            H=shape.hidden,
            I=shape.intermediate,
            TOP_K=shape.top_k,
            stream=stream,
        )
        # Reduce the weighted route contributions into one row per token.
        _launch_moe_nvfp4(
            contributions=workspace2,
            ids=expert_ids,
            out=output,
            T=shape.tokens,
            H=shape.hidden,
            E=shape.experts,
            TOP_K=shape.top_k,
            stream=stream,
        )
    if out is not None:
        torch.autograd.graph.increment_version(output)
    return output


def trace_inputs():
    """One live channel per projection. Track expert 2, token 0 and slot 0."""
    x = torch.zeros(2, 256, dtype=torch.bfloat16)
    x[0, 163], x[1, 163] = 2, 4
    w13 = torch.zeros(3, 512, 128, dtype=torch.uint8)
    w2 = torch.zeros(3, 256, 128, dtype=torch.uint8)
    # K index 163 is in byte 81. Intermediate channel 3 is in byte 1.
    # Both occupy the high nibble.
    w13[:, 3, 81] = 0x20
    w13[:, 259, 81] = 0x60
    w2[:, 5, 1] = 0x40
    w2[2, 5, 1] = 0xC0
    w13_block_scale = torch.full((3, 512, 16), 0x38, dtype=torch.uint8)
    w2_block_scale = torch.full((3, 256, 16), 0x38, dtype=torch.uint8)
    w13_tensor_scale = torch.full((3,), 0.5)
    w2_tensor_scale = torch.full((3,), 0.5)
    weights = torch.tensor([[0.75, 0.25], [0.5, 0.5]])
    ids = torch.tensor([[2, 0], [0, 1]], dtype=torch.int32)
    return (
        x,
        w13,
        w2,
        w13_block_scale,
        w2_block_scale,
        w13_tensor_scale,
        w2_tensor_scale,
        weights,
        ids,
    )


def solve():
    assert _panel(2115, 33, 64, 32) == 67
    cpu = trace_inputs()
    expected = reference(*cpu)

    def prepare(x, w13, w2, s13, s2, g13, g2, weights, ids):
        return x, w13, w2, s13, s2, prepare_palette(g13, g2), weights, ids

    inputs = prepare(*(t.cuda() for t in cpu))
    # Reduction can reuse workspace13 after down reads the activations.
    size13, size2, output_size = workspace_shapes(LayerShape(2, 256, 3, 256, 2))
    common = inputs[0].new_empty(max(math.prod(size13), math.prod(output_size)))
    out = common[: math.prod(output_size)].view(output_size)
    parts = inputs[0].new_full(size2, float("nan"))
    result = moe_nvfp4(
        *inputs,
        out=out,
        workspace13=common[: math.prod(size13)].view(size13),
        workspace2=parts,
    )
    assert torch.isfinite(parts).all()
    assert result is out
    torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    assert result[0, 5].item() == -1.453125

    one = tuple(t[:1] if t.ndim == 2 else t for t in inputs)
    torch.testing.assert_close(moe_nvfp4(*one).cpu(), expected[:1], rtol=0, atol=0)

    # At width 512 each projection covers 128 column groups in two strips.
    striped = make_inputs(4, 512, 4, 512, 2)
    torch.testing.assert_close(
        moe_nvfp4(*prepare(*striped)), reference(*striped), rtol=0.018, atol=0.008
    )
    # Also exercise duplicate and masked slots.
    sample = make_inputs(73, 256, 4, 256, 2)
    sample[-1][:67, 0] = 1
    sample[-1][0, 1] = 1
    sample[-1][1, 1] = -1
    sample[-1][2, 1] = 4
    actual = moe_nvfp4(*prepare(*sample))
    oracle = reference(*sample)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, oracle, rtol=0.018, atol=0.008)
    return f"out[0, 5] = {result[0, 5].item()}"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as exc:
        raise SystemExit(f"Practice not finished: {exc}") from None
