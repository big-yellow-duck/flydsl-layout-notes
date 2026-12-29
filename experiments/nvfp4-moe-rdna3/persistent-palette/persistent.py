"""NVFP4 MoE · column strips with persistent per-expert palettes."""

from typing import Literal, NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

WAVE = 32
THREADS = 128
GROUP_K = 16


class LayerShape(NamedTuple):
    tokens: int
    hidden: int
    experts: int
    intermediate: int
    top_k: int

    @property
    def routes(self) -> int:
        return self.tokens * self.top_k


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
    for w, s, n, k in (
        (w13, w13_block_scale, 2 * intermediate, hidden),
        (w2, w2_block_scale, hidden, intermediate),
    ):
        if w.shape != (experts, n, k // 2) or s.shape != (experts, n, k // 16):
            raise ValueError("Expected checkpoint [E,N,K/2] and scale [E,N,K/16] bytes")
    if palette.shape != (2 * experts, 256, 4) or palette.data_ptr() % 16:
        raise ValueError("Expected 16-byte aligned palette [2E,256,4]")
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


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


def _depth_lane(lane, lanes_per_column):
    return lane % lanes_per_column


@flyc.kernel
def _palette_impl(
    w13_tensor_scale: fx.Tensor,
    w2_tensor_scale: fx.Tensor,
    table: fx.Tensor,
    E: fx.Constexpr,
):
    expert = fx.block_idx.x // 2
    plane = fx.block_idx.x % 2
    key = fx.thread_idx.x
    scale = _decode_e4m3_scale(key)
    global_scale = (plane == 0).select(
        w13_tensor_scale[expert], w2_tensor_scale[expert]
    )
    level = scale * global_scale
    values = fx.make_rmem_tensor(8, fx.BFloat16)
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    for i in fx.range_constexpr(8):
        values[i] = (level * levels[i]).to(fx.BFloat16)
    pairs = values.load().bitcast(fx.Uint32)
    registers = fx.make_rmem_tensor(4, fx.Int32)
    for j in fx.range_constexpr(2):
        low = _permute(pairs[2 * j + 1], pairs[2 * j], 0x06040200)
        high = _permute(pairs[2 * j + 1], pairs[2 * j], 0x07050301)
        registers[j] = low.bitcast(fx.Int32)
        registers[j + 2] = high.bitcast(fx.Int32)
    rows = fx.flat_divide(table, (1, 1, 4))
    dest = fx.slice(rows, (0, 0, None, plane * E + expert, key, 0))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


@flyc.jit
def _launch_palette_impl(
    w13: fx.Tensor, w2: fx.Tensor, table: fx.Tensor, E: fx.Constexpr, stream: fx.Stream
):
    _palette_impl(w13, w2, table, E).launch(
        grid=(2 * E, 1, 1), block=(256, 1, 1), stream=stream
    )


def prepare_palette(w13_tensor_scale, w2_tensor_scale):
    """Build once per layer. Rebuild when either tensor scale changes."""
    device = w13_tensor_scale.device
    experts = w13_tensor_scale.numel()
    for name, scale in (("w13", w13_tensor_scale), ("w2", w2_tensor_scale)):
        _check_buffer(name, scale, (experts,), torch.float32, device)
    table = torch.empty((2 * experts, 256, 4), device=device, dtype=torch.int32)
    with torch.cuda.device(device):
        _launch_palette_impl(
            w13_tensor_scale,
            w2_tensor_scale,
            table,
            experts,
            fx.Stream(torch.cuda.current_stream(device)),
        )
    return table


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


def _panel(block, band, span, routes):
    panel_number = (band // routes) * span + block % span
    return panel_number


@flyc.kernel
def _project_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    # A single lane per column can give the entire wave a common address.
    # Offset BF16 rows still need a 16-bit load at the exact byte address.
    source_a = a if ALIGNED else fx.rocdl.make_buffer_tensor(a, max_size=False)
    a_groups = fx.flat_divide(source_a, (1, GROUP_K))
    STEPS = 4 if K % (4 * GROUP_K) == 0 else 1
    load_a = fx.make_copy_atom(
        fx.UniversalCopy128b() if ALIGNED else fx.rocdl.BufferCopy16b(0), fx.BFloat16
    )
    load_w = fx.make_copy_atom(
        (fx.UniversalCopy128b() if STEPS > 1 else fx.UniversalCopy64b())
        if ALIGNED
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    load_s = fx.make_copy_atom(
        (fx.UniversalCopy32b() if STEPS == 4 else fx.UniversalCopy16b())
        if ALIGNED and STEPS > 1
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    lane = fx.thread_idx.x
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (GROUP_K * STEPS)
    SUB = min(32 if PAIR else 8, CHUNKS & -CHUNKS)
    COLS = WAVE // SUB
    limb = _depth_lane(lane, SUB)
    WIDTH = 64
    COLUMNS = (N + COLS - 1) // COLS
    SPAN = COLUMNS if R <= 3 * TOP_K else min(WIDTH, COLUMNS & -COLUMNS)
    band = fx.block_idx.x // SPAN
    route = band % R
    panel = _panel(fx.block_idx.x, band, SPAN, R)
    requested = panel * COLS + lane // SUB
    column = requested if N % COLS == 0 else fx.min(requested, N - 1)
    activation = fx.make_rmem_tensor(8, fx.Uint32)
    main_sum = fx.make_rmem_tensor(2, fx.Float32)
    up_sum = fx.make_rmem_tensor(2, fx.Float32)
    palette_rows = fx.flat_divide(palette, (1, 1, 4))
    load_palette = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)

    def read_group(groups, scales_view, col, block, octets, codes):
        source = fx.slice(groups, (0, None, col, block))
        fx.copy(load_w, source, octets)
        src = fx.slice(scales_view, (0, None, col, block))
        fx.copy(load_s, src, codes)

    def project_group(octets, codes, step, bank, result):
        words = octets.load().bitcast(fx.Uint32)
        key = fx.Int32(codes[step]) & 255
        source = fx.slice(palette_rows, (0, 0, None, bank, key, 0))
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

    def combine(result):
        value = result[0] + result[1]
        for i in fx.range_constexpr(SUB.bit_length() - 1):
            value = value + fx.Float32(fx.shuffle_xor(value, 1 << i, WAVE))
        return value

    expert = ids[route]
    if (expert >= 0) & (expert < E):
        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
        scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        bank = expert
        input_row = route // TOP_K if PAIR else route
        main_sum.fill(0)
        up_sum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for chunk in range(K // (GROUP_K * STEPS * SUB)):
            block = chunk * SUB + limb
            read_group(groups, scales_view, column, block, main, codes)
            if fx.const_expr(PAIR):
                read_group(groups, scales_view, column + N, block, up_data, up_codes)
            for step in fx.range_constexpr(STEPS):
                stage = block * STEPS + step
                gathered = fx.make_rmem_tensor(GROUP_K, fx.BFloat16)
                src = fx.slice(a_groups, (0, None, input_row, stage))
                if fx.const_expr(ALIGNED):
                    fx.copy(load_a, src, gathered)
                else:
                    for j in fx.range_constexpr(16):
                        fx.copy(
                            load_a,
                            fx.slice(fx.flat_divide(src, (1,)), (None, j)),
                            fx.slice(fx.flat_divide(gathered, (1,)), (None, j)),
                        )
                packed_a = gathered.load().bitcast(fx.Uint32)
                for j in fx.range_constexpr(8):
                    activation[j] = packed_a[j]
                project_group(main, codes, step, bank, main_sum)
                if fx.const_expr(PAIR):
                    project_group(up_data, up_codes, step, bank, up_sum)

        projected = combine(main_sum)
        other = fx.Float32(0)
        if fx.const_expr(PAIR):
            other = combine(up_sum)
        if (limb == 0) & (requested < N):
            if fx.const_expr(PAIR):
                gate = projected.to(fx.BFloat16).to(fx.Float32)
                up = other.to(fx.BFloat16).to(fx.Float32)
                output[route, column] = (_silu(gate) * up).to(fx.BFloat16)
            else:
                output[route, column] = (projected * weights[route]).to(fx.BFloat16)


@flyc.jit
def _launch_project_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    PAIR: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    stream: fx.Stream,
):
    STEPS = 4 if K % (4 * GROUP_K) == 0 else 1
    # A power-of-two lane group must partition the complete K windows.
    CHUNKS = K // (GROUP_K * STEPS)
    SUB = min(32 if PAIR else 8, CHUNKS & -CHUNKS)
    _project_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        ids,
        R,
        E,
        output,
        N,
        K,
        TOP_K,
        PAIR,
        ALIGNED,
    ).launch(
        grid=(R * fx.ceildiv(N, WAVE // SUB), 1, 1),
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
    if workspace2 is None:
        workspace2 = x.new_empty(size2)
    else:
        _check_buffer("workspace2", workspace2, size2, x.dtype, x.device)
    activated = workspace13
    expert_ids = topk_ids.view(-1)
    route_weights = topk_weights.view(-1)

    def project(
        stage: Literal["gate_up", "down"],
        inputs: torch.Tensor,
        packed_weights: torch.Tensor,
        scales: torch.Tensor,
        palette: torch.Tensor,
        destination: torch.Tensor,
    ) -> None:
        # Each output row belongs to a route. N and K follow the data flow.
        aligned = (
            inputs.data_ptr() % 16 == 0
            and packed_weights.data_ptr() % 16 == 0
            and scales.data_ptr() % 4 == 0
        )
        _launch_project_impl(
            a=inputs,
            packed=packed_weights,
            scales=scales,
            palette=palette,
            weights=route_weights,
            ids=expert_ids,
            R=shape.routes,
            E=shape.experts,
            output=destination,
            N=destination.shape[1],
            K=inputs.shape[1],
            TOP_K=shape.top_k,
            PAIR=stage == "gate_up",
            ALIGNED=aligned,
            stream=stream,
        )

    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        project(
            "gate_up",
            inputs=x,
            packed_weights=w13,
            scales=w13_block_scale,
            palette=palette[: shape.experts],
            destination=activated,
        )
        project(
            "down",
            inputs=activated,
            packed_weights=w2,
            scales=w2_block_scale,
            palette=palette[shape.experts :],
            destination=workspace2,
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
