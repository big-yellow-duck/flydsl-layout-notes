# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""NVFP4 MoE · reuse expert panels across the live rows of a prefill tile."""

import math
from dataclasses import dataclass
from enum import Enum

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

# FlyDSL specializes on (activation, gate beta, up beta). Down is ungated.
DOWN = ("down", 0.0, 0.0)
SCALE_CODES = 256
PALETTE_WORDS = 4
MAX_LOCAL_ROUTES = 1024
WAVE = 32
THREADS = 128
MMA = 16
GROUP_K = 16
DOT_ROWS = 4
DOT_LIMIT = 4
BLOCK_M = 3 * MMA
BLOCK = 64
TAIL_ROWS = 2 * MMA


def dot_layout(k: int, pair: bool, steps: int) -> tuple[int, int]:
    # A power-of-two lane group must partition the complete K windows.
    if k % (steps * GROUP_K):
        steps = 1
    chunks = k // (GROUP_K * steps)
    return steps, min(WAVE if pair else 8, chunks & -chunks)


def wave_layout(k: int) -> tuple[int, int]:
    """K16 groups per lane and half-waves sharing a packed WMMA window."""
    if k % 256 == 0:
        return 8, 2
    if k % 128 == 0:
        return 4, 2
    if k % 64 == 0:
        return 4, 1
    return 1, 1


class Schedule(Enum):
    """Each schedule names the lesson that introduced its work assignment."""

    STRIPS = "decode/small/08"
    BATCHED = "decode/batched/07"
    MIXED = "decode/batched/09"
    LONG = "prefil/10"


@dataclass(frozen=True)
class ShapeConfig:
    # Inclusive limits for direct order, STRIPS, BATCHED and MIXED.
    limits: tuple[int, int, int, int]
    mixed_rows: int = MMA
    # LONG can switch down to cooperative tiles before the gate.
    wave_gate_limit: int = 0
    # Maximum route count that keeps the 128-row cooperative gate; zero means
    # 128 per expert.
    cooperative_route_limit: int = 0
    # LONG gate height above cooperative_route_limit.
    large_rows: int = 96
    # K16 groups per dot lane. BATCHED also covers busy experts.
    gate_steps: int = 4
    down_steps: int = 4
    batched_steps: int = 4

    def schedule(self, tokens: int) -> Schedule:
        for upper, schedule in zip(self.limits[1:], Schedule):
            if tokens <= upper:
                return schedule
        return Schedule.LONG

    def direct_order(self, tokens: int) -> bool:
        return tokens <= self.limits[0]

    def block_rows(self, schedule: Schedule) -> int:
        if schedule is Schedule.LONG:
            return BLOCK
        if schedule is Schedule.MIXED:
            return self.mixed_rows
        return MMA

    def gate_rows(
        self, schedule: Schedule, tokens: int, routes: int, experts: int
    ) -> int:
        # Zero means the gate needs no separate descriptor list.
        if schedule in (Schedule.BATCHED, Schedule.MIXED):
            return DOT_ROWS
        if schedule is Schedule.LONG:
            if tokens <= self.wave_gate_limit:
                return BLOCK_M
            limit = self.cooperative_route_limit or 128 * experts
            return 128 if routes <= limit else self.large_rows
        return 0


_DEFAULT = ShapeConfig((3, 12, 128, 1536))
_GFX1151 = {
    # (hidden, intermediate, experts, top_k)
    (2048, 512, 256, 2): ShapeConfig((3, 48, 128, 1536)),
    (2048, 512, 256, 8): ShapeConfig(
        (3, 12, 128, 639),
        mixed_rows=BLOCK_M,
        wave_gate_limit=2048,
        cooperative_route_limit=36608,
    ),
    (2048, 512, 256, 16): ShapeConfig((3, 12, 96, 1536)),
    (2048, 512, 512, 8): ShapeConfig((3, 12, 128, 1536)),
    (2048, 768, 128, 8): ShapeConfig(
        (3, 12, 104, 319), mixed_rows=BLOCK_M, wave_gate_limit=1280
    ),
    (2304, 1152, 128, 8): ShapeConfig(
        (2, 8, 20, 448),
        mixed_rows=BLOCK_M,
        wave_gate_limit=1280,
        large_rows=128,
        gate_steps=1,
        down_steps=2,
        batched_steps=1,
    ),
    (2560, 640, 512, 10): ShapeConfig(
        (3, 12, 63, 1023),
        mixed_rows=BLOCK_M,
        wave_gate_limit=2304,
        gate_steps=1,
        down_steps=2,
    ),
    (2816, 704, 128, 8): ShapeConfig(
        (3, 12, 48, 255),
        mixed_rows=BLOCK_M,
        wave_gate_limit=1280,
        gate_steps=1,
        down_steps=1,
        batched_steps=1,
    ),
}


def _check_shape(tokens, hidden, experts, intermediate, top_k):
    if any(type(n) is not int for n in (tokens, hidden, experts, intermediate, top_k)):
        raise TypeError("Expected integer dimensions (T, H, E, I, S)")
    if tokens < 0 or min(hidden, experts, intermediate, top_k) < 1 or top_k > experts:
        raise ValueError("Use T >= 0, positive widths and 1 <= S <= E")

    if hidden % GROUP_K or intermediate % GROUP_K:
        raise ValueError("H and I must be positive multiples of 16")
    routes = tokens * top_k
    if max(routes * hidden, routes * intermediate, hidden * intermediate) >= 2**31:
        raise ValueError("Intra-expert and workspace indices must fit in signed int32")


def _on_gfx1151():
    return (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties().gcnArchName.startswith("gfx1151")
    )


def select_config(hidden=2048, intermediate=512, experts=256, top_k=8, gfx1151=None):
    """Return the tuned kernel layout for (H,I,E,S) on the current device."""
    if gfx1151 is None:
        gfx1151 = _on_gfx1151()
    if not gfx1151:
        return _DEFAULT
    return _GFX1151.get((hidden, intermediate, experts, top_k), _DEFAULT)


def select_schedule(tokens, hidden=2048, experts=256, intermediate=512, top_k=8):
    """Choose the graph for (T,H,E,I,S) on the current device."""
    _check_shape(tokens, hidden, experts, intermediate, top_k)
    return select_config(hidden, intermediate, experts, top_k).schedule(tokens)


# Existing replay drivers use the original selector names.
Config = Schedule


def _gate_activation(activation):
    """Use one immutable specialization key for every gate/up kernel."""
    if activation in ("silu", "gelu_tanh"):
        return activation, 0.0, 0.0
    if (
        isinstance(activation, tuple)
        and len(activation) == 3
        and activation[0] == "situ"
    ):
        _, beta, linear_beta = activation
        if beta is None or not math.isfinite(beta) or beta <= 0:
            raise ValueError("SiTU requires a finite positive gate cap")
        if linear_beta is not None and not math.isfinite(linear_beta):
            raise ValueError("SiTU requires a finite up cap or None")
        return "situ", float(beta), float(linear_beta or 0.0)
    raise ValueError("Use 'silu', 'gelu_tanh' or ('situ', gate_cap, up_cap)")


@dataclass(frozen=True)
class _Plan:
    schedule: Schedule
    direct_order: bool
    rows: int
    gate_rows: int
    gate_dot: tuple[int, int]
    down_dot: tuple[int, int]


def _resolve(shape, config):
    _check_shape(*shape)
    if config is not None and not isinstance(config, Schedule):
        raise TypeError("Pass a Schedule member or omit config for automatic dispatch")
    tokens, hidden, experts, intermediate, top_k = shape
    tuned = select_config(hidden, intermediate, experts, top_k)
    schedule = tuned.schedule(tokens) if config is None else config
    gate_steps = (
        tuned.batched_steps if schedule is Schedule.BATCHED else tuned.gate_steps
    )
    routes = tokens * top_k
    return _Plan(
        schedule,
        schedule is Schedule.STRIPS and tuned.direct_order(tokens),
        tuned.block_rows(schedule),
        tuned.gate_rows(schedule, tokens, routes, experts),
        dot_layout(hidden, True, gate_steps),
        dot_layout(intermediate, False, tuned.down_steps),
    )


def unpack(weight, scales, factors):
    """Independently decode both nibbles and round the scaled weight once."""
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    lut = torch.tensor(
        (*levels, *(-v for v in levels)), device=weight.device, dtype=torch.float32
    )
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2)
    blocks = scales.view(torch.float8_e4m3fn).float() * factors[:, None, None]
    return (lut[codes.long()] * blocks.repeat_interleave(16, dim=-1)).bfloat16()


def reference(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, *, activation="silu"):
    """Check each selected expert with PyTorch matmuls."""
    kind, beta, linear_beta = _gate_activation(activation)
    w_gate_up = unpack(w1, s1, g1)
    w_down = unpack(w2, s2, g2)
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

        # Project to gate and up, then apply the gated activation.
        gate_up = torch.mm(rows, w_gate_up[expert].float().T)
        gate, up = gate_up.bfloat16().chunk(2, dim=1)
        if kind == "situ":
            g, u = gate.float(), up.float()
            if linear_beta > 0:
                u = linear_beta * torch.tanh(u / linear_beta)
            activated = (beta * torch.tanh(g / beta) * torch.sigmoid(g) * u).bfloat16()
        elif kind == "gelu_tanh":
            activated = torch.nn.functional.gelu(gate, approximate="tanh") * up
        else:
            activated = torch.nn.functional.silu(gate) * up

        # Project back to hidden width and restore each route to its slot.
        routes[token, slot] = torch.mm(activated.float(), w_down[expert].float().T)

    # Weight each route, then sum the slots for each token.
    valid = (topk_ids >= 0) & (topk_ids < experts)
    coefficients = torch.where(valid, topk_weights, 0.0)
    weighted = (routes * coefficients.unsqueeze(-1)).bfloat16()
    return weighted.float().sum(dim=1).bfloat16()


def trace_inputs():
    """One live channel per projection. Track expert 2, token 0 and slot 0."""
    x = torch.zeros(2, 256, dtype=torch.bfloat16)
    x[0, 163], x[1, 163] = 2, 4
    w1 = torch.zeros(3, 512, 128, dtype=torch.uint8)
    w2 = torch.zeros(3, 256, 128, dtype=torch.uint8)
    # K index 163 is in byte 81. Intermediate channel 3 is in byte 1.
    # Both occupy the high nibble.
    w1[:, 3, 81] = 0x20
    w1[:, 259, 81] = 0x60
    w2[:, 5, 1] = 0x40
    w2[2, 5, 1] = 0xC0
    s1 = torch.full((3, 512, 16), 0x38, dtype=torch.uint8)
    s2 = torch.full((3, 256, 16), 0x38, dtype=torch.uint8)
    g1 = torch.full((3,), 0.5)
    g2 = torch.full((3,), 0.5)
    weights = torch.tensor([[0.75, 0.25], [0.5, 0.5]])
    ids = torch.tensor([[2, 0], [0, 1]], dtype=torch.int32)
    return x, w1, w2, s1, s2, g1, g2, weights, ids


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
    w1, s1, g1 = weights(2 * intermediate, hidden)
    w2, s2, g2 = weights(hidden, intermediate)
    values, ids = torch.rand(tokens, experts, device=device, generator=generator).topk(
        top_k
    )
    return x, w1, w2, s1, s2, g1, g2, values.softmax(dim=-1), ids.int()


def prepare(x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, workspace):
    operands = (
        ("x", x, torch.bfloat16, 2),
        ("w1", w1, torch.uint8, 3),
        ("w2", w2, torch.uint8, 3),
        ("s1", s1, torch.uint8, 3),
        ("s2", s2, torch.uint8, 3),
        ("g1", g1, torch.float32, 1),
        ("g2", g2, torch.float32, 1),
        ("topk_weights", topk_weights, torch.float32, 2),
        ("topk_ids", topk_ids, torch.int32, 2),
    )
    buffers = {}
    for name, tensor, dtype, ndim in operands:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
            raise TypeError(f"{name} must be a {dtype} tensor")
        if tensor.ndim != ndim:
            raise ValueError(f"{name} must have {ndim} dimensions")
        check_storage(name, tensor, x.device)
        buffers[name] = tensor

    tokens, hidden = x.shape
    experts, _, packed_i = w2.shape
    intermediate = packed_i * 2
    top_k = topk_ids.shape[1]
    _check_shape(tokens, hidden, experts, intermediate, top_k)
    for w, s, g, n, k in (
        (w1, s1, g1, 2 * intermediate, hidden),
        (w2, s2, g2, hidden, intermediate),
    ):
        if w.shape != (experts, n, k // 2) or s.shape != (experts, n, k // 16):
            raise ValueError("Expected checkpoint [E,N,K/2] and scale [E,N,K/16] bytes")
        if g.shape != (experts,):
            raise ValueError("Expected a global multiplier per expert")
    if topk_ids.shape != (tokens, top_k) or topk_weights.shape != topk_ids.shape:
        raise ValueError("Routing tensors must share shape [T,top_k]")
    if not torch.version.hip or torch.is_autocast_enabled("cuda"):
        raise RuntimeError("NVFP4 MoE requires ROCm with autocast disabled")
    if out is None:
        out = torch.empty_like(x)
    if workspace is None:
        workspace = {}
    if not isinstance(workspace, dict):
        raise TypeError("workspace must be a dictionary of preallocated tensors")
    check_buffer("out", out, x.shape, x.dtype, x.device, buffers)
    buffers["out"] = out
    return out, (tokens, hidden, experts, intermediate, top_k), workspace, buffers


def check_storage(name, tensor, device):
    if (
        not tensor.is_cuda
        or tensor.device != device
        or tensor.layout != torch.strided
        or not tensor.is_contiguous()
        or tensor.is_neg()
    ):
        raise ValueError(f"{name} must be contiguous on the same ROCm device as x")
    if torch.is_grad_enabled() and tensor.requires_grad:
        raise RuntimeError(f"{name} requires gradients, but MoE is inference-only")


def check_buffer(name, tensor, shape, dtype, device, buffers):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if tensor.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    check_storage(name, tensor, device)
    start, size = tensor.data_ptr(), tensor.numel() * tensor.element_size()
    for other_name, other in buffers.items():
        other_start = other.data_ptr()
        other_size = other.numel() * other.element_size()
        if (
            size
            and other_size
            and start < other_start + other_size
            and other_start < start + size
        ):
            raise ValueError(f"{name} must not overlap {other_name}")


def scratch(spec, device, workspace, buffers):
    result = {}
    for name, shape, dtype in spec:
        if name in workspace:
            tensor = workspace[name]
            check_buffer(name, tensor, shape, dtype, device, buffers)
        else:
            tensor = torch.empty(shape, dtype=dtype, device=device)
        result[name] = tensor
        buffers[name] = tensor
    return result


def tile_capacity(routes, experts, block_m):
    # sum(ceil(M_e/BM)) <= ceil(sum(M_e)/BM) + active_experts - 1.
    return max(0, min(routes, math.ceil(routes / block_m) + min(experts, routes) - 1))


def _gate_rows(routes, experts):
    """Use four 32-row wave groups while the mean fits a 128-row tile."""
    # TODO 1. Fill in fits_gate. See the lesson README.
    fits_gate = None
    if fits_gate is None:
        raise NotImplementedError("Fill in fits_gate.")
    return 128 if fits_gate else 96


def _row_waves(height):
    """Number of wave groups along M. Two waves in each group cover N."""
    # TODO 2. Fill in groups. See the lesson README.
    groups = None
    if groups is None:
        raise NotImplementedError("Fill in groups.")
    return groups


def _workspace_spec(shape, config=None):
    """Use (T,H,E,I,S) and the same preset as moe_nvfp4 for graph allocation."""
    plan = _resolve(shape, config)
    tokens, hidden, experts, intermediate, top_k = shape
    if not tokens:
        return []
    routes = tokens * top_k
    schedule = plan.schedule
    spec = [
        ("activated", (routes, intermediate), torch.bfloat16),
        ("parts", (routes, hidden), torch.bfloat16),
    ]
    if schedule is Schedule.STRIPS:
        spec.append(("palette", (2 * min(experts, routes), 256, 4), torch.int32))
        return spec

    def descriptors(name, rows):
        return (name, (tile_capacity(routes, experts, rows), 3), torch.int32)

    counters = 4 if schedule is Schedule.LONG else 3
    spec.extend(
        [
            ("sorted_ids", (routes,), torch.int32),
            descriptors("tiles", plan.rows),
            ("total", (counters,), torch.int32),
            ("palette", (2 * experts, 256, 4), torch.int32),
        ]
    )
    if schedule in (Schedule.BATCHED, Schedule.LONG):
        spec.append(descriptors("gate_tiles", plan.gate_rows))
    elif schedule is Schedule.MIXED:
        spec.append(("light", (min(routes, experts), 3), torch.int32))
    if schedule is Schedule.LONG:
        spec.append(("short_down", (experts, 3), torch.int32))
    # The local scan packs the tile count into ten bits. With 1024 distinct
    # experts the count can overflow, so use the global worklist.
    if (
        routes > MAX_LOCAL_ROUTES
        or experts >= MAX_LOCAL_ROUTES
        or schedule is Schedule.LONG
    ):
        spec.extend(
            (name, (experts,), torch.int32) for name in ("counts", "offsets", "cursors")
        )
    return spec


def moe_nvfp4(
    x,
    w1,
    w2,
    s1,
    s2,
    g1,
    g2,
    topk_weights,
    topk_ids,
    *,
    out=None,
    workspace=None,
    config=None,
    activation="silu",
):
    """Evaluate a routed W4A16 gated layer from original NVFP4 checkpoint bytes.

    Use "silu", "gelu_tanh" or ("situ", gate_cap, up_cap) for activation.
    Omit config to select from (T,H,E,I,S), or pin one Schedule before capture.
    For a preallocated workspace, use _workspace_spec(shape, config).
    """
    supplied_out = out is not None
    # The checkpoint may expose its E4M3FN storage as floats or raw bytes.
    if isinstance(s1, torch.Tensor) and s1.dtype == torch.float8_e4m3fn:
        s1 = s1.view(torch.uint8)
    if isinstance(s2, torch.Tensor) and s2.dtype == torch.float8_e4m3fn:
        s2 = s2.view(torch.uint8)
    out, shape, workspace, buffers = prepare(
        x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, workspace
    )
    gate_act = _gate_activation(activation)
    with torch.cuda.device(x.device):
        plan = _resolve(shape, config)
    T, H, E, intermediate, TOP_K = shape
    if T == 0:
        return out
    R = T * TOP_K
    schedule = plan.schedule
    spec = _workspace_spec(shape, schedule)
    storage = scratch(spec, x.device, workspace, buffers)
    if storage["palette"].data_ptr() % 16:
        raise ValueError("palette must be 16-byte aligned")
    act, parts = storage["activated"], storage["parts"]
    table = storage["palette"]
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    with torch.cuda.device(x.device):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        if schedule is Schedule.STRIPS:
            banks = min(E, R)
            strips = not plan.direct_order
            _launch_palette_impl(g1, g2, table, ids, E, banks, False, stream)
            _launch_direct_impl(
                x,
                w1,
                s1,
                table[:banks],
                weights,
                ids,
                R,
                E,
                act,
                intermediate,
                H,
                TOP_K,
                gate_act,
                plan.gate_dot,
                _aligned(x, w1, s1, 4),
                strips,
                stream,
            )
            _launch_direct_impl(
                act,
                w2,
                s2,
                table[banks:],
                weights,
                ids,
                R,
                E,
                parts,
                H,
                intermediate,
                TOP_K,
                DOWN,
                plan.down_dot,
                _aligned(act, w2, s2, 4),
                strips,
                stream,
            )
            _launch_direct_reduce_impl(parts, ids, out, T, H, E, TOP_K, stream)
        else:
            _schedule(ids, storage, R, E, plan, stream)
            # A sparse global worklist already has per-expert counts.
            sparse = R < E and "counts" in storage
            _launch_palette_impl(
                g1,
                g2,
                table,
                storage["counts"] if sparse else ids,
                E,
                E,
                sparse,
                stream,
            )
            _gate(x, w1, s1, weights, storage, shape, plan, gate_act, stream)
            _down(w2, s2, weights, storage, shape, plan, stream)
            # Measured on long 2048-wide top-8 reductions. Keep the original
            # launch for widths and fan-outs outside that comparison.
            wide = schedule is Schedule.LONG and H == 2048 and TOP_K == 8
            workers = 768 if wide else THREADS
            _launch_moe_nvfp4(
                parts, ids, out, storage["total"], T, H, E, TOP_K, workers, stream
            )

    if supplied_out:
        torch.autograd.graph.increment_version(out)
    return out


def _aligned(a, w, scales, width):
    return (
        a.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and scales.data_ptr() % width == 0
    )


def _schedule(ids, storage, routes, experts, plan, stream):
    rows, schedule = plan.rows, plan.schedule
    mixed = schedule is Schedule.MIXED
    sorted_ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    # The JIT removes unused lists. Pass an existing rank-two
    # tensor for each absent argument, without allocating extra descriptors.
    gate_tiles = storage.get("light", storage.get("gate_tiles", tiles))
    if "counts" not in storage:
        threads = WAVE * math.ceil(max(routes, experts) / WAVE)
        _launch_schedule_impl(
            ids,
            sorted_ids,
            tiles,
            gate_tiles,
            total,
            routes,
            experts,
            rows,
            plan.gate_rows,
            mixed,
            threads,
            stream,
        )
    else:
        _launch_worklist_impl(
            ids,
            storage["counts"],
            storage["offsets"],
            storage["cursors"],
            sorted_ids,
            tiles,
            gate_tiles,
            storage.get("short_down", tiles),
            total,
            routes,
            experts,
            rows,
            plan.gate_rows,
            mixed,
            stream,
        )


def _gate(x, w1, s1, weights, storage, shape, plan, activation, stream):
    _, H, E, intermediate, TOP_K = shape
    rows, schedule = plan.rows, plan.schedule
    act, table = storage["activated"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    if schedule is Schedule.LONG:
        rows, tiles, total = plan.gate_rows, storage["gate_tiles"], total[2:]
    if schedule is Schedule.LONG and rows != BLOCK_M:
        _launch_cooperative_impl(
            x,
            w1,
            s1,
            table[:E],
            weights,
            ids,
            tiles,
            total,
            act,
            intermediate,
            H,
            TOP_K,
            activation,
            rows,
            _aligned(x, w1, s1, 2),
            tiles.shape[0],
            stream,
        )
    elif schedule is not Schedule.BATCHED:
        _launch_wave_impl(
            x,
            w1,
            s1,
            table[:E],
            weights,
            ids,
            tiles,
            tiles,
            total,
            act,
            intermediate,
            H,
            TOP_K,
            activation,
            _aligned(x, w1, s1, 8),
            rows,
            False,
            w1.numel() >= 2**31,
            tiles.shape[0],
            stream,
        )
    if schedule in (Schedule.BATCHED, Schedule.MIXED):
        dots = storage["light"] if schedule is Schedule.MIXED else storage["gate_tiles"]
        stride = 16 if schedule is Schedule.MIXED and shape[0] * TOP_K > 5 * E else 0
        _launch_dot_gate_impl(
            x,
            w1,
            s1,
            table[:E],
            ids,
            dots,
            total[2:],
            act,
            intermediate,
            H,
            TOP_K,
            activation,
            plan.gate_dot,
            _aligned(x, w1, s1, 4),
            stride,
            stride or dots.shape[0],
            stream,
        )


def _down(w2, s2, weights, storage, shape, plan, stream):
    _, H, E, intermediate, TOP_K = shape
    act, parts, table = storage["activated"], storage["parts"], storage["palette"]
    ids, tiles, total = storage["sorted_ids"], storage["tiles"], storage["total"]
    if plan.schedule is not Schedule.LONG:
        _launch_wave_impl(
            act,
            w2,
            s2,
            table[E:],
            weights,
            ids,
            tiles,
            storage.get("light", tiles),
            total,
            parts,
            H,
            intermediate,
            TOP_K,
            DOWN,
            _aligned(act, w2, s2, 8),
            plan.rows,
            plan.schedule is Schedule.MIXED,
            w2.numel() >= 2**31,
            tiles.shape[0],
            stream,
        )
        return
    for work, count, height in (
        (tiles, total, BLOCK),
        (storage["short_down"], total[3:], TAIL_ROWS),
    ):
        _launch_cooperative_impl(
            act,
            w2,
            s2,
            table[E:],
            weights,
            ids,
            work,
            count,
            parts,
            H,
            intermediate,
            TOP_K,
            DOWN,
            height,
            _aligned(act, w2, s2, 2),
            work.shape[0],
            stream,
        )


@flyc.kernel
def _moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    WORKERS: fx.Constexpr,
):
    token, channel = _output_coordinates(T, H, WORKERS)
    if channel < H:
        total = fx.Float32(0)
        # A full worklist proves that down wrote every route. This test
        # is uniform for the whole grid and uses the current replay's count.
        all_valid = tile_count[1] == T * TOP_K
        if all_valid:
            for slot in fx.range_constexpr(TOP_K):
                route = token * TOP_K + slot
                contribution = contributions[route, channel].to(fx.Float32)
                total = total + contribution
        else:
            # Invalid routes have no initialized contribution. Skip them
            # even when the caller reuses a buffer from a previous replay.
            for slot in fx.range_constexpr(TOP_K):
                route = token * TOP_K + slot
                expert = ids[route]
                if (expert >= 0) & (expert < E):
                    contribution = contributions[route, channel].to(fx.Float32)
                    total = total + contribution
        out[token, channel] = total.to(fx.BFloat16)


@flyc.jit
def _launch_moe_nvfp4(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    tile_count: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    WORKERS: fx.Constexpr,
    stream: fx.Stream,
):
    _moe_nvfp4(contributions, ids, out, tile_count, T, H, E, TOP_K, WORKERS).launch(
        grid=(fx.ceildiv(H, WORKERS), T, 1),
        block=(WORKERS, 1, 1),
        stream=stream,
    )


def _expert_rows(packed, scales, expert):
    # Widen before applying the expert stride, before any buffer descriptor
    # is built. Offsets within the resulting matrices still fit in int32.
    index64 = expert.to(fx.Int64)
    weights = fx.slice(packed, (index64, None, None))
    factors = fx.slice(scales, (index64, None, None))
    return weights, factors


def _softcap(x, beta):
    # Compute beta * tanh(x / beta) without a tanhf libcall or exp overflow.
    z = fx.absf(x) * (1.0 / beta)
    decay = fx.exp2(z * (-2.0 * math.log2(math.e)))
    capped = fx.copysign((1.0 - decay) / (1.0 + decay) * beta, x)
    # Avoid cancellation near zero, where tanh(z) rounds to z in FP32.
    return (z < 2.0**-12).select(x, capped)


def _activate_and_mul(gate, up, act):
    activation, beta, linear_beta = act
    # Match vLLM's BF16 projection rounding.
    gate = gate.to(fx.BFloat16).to(fx.Float32)
    up = up.to(fx.BFloat16).to(fx.Float32)
    if activation == "situ":
        # SiTU uses the original gate for sigmoid and rounds only the product.
        sigmoid = 1.0 / (1.0 + fx.exp2(gate * -math.log2(math.e)))
        if linear_beta > 0:
            up = _softcap(up, linear_beta)
        return (_softcap(gate, beta) * sigmoid * up).to(fx.BFloat16)
    if activation == "silu":
        arg = gate
    elif activation == "gelu_tanh":
        # (1 + tanh(x)) / 2 = sigmoid(2x). Avoid a device tanhf libcall.
        cube = gate * gate * gate
        arg = (gate + cube * 0.044715) * math.sqrt(8.0 / math.pi)
    else:
        raise ValueError(f"Unsupported RDNA 3 NVFP4 MoE activation: {activation}")
    value = gate / (1.0 + fx.exp2(arg * -math.log2(math.e)))
    return (value.to(fx.BFloat16).to(fx.Float32) * up).to(fx.BFloat16)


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


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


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
    return decoded.load().bitcast(fx.BFloat16)


def _write_palette(table, row, key, scale, factor):
    level = scale * factor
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
    dest = fx.slice(rows, (0, 0, None, row, key, 0))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


@flyc.kernel
def _palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    routing: fx.Tensor,
    E: fx.Constexpr,
    BANKS: fx.Constexpr,
    USE_COUNTS: fx.Constexpr,
):
    # Short direct batches own one bank per route, including duplicate IDs.
    bank = fx.block_idx.x % BANKS
    expert = routing[bank] if BANKS < E else bank
    valid = (expert >= 0) & (expert < E)
    if fx.const_expr(USE_COUNTS):
        valid = routing[bank] > 0
    if valid:
        key = fx.thread_idx.x
        factor = (fx.block_idx.x < BANKS).select(g1[expert], g2[expert])
        _write_palette(table, fx.block_idx.x, key, _decode_e4m3_scale(key), factor)


@flyc.jit
def _launch_palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    routing: fx.Tensor,
    E: fx.Constexpr,
    BANKS: fx.Constexpr,
    USE_COUNTS: fx.Constexpr,
    stream: fx.Stream,
):
    _palette_impl(g1, g2, table, routing, E, BANKS, USE_COUNTS).launch(
        grid=(2 * BANKS, 1, 1), block=(SCALE_CODES, 1, 1), stream=stream
    )


def _lookup_palette(rows, load, bank, code):
    key = fx.Int32(code) & 255
    source = fx.slice(rows, (0, 0, None, bank, key, 0))
    entry = fx.make_rmem_tensor(PALETTE_WORDS, fx.Int32)
    fx.copy(load, source, entry)
    return entry.load().bitcast(fx.Uint32)


ROW_BASE = 2 * MAX_LOCAL_ROUTES
DOT_BASE = ROW_BASE * MAX_LOCAL_ROUTES
SCAN_THREADS = 256
SCAN_WAVES = SCAN_THREADS // WAVE


def _dot_rows(rows):
    return (rows <= DOT_LIMIT).select(rows, fx.Int32(0))


def _tail_rows(count, span):
    last = count % span
    return (last <= TAIL_ROWS).select(last, fx.Int32(0))


def _wave_sum(value, lane):
    for j in fx.range_constexpr(WAVE.bit_length() - 1):
        delta = 1 << j
        other = fx.shuffle_up(value, delta, WAVE)
        value = (lane >= delta).select(value + other, value)
    return value


@flyc.kernel
def _schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    MIXED: fx.Constexpr,
):
    # A workgroup-local histogram gives each route a unique row.
    tid = fx.thread_idx.x
    wave = tid // WAVE
    lane = tid % WAVE
    alloc = fx.SharedAllocator()
    WAVES = (E + WAVE - 1) // WAVE
    PADDED = WAVES * WAVE
    hist = (
        alloc.allocate(fx.Array[fx.Int32, PADDED, 16])
        .peek()
        .view(fx.make_layout(PADDED, 1))
    )
    ends = (
        alloc.allocate(fx.Array[fx.Int32, WAVES, 16])
        .peek()
        .view(fx.make_layout(WAVES, 1))
    )
    if tid < PADDED:
        hist[tid] = fx.Int32(0)
    fx.barrier()
    index = fx.Int32(-1)
    rank = fx.Int32(0)
    if tid < R:
        index = ids[tid]
        if (index >= 0) & (index < E):
            rank = fx.atomic_add(
                fx.get_iter(hist) + index, 1, syncscope=fx.rocdl.SyncScope.Workgroup
            )
    fx.barrier()

    # Pack rows, WMMA tiles and dot tiles into 11, 10 and 10 bits.
    # With fewer than 1024 experts, at least two of 1024 routes
    # must share a tile.
    size = fx.Int32(0)
    count = fx.Int32(0)
    inclusive = fx.Int32(0)
    if tid < PADDED:
        size = hist[tid]
        count = fx.ceildiv(size, BM)
        dots = fx.Int32(0)
        if fx.const_expr(GATE_ROWS > 0):
            small = _dot_rows(size) if MIXED else size
            if fx.const_expr(MIXED):
                count = fx.ceildiv(size - small, BM)
            dots = fx.ceildiv(small, GATE_ROWS)
        inclusive = _wave_sum(size + count * ROW_BASE + dots * DOT_BASE, lane)
        if lane == WAVE - 1:
            ends[wave] = inclusive
    fx.barrier()
    if tid < PADDED:
        end = inclusive
        for previous in range(wave):
            end = end + ends[previous]
        first_row = end % ROW_BASE - size
        first_tile = end // ROW_BASE % MAX_LOCAL_ROUTES - count
        if fx.const_expr(GATE_ROWS > 0):
            ng = fx.ceildiv(_dot_rows(size) if MIXED else size, GATE_ROWS)
            base = end // DOT_BASE - ng
            for j in range(ng):
                gate_tiles[base + j, 0] = tid
                gate_tiles[base + j, 1] = first_row + j * GATE_ROWS
                gate_tiles[base + j, 2] = fx.min(GATE_ROWS, size - j * GATE_ROWS)
        hist[tid] = first_row
        for batch in range(count):
            tiles[first_tile + batch, 0] = tid
            tiles[first_tile + batch, 1] = first_row + batch * BM
            tiles[first_tile + batch, 2] = fx.min(BM, size - batch * BM)
        if tid == PADDED - 1:
            total[0] = first_tile + count
            total[1] = end % ROW_BASE
            if fx.const_expr(GATE_ROWS > 0):
                total[2] = end // DOT_BASE
    fx.barrier()
    if (index >= 0) & (index < E):
        sorted_ids[hist[index] + rank] = tid


@flyc.jit
def _launch_schedule_impl(
    ids: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    total: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    MIXED: fx.Constexpr,
    THREAD_COUNT: fx.Constexpr,
    stream: fx.Stream,
):
    _schedule_impl(
        ids, sorted_ids, tiles, gate_tiles, total, R, E, BM, GATE_ROWS, MIXED
    ).launch(grid=(1, 1, 1), block=(THREAD_COUNT, 1, 1), stream=stream)


@flyc.kernel
def _clear_impl(counts: fx.Tensor, E: fx.Constexpr):
    expert = fx.block_idx.x * THREADS + fx.thread_idx.x
    if expert < E:
        counts[expert] = fx.Int32(0)


@flyc.kernel
def _count_impl(ids: fx.Tensor, counts: fx.Tensor, R: fx.Constexpr, E: fx.Constexpr):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    if route < R:
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            fx.atomic_add(
                fx.get_iter(counts) + expert, 1, syncscope=fx.rocdl.SyncScope.Agent
            )


@flyc.kernel
def _index_impl(
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    short_down: fx.Tensor,
    tile_count: fx.Tensor,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    MIXED: fx.Constexpr,
):
    # One block scans successive tiles of experts. All lanes participate,
    # including zero-count experts and padding in the last wave.
    tid = fx.thread_idx.x
    scratch = (
        fx.SharedAllocator()
        .allocate(fx.Array[fx.Int32, SCAN_WAVES, 16])
        .peek()
        .view(fx.make_layout(SCAN_WAVES, 1))
    )

    def _scan_tile(value, carry, scratch):
        """Exclusive prefix per expert and cumulative count through this tile."""
        lane = tid % WAVE
        wave = tid // WAVE
        inclusive = _wave_sum(value, lane)
        if lane == WAVE - 1:
            scratch[wave] = inclusive
        fx.barrier()
        if wave == 0:
            subtotal = fx.Int32(0)
            if lane < SCAN_WAVES:
                subtotal = scratch[lane]
            prefix = _wave_sum(subtotal, lane)
            if lane < SCAN_WAVES:
                scratch[lane] = prefix
        fx.barrier()
        offset = carry + inclusive - value
        if wave > 0:
            offset = offset + scratch[wave - 1]
        total = carry + scratch[SCAN_WAVES - 1]
        fx.barrier()
        return offset, total

    rows_total = fx.Int32(0)
    tiles_total = fx.Int32(0)
    gates_total = fx.Int32(0)
    tails_total = fx.Int32(0)
    for batch in range(fx.ceildiv(E, SCAN_THREADS)):
        expert = batch * SCAN_THREADS + tid
        size = fx.Int32(0)
        if expert < E:
            size = counts[expert]
        extra = fx.Int32(0)
        if fx.const_expr(BM == BLOCK):
            extra = _tail_rows(size, BM)
        elif fx.const_expr(MIXED):
            extra = _dot_rows(size)
        num_tiles = fx.ceildiv(size - extra, BM)
        start, rows_total = _scan_tile(size, rows_total, scratch)
        first_tile, tiles_total = _scan_tile(num_tiles, tiles_total, scratch)
        if fx.const_expr(BM == BLOCK):
            has_tail = (extra > 0).select(fx.Int32(1), fx.Int32(0))
            tail, tails_total = _scan_tile(has_tail, tails_total, scratch)
            if extra > 0:
                short_down[tail, 0] = expert
                short_down[tail, 1] = start + size - extra
                short_down[tail, 2] = extra
        if fx.const_expr(GATE_ROWS > 0):
            ng = fx.ceildiv(extra if MIXED else size, GATE_ROWS)
            gate_base, gates_total = _scan_tile(ng, gates_total, scratch)
            for j in range(ng):
                gate_tiles[gate_base + j, 0] = expert
                gate_tiles[gate_base + j, 1] = start + j * GATE_ROWS
                gate_tiles[gate_base + j, 2] = fx.min(size - j * GATE_ROWS, GATE_ROWS)
        if expert < E:
            offsets[expert] = start
            cursors[expert] = fx.Int32(0)
        for tile in range(num_tiles):
            local_start = tile * BM
            tiles[first_tile + tile, 0] = expert
            tiles[first_tile + tile, 1] = start + local_start
            tiles[first_tile + tile, 2] = fx.min(size - local_start, BM)
    if tid == 0:
        tile_count[0] = tiles_total
        tile_count[1] = rows_total
        if fx.const_expr(GATE_ROWS > 0):
            tile_count[2] = gates_total
        if fx.const_expr(BM == BLOCK):
            tile_count[3] = tails_total


@flyc.kernel
def _scatter_impl(
    ids: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    sorted_ids: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
):
    route = fx.block_idx.x * THREADS + fx.thread_idx.x
    if route < R:
        expert = ids[route]
        if (expert >= 0) & (expert < E):
            ordinal = fx.atomic_add(
                fx.get_iter(cursors) + expert, 1, syncscope=fx.rocdl.SyncScope.Agent
            )
            position = offsets[expert] + ordinal
            sorted_ids[position] = route


@flyc.jit
def _launch_worklist_impl(
    ids: fx.Tensor,
    counts: fx.Tensor,
    offsets: fx.Tensor,
    cursors: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    gate_tiles: fx.Tensor,
    short_down: fx.Tensor,
    tile_count: fx.Tensor,
    R: fx.Constexpr,
    E: fx.Constexpr,
    BM: fx.Constexpr,
    GATE_ROWS: fx.Constexpr,
    MIXED: fx.Constexpr,
    stream: fx.Stream,
):
    expert_grid = (fx.ceildiv(E, THREADS), 1, 1)
    route_grid = (fx.ceildiv(R, THREADS), 1, 1)
    block = (THREADS, 1, 1)
    _clear_impl(counts, E).launch(grid=expert_grid, block=block, stream=stream)
    _count_impl(ids, counts, R, E).launch(grid=route_grid, block=block, stream=stream)
    _index_impl(
        counts,
        offsets,
        cursors,
        tiles,
        gate_tiles,
        short_down,
        tile_count,
        E,
        BM,
        GATE_ROWS,
        MIXED,
    ).launch(grid=(1, 1, 1), block=(SCAN_THREADS, 1, 1), stream=stream)
    _scatter_impl(ids, offsets, cursors, sorted_ids, R, E).launch(
        grid=route_grid, block=block, stream=stream
    )


def _dot_bf16_pair(left, right, acc):
    pair_type = ir.VectorType.get([2], fx.BFloat16.ir_type)
    left = llvm.bitcast(pair_type, fx.Uint32(left).ir_value())
    right = llvm.bitcast(pair_type, fx.Uint32(right).ir_value())
    return fx.Float32(
        fx.rocdl.fdot2_f32_bf16_(fx.Float32.ir_type, left, right, acc.ir_value())
    )


def _dot_loads(a, STEPS, ALIGNED):
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    # A single lane per column can give the entire wave a common address.
    # Offset BF16 rows still need a 16-bit load at the exact byte address.
    source_a = a if ALIGNED else fx.rocdl.make_buffer_tensor(a, max_size=False)
    a_groups = fx.flat_divide(source_a, (1, GROUP_K))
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
        (fx.UniversalCopy16b() if STEPS == 2 else fx.UniversalCopy32b())
        if ALIGNED and STEPS > 1
        else fx.UniversalCopy8b(),
        fx.Uint8,
    )
    return a_groups, load_a, load_w, load_s


def _read_group(groups, scales_view, col, block, load_w, load_s, octets, codes):
    coord = (0, None, col, block)
    fx.copy(load_w, fx.slice(groups, coord), octets)
    fx.copy(load_s, fx.slice(scales_view, coord), codes)


def _gather_group(a_groups, row, stage, load_a, aligned):
    gathered = fx.make_rmem_tensor(GROUP_K, fx.BFloat16)
    src = fx.slice(a_groups, (0, None, row, stage))
    if aligned:
        fx.copy(load_a, src, gathered)
    else:
        for j in fx.range_constexpr(GROUP_K):
            fx.copy(
                load_a,
                fx.slice(fx.flat_divide(src, (1,)), (None, j)),
                fx.slice(fx.flat_divide(gathered, (1,)), (None, j)),
            )
    return gathered.load().bitcast(fx.Uint32)


def _combine(result, row, lanes):
    value = result[2 * row] + result[2 * row + 1]
    for i in fx.range_constexpr(lanes.bit_length() - 1):
        value = value + fx.Float32(fx.shuffle_xor(value, 1 << i, WAVE))
    return value


@flyc.kernel
def _dot_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    routing,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIPS: fx.Constexpr,
    GROUPED: fx.Constexpr,
    TILE_STRIDE: fx.Constexpr,
    R: fx.Constexpr,
    E: fx.Constexpr,
):
    # Direct waves receive (ids, weights), grouped waves (sorted_ids, tiles, total).
    BM = DOT_ROWS if GROUPED else 1
    PAIR = ACT != DOWN
    STEPS, SUB = LAYOUT
    a_groups, load_a, load_w, load_s = _dot_loads(a, STEPS, ALIGNED)
    lane = fx.thread_idx.x
    COLS = WAVE // SUB
    limb = lane % SUB
    if fx.const_expr(STRIPS):
        WIDTH = 64
        COLUMNS = (N + COLS - 1) // COLS
        SPAN = min(WIDTH, COLUMNS & -COLUMNS)
        band = fx.block_idx.x // SPAN
        tile = band % R
        panel = (band // R) * SPAN + fx.block_idx.x % SPAN
        requested = panel * COLS + lane // SUB
    else:
        tile = fx.block_idx.x // fx.ceildiv(N, COLS)
        requested = (fx.block_idx.x % fx.ceildiv(N, COLS)) * COLS + lane // SUB
    column = requested if N % COLS == 0 else fx.min(requested, N - 1)

    def project(expert, bank, first, rows, output):
        activation = fx.make_rmem_tensor(BM * 8, fx.Uint32)
        main_sum = fx.make_rmem_tensor(BM * 2, fx.Float32)
        up_sum = fx.make_rmem_tensor(BM * 2, fx.Float32)
        palette_rows = fx.flat_divide(palette, (1, 1, 4))
        load_palette = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        row_ids = fx.make_rmem_tensor(BM, fx.Int32)

        def project_group(octets, codes, step, expert, result):
            words = octets.load().bitcast(fx.Uint32)
            values = _lookup_palette(palette_rows, load_palette, expert, codes[step])
            for word in fx.range_constexpr(2):
                weight = _decode_word(words[step * 2 + word], values).bitcast(fx.Uint32)
                for row in fx.range_constexpr(BM):
                    base = row * 8 + word * 4
                    for pair in fx.range_constexpr(4):
                        idx = row * 2 + pair % 2
                        result[idx] = _dot_bf16_pair(
                            activation[base + pair], weight[pair], result[idx]
                        )

        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
        scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        if fx.const_expr(GROUPED):
            for row in fx.range_constexpr(BM):
                position = first + fx.min(fx.Int32(row), rows - 1)
                row_ids[row] = routing[0][position] // TOP_K
        else:
            row_ids[0] = first // TOP_K if PAIR else first
        main_sum.fill(0)
        up_sum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for chunk in range(K // (GROUP_K * STEPS * SUB)):
            block = chunk * SUB + limb
            _read_group(groups, scales_view, column, block, load_w, load_s, main, codes)
            if fx.const_expr(PAIR):
                _read_group(
                    groups,
                    scales_view,
                    column + N,
                    block,
                    load_w,
                    load_s,
                    up_data,
                    up_codes,
                )
            for step in fx.range_constexpr(STEPS):
                stage = block * STEPS + step
                for row in fx.range_constexpr(BM):
                    packed_a = _gather_group(
                        a_groups, row_ids[row], stage, load_a, ALIGNED
                    )
                    for j in fx.range_constexpr(8):
                        activation[row * 8 + j] = packed_a[j]
                project_group(main, codes, step, bank, main_sum)
                if fx.const_expr(PAIR):
                    project_group(up_data, up_codes, step, bank, up_sum)

        for row in fx.range_constexpr(BM):
            projected = _combine(main_sum, row, SUB)
            other = fx.Float32(0)
            if fx.const_expr(PAIR):
                other = _combine(up_sum, row, SUB)
            if (limb == 0) & (rows > row) & (requested < N):
                if fx.const_expr(PAIR):
                    output[first + row, column] = _activate_and_mul(
                        projected, other, ACT
                    )
                else:
                    output[first, column] = (projected * routing[1][first]).to(
                        fx.BFloat16
                    )

    if fx.const_expr(GROUPED):
        _, tiles, total = routing
        if fx.const_expr(TILE_STRIDE > 0):
            for work in range(tile, total[0], TILE_STRIDE):
                expert = tiles[work, 0]
                project(expert, expert, tiles[work, 1], tiles[work, 2], output)
        elif tile < total[0]:
            expert = tiles[tile, 0]
            project(expert, expert, tiles[tile, 1], tiles[tile, 2], output)
    else:
        ids, _ = routing
        expert = ids[tile]
        if (expert >= 0) & (expert < E):
            project(expert, tile if R < E else expert, tile, fx.Int32(1), output)


@flyc.jit
def _launch_direct_impl(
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
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    STRIPS: fx.Constexpr,
    stream: fx.Stream,
):
    _, SUB = LAYOUT
    _dot_impl(
        a,
        packed,
        scales,
        palette,
        (ids, weights),
        output,
        N,
        K,
        TOP_K,
        ACT,
        LAYOUT,
        ALIGNED,
        STRIPS,
        False,
        0,
        R,
        E,
    ).launch(
        grid=(R * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


@flyc.jit
def _launch_dot_gate_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    TILE_STRIDE: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    _, SUB = LAYOUT
    _dot_impl(
        a,
        packed,
        scales,
        palette,
        (sorted_ids, tiles, total),
        output,
        N,
        K,
        TOP_K,
        ACT,
        LAYOUT,
        ALIGNED,
        False,
        True,
        TILE_STRIDE,
        0,
        0,
    ).launch(
        grid=(CAPACITY * fx.ceildiv(N, WAVE // SUB), 1, 1),
        block=(WAVE, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _direct_reduce_impl(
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
def _launch_direct_reduce_impl(
    contributions: fx.Tensor,
    ids: fx.Tensor,
    out: fx.Tensor,
    T: fx.Constexpr,
    H: fx.Constexpr,
    E: fx.Constexpr,
    TOP_K: fx.Constexpr,
    stream: fx.Stream,
):
    _direct_reduce_impl(contributions, ids, out, T, H, E, TOP_K).launch(
        grid=(fx.ceildiv(H, THREADS), T, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


@flyc.kernel
def _wave_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
    REBASE: fx.Constexpr,
):
    PAIR = ACT != DOWN
    # K group j spans 16 activations, eight checkpoint bytes and one scale.
    source_a = fx.rocdl.make_buffer_tensor(a, max_size=False) if ALIGNED else a
    a_groups = fx.flat_divide(source_a, (1, MMA))
    # The 768-wide down projection spilled registers with eight K16
    # groups per lane and three live row bands. Keep the half-wave exchange.
    if fx.const_expr(ROWS == BLOCK_M and not PAIR and K == 768):
        STEPS, HALVES = 4, 2
    else:
        STEPS, HALVES = wave_layout(K)
    SHARED = HALVES == 2
    WIDE = STEPS > 1 and ALIGNED
    # Keep one buffer descriptor for the whole projection when it fits.
    if fx.const_expr(not REBASE):
        source_w = (
            fx.rocdl.make_buffer_tensor(packed, max_size=False) if WIDE else packed
        )
        source_s = (
            fx.rocdl.make_buffer_tensor(scales, max_size=False) if WIDE else scales
        )
        all_groups = fx.flat_divide(source_w, (1, 1, 8 * STEPS))
        all_scales = fx.flat_divide(source_s, (1, 1, STEPS))
    load_a = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if ALIGNED else fx.UniversalCopy16b(), fx.BFloat16
    )
    load_w = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if WIDE else fx.UniversalCopy8b(), fx.Uint8
    )
    scale_copy = fx.rocdl.BufferCopy64b if STEPS == 8 else fx.rocdl.BufferCopy32b
    load_s = fx.make_copy_atom(
        scale_copy(0) if WIDE else fx.UniversalCopy8b(), fx.Uint8
    )
    lane = fx.thread_idx.x
    tile = fx.block_idx.x // (N // MMA)
    n_base = (fx.block_idx.x % (N // MMA)) * MMA

    def project(height, expert, first, rows, output):
        # The shape model determines fragment ownership. Its storage is never read.
        FOLD = height // MMA
        BM = MMA * FOLD
        model = fx.make_view(fx.get_iter(a), fx.make_layout((BM, MMA), (MMA, 1)))
        right = fx.make_view(fx.get_iter(a), fx.make_layout((MMA, MMA), (MMA, 1)))
        atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32))
        mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
        thread_mma = mma.thr_slice(lane)
        a_reg = thread_mma.make_fragment_A(model)
        b_reg = thread_mma.make_fragment_B(right)
        accum = thread_mma.make_fragment_C(model)
        up_accum = fx.make_fragment_like(accum)
        fp32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        c_copy = fx.make_tiled_copy_C(fp32, mma).get_slice(lane)
        coordinates = fx.make_view(
            fx.make_int_tuple((0, 0)), fx.make_identity_layout((BM, MMA))
        )
        owned = c_copy.partition_D(coordinates)
        values = c_copy.retile(accum)
        up_values = c_copy.retile(up_accum)
        ELEMENTS = fx.size(owned.layout).to_py_value()

        def duplicate(local, remote, output, half, length):
            u32 = local.load().bitcast(fx.Uint32)
            temp = fx.make_rmem_tensor(length, fx.Uint32)
            for i in fx.range_constexpr(length):
                if fx.const_expr(half == 0):
                    remote[i] = fx.shuffle_xor(u32[i], MMA, WAVE)
                temp[i] = (lane // MMA == half).select(u32[i], remote[i])
            output.store(temp.load().bitcast(fx.Uint8))

        def read_group(groups, scales_view, expert, column, block, octets, codes):
            coord = (
                (0, None, column, block)
                if REBASE
                else (0, 0, None, expert, column, block)
            )
            source = fx.slice(groups, coord)
            if fx.const_expr(WIDE):
                pieces = fx.flat_divide(source, (16,))
                destinations = fx.flat_divide(octets, (16,))
                for part in fx.range_constexpr(STEPS // 2):
                    fx.copy(
                        load_w,
                        fx.slice(pieces, (None, part)),
                        fx.slice(destinations, (None, part)),
                    )
            else:
                fx.copy(load_w, source, octets)
            src = fx.slice(scales_view, coord)
            fx.copy(load_s, src, codes)

        palette_rows = fx.flat_divide(
            fx.rocdl.make_buffer_tensor(palette, max_size=False), (1, 1, 4)
        )
        load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)

        def project_group(octets, codes, step, expert, result):
            words = octets.load().bitcast(fx.Uint32)
            values = _lookup_palette(palette_rows, load_palette, expert, codes[step])
            for word in fx.range_constexpr(2):
                decoded = _decode_word(words[step * 2 + word], values)
                for offset in fx.range_constexpr(8):
                    b_reg[8 * word + offset] = decoded[offset]
            fx.gemm(atom, result, a_reg, b_reg, result)

        if fx.const_expr(REBASE):
            weight_rows, scale_rows = _expert_rows(packed, scales, expert)
            if fx.const_expr(WIDE):
                weight_rows = fx.rocdl.make_buffer_tensor(weight_rows, max_size=False)
                scale_rows = fx.rocdl.make_buffer_tensor(scale_rows, max_size=False)
            groups = fx.flat_divide(weight_rows, (1, 8 * STEPS))
            scales_view = fx.flat_divide(scale_rows, (1, STEPS))
        else:
            groups = all_groups
            scales_view = all_scales
        column = n_base + lane % MMA
        # Repeat the final valid row in any padding lanes. Mask their stores.
        input_rows = fx.make_rmem_tensor(FOLD, fx.Int32)
        for band in fx.range_constexpr(FOLD):
            position = first + fx.min(band * MMA + lane % MMA, rows - 1)
            if fx.const_expr(PAIR):
                input_rows[band] = sorted_ids[position] // TOP_K
            else:
                input_rows[band] = position
        accum.fill(0)
        up_accum.fill(0)
        main = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        up_data = fx.make_rmem_tensor(8 * STEPS, fx.Uint8)
        up_codes = fx.make_rmem_tensor(STEPS, fx.Uint8)
        for block in range(K // (MMA * STEPS * HALVES)):
            source_block = block * 2 + lane // MMA if SHARED else block
            read_group(groups, scales_view, expert, column, source_block, main, codes)
            if fx.const_expr(PAIR):
                read_group(
                    groups,
                    scales_view,
                    expert,
                    column + N,
                    source_block,
                    up_data,
                    up_codes,
                )
            other_m = fx.make_rmem_tensor(STEPS * 2, fx.Uint32)
            other_u = fx.make_rmem_tensor(STEPS * 2, fx.Uint32)
            other_s = fx.make_rmem_tensor(STEPS // 4 if SHARED else 1, fx.Uint32)
            other_t = fx.make_rmem_tensor(STEPS // 4 if SHARED else 1, fx.Uint32)
            group_m = fx.make_rmem_tensor(STEPS * 8, fx.Uint8)
            group_u = fx.make_rmem_tensor(STEPS * 8, fx.Uint8)
            group_s = fx.make_rmem_tensor(STEPS, fx.Uint8)
            group_t = fx.make_rmem_tensor(STEPS, fx.Uint8)
            for half in fx.range_constexpr(HALVES):
                if fx.const_expr(SHARED):
                    duplicate(main, other_m, group_m, half, STEPS * 2)
                    duplicate(codes, other_s, group_s, half, STEPS // 4)
                    if fx.const_expr(PAIR):
                        duplicate(up_data, other_u, group_u, half, STEPS * 2)
                        duplicate(up_codes, other_t, group_t, half, STEPS // 4)
                else:
                    group_m.store(main.load())
                    group_s.store(codes.load())
                    if fx.const_expr(PAIR):
                        group_u.store(up_data.load())
                        group_t.store(up_codes.load())
                for step in fx.range_constexpr(STEPS):
                    stage = (block * HALVES + half) * STEPS + step
                    for band in fx.range_constexpr(FOLD):
                        gathered = fx.make_rmem_tensor(MMA, fx.BFloat16)
                        src = fx.slice(a_groups, (0, None, input_rows[band], stage))
                        if fx.const_expr(ALIGNED):
                            for part in fx.range_constexpr(MMA // 8):
                                src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
                                dst8 = fx.slice(
                                    fx.flat_divide(gathered, (8,)), (None, part)
                                )
                                fx.copy(load_a, src8, dst8)
                        else:
                            fx.copy(load_a, src, gathered)
                        for j in fx.range_constexpr(MMA):
                            a_reg[MMA * band + j] = gathered[j]
                    project_group(group_m, group_s, step, expert, accum)
                    if fx.const_expr(PAIR):
                        project_group(group_u, group_t, step, expert, up_accum)

        for element in fx.range_constexpr(ELEMENTS):
            row = fx.get_scalar(owned[element][0])
            channel = n_base + fx.get_scalar(owned[element][1])
            if row < rows:
                if fx.const_expr(PAIR):
                    output[first + row, channel] = _activate_and_mul(
                        values[element], up_values[element], ACT
                    )
                else:
                    route = sorted_ids[first + row]
                    output[route, channel] = (values[element] * weights[route]).to(
                        fx.BFloat16
                    )

    # JOIN is true only on MIXED down. Both gates wrote one contiguous
    # activation table, so this grid can consume both descriptor lists.
    tasks = total[0]
    if fx.const_expr(JOIN):
        tasks = tasks + total[2]
    if tile < tasks:
        if fx.const_expr(JOIN):
            expert = fx.Int32(0)
            first = fx.Int32(0)
            rows = fx.Int32(0)
            if tile < total[0]:
                expert = tiles[tile, 0]
                first = tiles[tile, 1]
                rows = tiles[tile, 2]
            else:
                index = tile - total[0]
                expert = light[index, 0]
                first = light[index, 1]
                rows = light[index, 2]
        else:
            expert = tiles[tile, 0]
            first = tiles[tile, 1]
            rows = tiles[tile, 2]
        # The row count is uniform within a wave and can change on replay.
        # Each live band of 16 rows consumes the same decoded B fragment.
        if fx.const_expr(ROWS == BLOCK_M):
            if rows <= MMA:
                project(MMA, expert, first, rows, output)
            elif rows <= 2 * MMA:
                project(2 * MMA, expert, first, rows, output)
            else:
                project(ROWS, expert, first, rows, output)
        else:
            project(ROWS, expert, first, rows, output)


@flyc.jit
def _launch_wave_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    light: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    ROWS: fx.Constexpr,
    JOIN: fx.Constexpr,
    REBASE: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    _wave_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        sorted_ids,
        tiles,
        light,
        total,
        output,
        N,
        K,
        TOP_K,
        ACT,
        ALIGNED,
        ROWS,
        JOIN,
        REBASE,
    ).launch(grid=(CAPACITY * (N // MMA), 1, 1), block=(WAVE, 1, 1), stream=stream)


def _row_in_stage(thread, iteration, threads, steps):
    stage_row = thread // steps + iteration * (threads // steps)
    return stage_row


@flyc.kernel
def _cooperative_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    BM: fx.Constexpr,
    ALIGNED: fx.Constexpr,
):
    PAIR = ACT != DOWN
    spaces = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])

    def sync():
        fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)

    # Stage one block of the packed checkpoint at a time.
    BN = BLOCK
    BK = BLOCK
    # Keep 32 rows per wave group on both 64- and 128-row tiles.
    RW = _row_waves(BM)
    GN = 32
    CW = BN // GN
    NT = WAVE * RW * CW
    GM = BM // RW
    STEPS = BK // MMA
    PITCH = BK + 8
    A_LOADS = BM * STEPS // NT
    B_LOADS = BN * STEPS // NT
    REPS = 2 if PAIR else 1
    tid = fx.thread_idx.x
    lane = tid % WAVE
    wave = tid // WAVE
    tile = fx.block_idx.x // fx.ceildiv(N, BN)
    n_base = (fx.block_idx.x % fx.ceildiv(N, BN)) * BN
    m_offset = wave // CW * GM
    n_offset = wave % CW * GN
    source_a = fx.rocdl.make_buffer_tensor(a, max_size=False) if ALIGNED else a
    a_groups = fx.flat_divide(source_a, (1, MMA))
    palette_rows = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(palette, max_size=False), (1, 1, 4)
    )
    load_w = fx.make_copy_atom(
        fx.UniversalCopy64b() if ALIGNED else fx.UniversalCopy8b(), fx.Uint8
    )
    load_palette = fx.make_copy_atom(fx.rocdl.BufferCopy128b(0), fx.Int32)
    load_a = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(0) if ALIGNED else fx.UniversalCopy16b(), fx.BFloat16
    )
    vector = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)

    alloc = fx.SharedAllocator()
    sa = (
        alloc.allocate(fx.Array[fx.BFloat16, BM * PITCH, 16])
        .peek()
        .view(fx.make_layout((BM, BK), (PITCH, 1)))
    )
    sb = (
        alloc.allocate(fx.Array[fx.BFloat16, REPS * BN * PITCH, 16])
        .peek()
        .view(fx.make_layout((REPS * BN, BK), (PITCH, 1)))
    )
    sa_tiles = fx.flat_divide(sa, (1, MMA))
    sb_tiles = fx.flat_divide(sb, (1, MMA))
    sb_words = fx.flat_divide(sb, (1, MMA // 2))
    atom = fx.make_mma_atom(fx.rocdl.WMMA(MMA, MMA, MMA, fx.BFloat16, fx.Float32))
    mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (1, 1, 0)))
    thread_mma = mma.thr_slice(lane)
    model = fx.slice(fx.flat_divide(sa, (GM, MMA)), (None, None, 0, 0))
    c_model = fx.make_view(fx.get_iter(sa), fx.make_layout((GM, GN), (GN, 1)))
    right = fx.slice(fx.flat_divide(sb, (GN, MMA)), (None, None, 0, 0))
    a_reg = thread_mma.make_fragment_A(model)
    b_reg = thread_mma.make_fragment_B(right)
    accum = thread_mma.make_fragment_C(c_model)
    up_accum = fx.make_fragment_like(accum)
    fp32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    c_copy = fx.make_tiled_copy_C(fp32, mma).get_slice(lane)
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((GM, GN))
    )
    owned = c_copy.partition_D(coordinates)
    values = c_copy.retile(accum)
    up_values = c_copy.retile(up_accum)
    ELEMENTS = fx.size(owned.layout).to_py_value()

    a_rows = fx.make_rmem_tensor(A_LOADS, fx.Int32)
    a_buffer = fx.make_rmem_tensor(A_LOADS * MMA, fx.BFloat16)
    b_buffer = fx.make_rmem_tensor(B_LOADS * REPS * 8, fx.Uint8)
    keys = fx.make_rmem_tensor(B_LOADS * REPS, fx.Uint8)
    lookups = fx.make_rmem_tensor(B_LOADS * REPS * 4, fx.Int32)
    a_dst = fx.flat_divide(a_buffer, (MMA,))
    b_dst = fx.flat_divide(b_buffer, (8,))
    t_dst = fx.flat_divide(lookups, (4,))
    chunk = tid % STEPS
    row0 = tid // STEPS

    def load_chunk(groups, scale_rows, stage):
        for plane in fx.range_constexpr(REPS):
            for j in fx.range_constexpr(B_LOADS):
                offset = n_base + _row_in_stage(tid, j, NT, STEPS)
                if fx.const_expr(N % BN != 0):
                    offset = fx.min(offset, N - 1)
                col = plane * N + offset
                idx = plane * B_LOADS + j
                source = fx.slice(groups, (0, None, col, stage))
                fx.copy(load_w, source, fx.slice(b_dst, (None, idx)))
                keys[idx] = scale_rows[col, stage]
        for j in fx.range_constexpr(A_LOADS):
            src = fx.slice(a_groups, (0, None, a_rows[j], stage))
            gathered = fx.slice(a_dst, (None, j))
            if fx.const_expr(ALIGNED):
                for part in fx.range_constexpr(MMA // 8):
                    src8 = fx.slice(fx.flat_divide(src, (8,)), (None, part))
                    dst8 = fx.slice(fx.flat_divide(gathered, (8,)), (None, part))
                    fx.copy(load_a, src8, dst8)
            else:
                fx.copy(load_a, src, gathered)

    def fetch(groups, scale_rows, block):
        stage = block * STEPS + chunk
        if fx.const_expr(K % BK == 0):
            load_chunk(groups, scale_rows, stage)
        else:
            # A partial K stage still has to reach both workgroup barriers.
            a_buffer.fill(0)
            b_buffer.fill(0)
            keys.fill(0)
            if stage < K // MMA:
                load_chunk(groups, scale_rows, stage)

    def lookup(expert):
        for item in fx.range_constexpr(B_LOADS * REPS):
            key = fx.Int32(keys[item]) & 255
            source = fx.slice(palette_rows, (0, 0, None, expert, key, 0))
            fx.copy(load_palette, source, fx.slice(t_dst, (None, item)))

    def stage_values():
        for j in fx.range_constexpr(A_LOADS):
            row = _row_in_stage(tid, j, NT, STEPS)
            dest = fx.slice(sa_tiles, (0, None, row, chunk))
            fx.copy(vector, fx.slice(a_dst, (None, j)), dest)
        words = b_buffer.load().bitcast(fx.Uint32)
        for item in fx.range_constexpr(B_LOADS * REPS):
            cached = fx.make_rmem_tensor(4, fx.Int32)
            for q in fx.range_constexpr(4):
                cached[q] = lookups[item * 4 + q]
            entry = cached.load().bitcast(fx.Uint32)
            for word in fx.range_constexpr(2):
                vals = _decode_word(words[item * 2 + word], entry)
                tmp = fx.make_rmem_tensor(8, fx.BFloat16)
                tmp.store(vals)
                dest = fx.slice(
                    sb_words, (0, None, row0 + item * (NT // STEPS), 2 * chunk + word)
                )
                fx.copy(vector, tmp, dest)

    def project_group(step, plane, result):
        for band in fx.range_constexpr(GN // MMA):
            col = n_offset + lane % MMA + plane * BN + band * MMA
            reg = fx.make_rmem_tensor(MMA, fx.BFloat16)
            fx.copy(vector, fx.slice(sb_tiles, (0, None, col, step)), reg)
            for j in fx.range_constexpr(MMA):
                b_reg[band * MMA + j] = reg[j]
        fx.gemm(atom, result, a_reg, b_reg, result)

    def compute():
        for step in fx.range_constexpr(STEPS):
            for band in fx.range_constexpr(GM // MMA):
                row = m_offset + lane % MMA + band * MMA
                reg = fx.make_rmem_tensor(MMA, fx.BFloat16)
                fx.copy(vector, fx.slice(sa_tiles, (0, None, row, step)), reg)
                for j in fx.range_constexpr(MMA):
                    a_reg[band * MMA + j] = reg[j]
            project_group(step, 0, accum)
            if fx.const_expr(PAIR):
                project_group(step, 1, up_accum)

    if tile < total[0]:
        expert = tiles[tile, 0]
        first = tiles[tile, 1]
        rows = tiles[tile, 2]
        for j in fx.range_constexpr(A_LOADS):
            row = _row_in_stage(tid, j, NT, STEPS)
            position = first + fx.min(row, rows - 1)
            if fx.const_expr(PAIR):
                a_rows[j] = sorted_ids[position] // TOP_K
            else:
                a_rows[j] = position
        accum.fill(0)
        up_accum.fill(0)
        weight_rows, scale_rows = _expert_rows(packed, scales, expert)
        groups = fx.flat_divide(weight_rows, (1, 8))
        fetch(groups, scale_rows, 0)
        lookup(expert)
        # The next fetch uses private registers. Neither barrier has to
        # wait for unrelated global traffic to retire.
        for block in range(fx.ceildiv(K, BK) - 1):
            sync()
            stage_values()
            sync()
            fetch(groups, scale_rows, block + 1)
            # A wave-row can skip private WMMA operations. It still helps
            # the other waves fill LDS and must reach both barriers.
            if fx.const_expr(PAIR):
                if m_offset < rows:
                    compute()
            else:
                compute()
            lookup(expert)
        # Drain the last stage without requesting a nonexistent successor.
        sync()
        stage_values()
        sync()
        if fx.const_expr(PAIR):
            if m_offset < rows:
                compute()
        else:
            compute()

        if fx.const_expr(not PAIR and N % BN == 0):
            # C owns the same rows in both 16-column panels. Read each
            # route and coefficient once, before the masked stores.
            PANELS = GN // MMA
            PER_PANEL = ELEMENTS // PANELS
            routes = fx.make_rmem_tensor(PER_PANEL, fx.Int32)
            coefficients = fx.make_rmem_tensor(PER_PANEL, fx.Float32)
            for i in fx.range_constexpr(PER_PANEL):
                row = m_offset + fx.get_scalar(owned[i][0])
                # A padded row may read the last valid route, never the next one.
                route = sorted_ids[first + fx.min(rows - 1, row)]
                routes[i] = route
                coefficients[i] = weights[route]
            for i in fx.range_constexpr(PER_PANEL):
                row = m_offset + fx.get_scalar(owned[i][0])
                if row < rows:
                    route = routes[i]
                    coefficient = coefficients[i]
                    for panel in fx.range_constexpr(PANELS):
                        element = i + panel * PER_PANEL
                        channel = n_base + n_offset + fx.get_scalar(owned[element][1])
                        output[route, channel] = (values[element] * coefficient).to(
                            fx.BFloat16
                        )
        else:
            for element in fx.range_constexpr(ELEMENTS):
                row = m_offset + fx.get_scalar(owned[element][0])
                channel = n_base + n_offset + fx.get_scalar(owned[element][1])
                if (row < rows) & (channel < N):
                    if fx.const_expr(PAIR):
                        output[first + row, channel] = _activate_and_mul(
                            values[element], up_values[element], ACT
                        )
                    else:
                        route = sorted_ids[first + row]
                        output[route, channel] = (values[element] * weights[route]).to(
                            fx.BFloat16
                        )


@flyc.jit
def _launch_cooperative_impl(
    a: fx.Tensor,
    packed: fx.Tensor,
    scales: fx.Tensor,
    palette: fx.Tensor,
    weights: fx.Tensor,
    sorted_ids: fx.Tensor,
    tiles: fx.Tensor,
    total: fx.Tensor,
    output: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP_K: fx.Constexpr,
    ACT: fx.Constexpr,
    BM: fx.Constexpr,
    ALIGNED: fx.Constexpr,
    CAPACITY: fx.Constexpr,
    stream: fx.Stream,
):
    BN = BLOCK
    WORKERS = WAVE * _row_waves(BM) * (BN // 32)
    _cooperative_impl(
        a,
        packed,
        scales,
        palette,
        weights,
        sorted_ids,
        tiles,
        total,
        output,
        N,
        K,
        TOP_K,
        ACT,
        BM,
        ALIGNED,
    ).launch(
        grid=(CAPACITY * fx.ceildiv(N, BN), 1, 1), block=(WORKERS, 1, 1), stream=stream
    )


def _prefill_example():
    """Move one slot from expert 2 to expert 1 on the same captured graph."""
    x, *bank, weights, ids = trace_inputs()
    shape = (130, 256, 3, 256, 2)
    trace = (x.repeat(65, 1), *bank, weights.repeat(65, 1), ids.repeat(65, 1))
    original = reference(*trace).cuda()
    data = tuple(t.cuda() for t in trace)
    trace[-1][0, 0] = 1
    changed = reference(*trace).cuda()
    out = torch.empty_like(data[0])

    for config in (Schedule.MIXED, Schedule.LONG):
        work = {
            key: torch.empty(size, dtype=dtype, device="cuda")
            for key, size, dtype in _workspace_spec(shape, config)
        }
        data[-1][0, 0] = 2
        moe_nvfp4(*data, config=config, workspace=work, out=out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            moe_nvfp4(*data, config=config, workspace=work, out=out)
        for expert, expected in ((2, original), (1, changed), (2, original)):
            data[-1][0, 0] = expert
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            moved = int(expert == 1)
            if config is Schedule.MIXED:
                assert work["total"].tolist() == [19 - moved, 260, 0]
                assert work["tiles"][18 - moved].tolist() == [
                    2,
                    259 - 15 * moved,
                    1 + 15 * moved,
                ]
            else:
                assert work["total"].tolist() == [4, 260, 4, 3 - moved]
                assert work["gate_tiles"][3].tolist() == [2, 195 + moved, 65 - moved]
    return original[0, 5].item(), changed[0, 5].item()


def solve():
    assert _gate_rows(384, 3) == 128
    assert _gate_rows(385, 3) == 96
    assert [_row_waves(m) for m in (32, 64, 96, 128)] == [2, 2, 2, 4]
    gfx1151 = torch.cuda.get_device_properties().gcnArchName.startswith("gfx1151")
    tuned = select_config()
    assert tuned.direct_order(3) and not tuned.direct_order(4)
    default_edges = (12, 128, 639 if gfx1151 else 1536)
    for edge, left, right in zip(default_edges, Schedule, list(Schedule)[1:]):
        assert select_schedule(edge, 2048, 256, 512, 8) is left
        assert select_schedule(edge + 1, 2048, 256, 512, 8) is right

    assert wave_layout(2304) == (8, 2)
    assert wave_layout(1152) == (4, 2)
    assert wave_layout(704) == (4, 1)
    assert wave_layout(80) == (1, 1)
    if gfx1151:
        for edge, left, right in zip((8, 20, 448), Schedule, list(Schedule)[1:]):
            assert select_schedule(edge, 2304, 128, 1152, 8) is left
            assert select_schedule(edge + 1, 2304, 128, 1152, 8) is right

    # Pin each graph on the same trace. Only the shape selects a default.
    cpu = trace_inputs()
    expected = reference(*cpu)
    inputs = tuple(t.cuda() for t in cpu)
    out = torch.empty_like(inputs[0])
    shape = (2, 256, 3, 256, 2)
    workspace = {
        key: torch.empty(size, dtype=dtype, device="cuda")
        for key, size, dtype in _workspace_spec(shape, Schedule.LONG)
    }
    for config in (None, *Schedule):
        out.fill_(float("nan"))
        scratch_space = workspace if config is Schedule.LONG else None
        actual = moe_nvfp4(*inputs, out=out, workspace=scratch_space, config=config)
        assert actual is out
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert out[0, 5].item() == -1.453125

    # Mask a slot and poison its stale contribution. LONG always counts
    # valid routes on the device, even on this deliberately tiny example.
    inputs[-1][0, 0] = -1
    workspace["parts"].fill_(float("nan"))
    masked = moe_nvfp4(*inputs, workspace=workspace, config=Schedule.LONG)
    torch.testing.assert_close(masked, reference(*inputs), rtol=0, atol=0)
    assert workspace["total"][1].item() == 3
    assert masked[0, 5].item() == 0.73046875
    # Grouped gate/up and down use different four-group layouts here.
    for shape, activation in [
        ((129, 384, 9, 192, 3), ("situ", 4.0, 25.0)),
        ((513, 192, 9, 384, 3), "gelu_tanh"),
    ]:
        args = make_inputs(*shape)
        result = moe_nvfp4(*args, activation=activation)
        target = reference(*args, activation=activation)
        torch.testing.assert_close(
            result.float(), target.float(), rtol=0.018, atol=0.008
        )
    # With 19 light experts, three of the 16 gate groups take a second tile.
    args = make_inputs(130, 128, 20, 64, 1)
    args[-1].zero_()
    args[-1][:19, 0] = torch.arange(1, 20, device="cuda")
    torch.testing.assert_close(
        moe_nvfp4(*args).float(), reference(*args).float(), rtol=0.018, atol=0.008
    )
    before, after = _prefill_example()
    torch.cuda.synchronize()
    assert (before, after) == (-1.453125, 2.921875)
    return f"expert 2 tiles 5 -> 4, out[0, 5] = {before} -> {after}"


if __name__ == "__main__":
    try:
        print("Exercise passed:", solve())
    except NotImplementedError as exc:
        raise SystemExit(f"Practice not finished: {exc}") from None
