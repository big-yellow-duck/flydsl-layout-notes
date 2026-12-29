"""Prepare reusable FP8 magnitude and FP32 coefficient tables for gfx1201."""

from functools import cache
from typing import NamedTuple

import torch

# The first pair of modes uses the same allocation. The kernel chooses which
# residual to consume. Keep the late multiplication for the strict comparison.
MODES = ("inline", "split", "folded", "scale", "expert", "shared")
LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class Palette(NamedTuple):
    kind: str
    entries: torch.Tensor


@cache
def _constants(device):
    keys = torch.arange(256, dtype=torch.uint8, device=device)
    return keys.view(torch.float8_e4m3fn).float(), torch.tensor(
        LEVELS, device=device, dtype=torch.float32
    )


def _pack(scales, factors):
    effective = factors * scales
    # Center the FP8 exponent range near typical checkpoint factors. The
    # chosen power of two must map all eight magnitudes to exact FP8 values.
    exponent = (effective.abs().view(torch.int32) >> 23) + 8
    power = (exponent.clamp(127 - 6, 127 + 6) << 23).view(torch.float32)
    _, levels = _constants(effective.device)
    values = (power[..., None] * levels).to(torch.float8_e4m3fn)
    words = values.view(torch.int32)
    return torch.cat(
        (
            words,
            (scales / power).view(torch.int32)[..., None],
            (effective / power).view(torch.int32)[..., None],
        ),
        dim=-1,
    )


def _shape(kind, experts):
    if kind == "gate":
        return (experts, 256), torch.float32
    if kind == "scale":
        return (2 * experts, 256), torch.float32
    if kind == "shared":
        return (1, 256, 4), torch.int32
    if kind == "expert":
        return (2 * experts, 1, 4), torch.int32
    if kind in ("split", "folded"):
        return (2 * experts, 256, 4), torch.int32
    raise ValueError(f"Unknown palette {kind!r}")


@torch.no_grad()
def prepare_palette(g1, g2, kind="split"):
    """Prepare once per frozen layer. The output always owns its storage.

    Gate/up precedes down. For split and folded, words 0–1 hold the eight
    exact E4M3FN magnitudes. Words 2–3 are alternative FP32 residuals.
    Reload changed factors into the captured buffer with entries.copy_.
    """
    if g1.ndim != 1 or g1.shape != g2.shape or g1.numel() == 0:
        raise ValueError("Expected one multiplier per expert for both projections")
    if g1.dtype != torch.float32 or g2.dtype != torch.float32 or g1.device != g2.device:
        raise TypeError("Both multipliers must be FP32 on the same device")
    if kind not in MODES[1:]:
        raise ValueError("Use prepare_gate_palette for a gate-only table")
    shape, dtype = _shape(kind, len(g1))
    keys, _ = _constants(g1.device)
    if kind == "shared":
        # FP8 weights use a separate expert epilogue. A single table is
        # sufficient if the power is chosen from the block scale alone.
        table = _pack(keys[None, :], 1.0)
    else:
        factors = torch.cat((g1, g2))[:, None]
        if kind == "scale":
            table = factors * keys
        elif kind == "expert":
            # One lookup per expert, outside the K loop. Convert block scales
            # using the native E4M3FN instruction inside the loop.
            table = _pack(torch.ones_like(factors), factors)
        else:
            table = _pack(keys[None, :], factors)
    assert table.shape == shape and table.dtype == dtype and table.is_contiguous()
    return Palette(kind, table)


@torch.no_grad()
def prepare_gate_palette(g1, *, out=None):
    """Cache the gate/up FP32 coefficients, one multiply per expert and key.

    Pass the same Palette as out after updating the checkpoint in place.
    Graph capture binds the table address, so keep the allocation alive.
    """
    if g1.ndim != 1 or not g1.numel() or g1.dtype != torch.float32:
        raise ValueError("Expected a nonempty vector of FP32 gate/up factors")
    if out is not None:
        if out.kind != "gate":
            raise ValueError("Expected a gate-only palette")
        validate(out, g1.device, len(g1))
        if out.entries.untyped_storage().data_ptr() == g1.untyped_storage().data_ptr():
            raise ValueError("The table must have separate storage from the factors")
    keys, _ = _constants(g1.device)
    values = torch.mul(g1[:, None], keys, out=None if out is None else out.entries)
    return Palette("gate", values)


def validate(palette, device, experts):
    shape, dtype = _shape(palette.kind, experts)
    entries = palette.entries
    if entries.dtype != dtype or entries.shape != shape:
        raise ValueError(f"Expected {dtype} palette with shape {shape}")
    if (
        entries.device != device
        or not entries.is_contiguous()
        or entries.data_ptr() % 16
    ):
        raise ValueError(
            "Expected a contiguous 16-byte aligned palette on the same device"
        )
