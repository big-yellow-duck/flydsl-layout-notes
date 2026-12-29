"""Exact BF16 dispatch for independently measured gfx1201 projections."""

import csv
import json
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import torch
from variants import FAMILIES, ProjectionConfig, launch


@lru_cache(maxsize=1)
def _table():
    root = Path(__file__).parent
    presets = {"vllm": None}
    for name, values in json.loads((root / "presets.json").read_text()).items():
        family = values.pop("kernel")
        presets[name] = FAMILIES[family](**values)
    table = {}
    with (root / "routes.csv").open() as source:
        for row in csv.DictReader(source):
            key = tuple(int(row[axis]) for axis in ("m", "n", "k"))
            if key in table:
                raise ValueError(f"Duplicate measurement {key}")
            table[key] = (presets[row["default"]], presets[row["repeat"]])
    return MappingProxyType(table)


def select_config(
    m: int, n: int, k: int, *, reuse_weights: bool = False
) -> ProjectionConfig | None:
    """Select a measured tile or None for vLLM. Reuse means the same weight is hot."""
    pair = _table().get((m, n, k))
    if pair is None:
        return None
    return pair[1] if reuse_weights else pair[0]


def linear(x, weight, fallback, bias=None, *, reuse_weights: bool = False):
    """Apply an exact-match projection, falling back to the original linear method.

    Keep reuse_weights off for ordinary serving across different layers. Turn
    it on when the same unmodified matrix is repeatedly read back-to-back.
    """
    if (
        bias is None
        and x.ndim == weight.ndim == 2
        and x.size(1) == weight.size(1)
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device == weight.device
        and x.is_cuda
        and torch.version.hip
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.stride(0) == weight.stride(0) == x.size(1)
        and not x.is_neg()
        and not weight.is_neg()
        and not (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
        and not torch.is_autocast_enabled("cuda")
        and x.data_ptr() % 16 == weight.data_ptr() % 16 == 0
        and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
        == "gfx1201"
    ):
        config = select_config(
            len(x), len(weight), x.size(1), reuse_weights=reuse_weights
        )
        if config is not None:
            return launch(x, weight, config)
    return fallback(x, weight, bias)
