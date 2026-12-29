"""Exact BF16 dispatch for measured gfx1201 projection shapes."""

import csv
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import torch
from kernel import Config, matmul_bf16


@lru_cache(maxsize=1)
def _table():
    table = {}
    pool = {}
    with Path(__file__).with_name("winners.csv").open() as source:
        for row in csv.DictReader(source):
            key = tuple(int(row.pop(axis)) for axis in ("m", "n", "k"))
            if key in table:
                raise ValueError(f"Duplicate measurement {key}")
            config = Config(**{name: int(value) for name, value in row.items()})
            table[key] = pool.setdefault(config, config)
    return MappingProxyType(table)


def select_config(m: int, n: int, k: int) -> Config | None:
    """Return the measured tile for [M,K] @ [N,K].T or None for vLLM."""
    return _table().get((m, n, k))


def linear(x, weight, fallback, bias=None):
    """Use the original linear operator for all unsupported inputs.

    fallback receives (x, weight, bias). Use the same preprocessed weight
    required by that operator. No JIT tuning runs during dispatch.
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
        and not x.is_neg()
        and not weight.is_neg()
        and not (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
        and not torch.is_autocast_enabled("cuda")
        and x.data_ptr() % 16 == weight.data_ptr() % 16 == 0
        and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
        == "gfx1201"
    ):
        config = select_config(len(x), len(weight), x.size(1))
        if config is not None:
            return matmul_bf16(x, weight, config)
    return fallback(x, weight, bias)
