"""Exercise the published table, unsupported inputs and one GPU case per config."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import torch
from selector import linear, select_config


def table_cases():
    with Path(__file__).with_name("baseline.csv").open() as f:
        rows = list(csv.DictReader(f))
    shapes = defaultdict(list)
    seen = set()
    for row in rows:
        key = tuple(int(row[k]) for k in ("m", "n", "k"))
        assert key not in seen
        seen.add(key)
        cfg = select_config(*key)
        if row["route"] == "vllm":
            assert cfg is None
        else:
            assert cfg is not None and int(row["validation_gpu"]) != int(row["gpu"])
            assert (
                int(row["validation_wins"]) >= 18
                and float(row["selected_saved_pct"]) >= 1.0
            )
            shapes[cfg].append(key)
    assert select_config(33, 151936, 2048) is None
    assert select_config(8, 32, 15) is None
    print(f"{len(seen)} unique shape decisions and {len(shapes)} kernel configurations")
    return shapes


@torch.inference_mode()
def check_device(shapes):
    def unexpected(*_args):
        raise AssertionError("Expected the measured kernel")

    def fallback(a, b, bias):
        return torch.nn.functional.linear(a, b, bias)

    torch.manual_seed(145)
    tested_bias = False
    for cfg, cases in shapes.items():
        m, n, k = min(cases, key=lambda x: x[0] * x[1] * x[2])
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        y = linear(a, b, unexpected)
        assert y.dtype == a.dtype and y.shape == (m, n) and y.is_contiguous()
        for start in range(0, m, 256):
            ref = a[start : start + 256].float() @ b.float().T
            err = (y[start : start + 256].float() - ref).norm() / ref.norm()
            assert err < 0.003, (cfg, float(err))
        if not tested_bias:
            bias = torch.randn(n, device=a.device, dtype=a.dtype)

            def check_bias(x, weight, offset):
                return x, weight, offset

            x, weight, offset = linear(a, b, check_bias, bias)
            assert x is a and weight is b and offset is bias
            del x, weight, offset, bias
            tested_bias = True
        del y, a, b
    a = torch.randn(3, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(64, 256, device="cuda", dtype=a.dtype)
    bias = torch.randn(64, device="cuda", dtype=a.dtype)
    for offset in (None, bias):
        torch.testing.assert_close(
            linear(a, b, fallback, offset), fallback(a, b, offset)
        )
    print("All configuration checks passed")


if __name__ == "__main__":
    choices = table_cases()
    if "--table-only" not in sys.argv:
        check_device(choices)
