"""Host-side shape checks only. No GPU, JIT, math or timing assertions."""

import sys
from contextlib import nullcontext
from unittest.mock import patch

import torch

from build import HERE, MS, SKINNY, read_rows, shape

sys.path.insert(0, str(SKINNY))
import configs  # noqa: E402
import kernel  # noqa: E402


class Operand:
    """Aligned BF16 tensor metadata for the wrapper's host-side checks."""

    is_cuda = True
    dtype = torch.bfloat16
    device = torch.device("meta")

    def __init__(self, rows, width):
        self.tensor = torch.empty((rows, width), device=self.device, dtype=self.dtype)
        self.shape = self.tensor.shape

    def __getitem__(self, key):
        return self.tensor[key]

    def is_contiguous(self):
        return self.tensor.is_contiguous()

    def data_ptr(self):
        return 4096


def verify(m, n, k, config):
    spans = []

    def count(x, w, y, pitch, col, rows, cols, width, *rest):
        assert (
            x.shape == (rows, width)
            and w.shape == (cols, width)
            and y.shape == (rows, pitch)
        )
        assert pitch == n and width == k
        assert max(t.numel() * t.element_size() for t in (x, w, y)) < 2**31
        r = x.storage_offset() // k
        assert w.storage_offset() == col * k and y.storage_offset() == r * n
        assert r + rows <= m and col + cols <= n
        for prev_r, prev_c, prev_rows, prev_cols in spans:
            assert r >= prev_r + prev_rows or col >= prev_c + prev_cols
        spans.append((r, col, rows, cols))

    with patch.object(kernel, "_launch", count):
        out = kernel.matmul_bf16(Operand(m, k), Operand(n, k), config)
    assert out.shape == (m, n) and sum(h * w for _, _, h, w in spans) == m * n
    return len(spans)


def main():
    inputs = list(read_rows(HERE / "sweep_shapes.csv"))
    original = list(read_rows(SKINNY / "shapes.csv"))
    assert inputs[: len(original)] == original
    calls = split = 0
    grid = sorted((*MS, 3, 1856, 6336))
    with (
        patch.object(torch.cuda, "device", lambda _: nullcontext()),
        patch.object(torch.cuda, "current_stream", lambda: None),
        patch.object(kernel.fx, "Stream", lambda _: None),
    ):
        for row in inputs:
            k, n = shape(row)
            for m in grid:
                for make in (configs.current, configs.challenger):
                    count = verify(m, n, k, make(m, n, k))
                    calls += 1
                    split += count > 1
    print(
        f"{len(inputs)} shapes x {len(grid)} M values x 2 settings = {calls} host checks passed"
    )
    print(
        f"{split} used multiple slabs. All buffers were under 2 GiB and each output tile was covered once."
    )
    print("No GPU execution or performance measurement.")


if __name__ == "__main__":
    main()
