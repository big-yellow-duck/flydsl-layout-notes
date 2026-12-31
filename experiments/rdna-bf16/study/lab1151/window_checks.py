"""Run the checked-out sparse attention reference suite in an isolated process."""

from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from window_probe import op


def run():
    base = Path(__file__).resolve().parents[2] / "vllm-rdna3-nvfp4"
    sys.path.insert(0, str(base))
    from tests.kernels.attention.test_rocm_octave import (
        CACHE_DTYPES,
        test_sparse_decode_matches_reference,
    )

    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151"
    for name in sys.argv[1:]:
        candidate = op(name)
        calls = 0

        def tested(*args, **kwargs):
            nonlocal calls
            calls += 1
            return candidate(*args, **kwargs)

        with patch.object(torch.ops._C, "octave_decode_sparse", tested):
            n = 0
            for fmt, hkv, window, dtype in product(
                CACHE_DTYPES,
                (1, 2),
                ("off", "on", "evicted"),
                (torch.float16, torch.bfloat16),
            ):
                before = calls
                test_sparse_decode_matches_reference(
                    fmt, hkv, 6, 64, window, dtype, None
                )
                assert calls > before
                n += 1
                print("checked", name, fmt, hkv, window, dtype)
            assert n == 36
            print(name, n, "reference cases passed", calls, "invocations")


if __name__ == "__main__":
    with torch.inference_mode():
        run()
