"""Run a lab script with an isolated sparse Octave op for a causal A/B.

Only in-process GPU workers are supported. Verify the op was reached at
capture time. The installed library and on-disk vLLM tree stay unchanged.
"""

import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch
import torch
from window_probe import op


def main():
    name, script, *rest = sys.argv[1:]
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    # Let Dynamo and Inductor discover the registered OpOverloadPackets
    # before applying the process-local diagnostic to the one Python caller.
    import graph_dual  # noqa: F401
    import torch._inductor.compile_fx  # noqa: F401

    variant = op(name)
    calls = graphs = 0

    def forward(*args, **kw):
        nonlocal calls, graphs
        calls += 1
        capture = torch.cuda.is_current_stream_capturing()
        graphs += int(capture)
        if calls == 1 or capture and graphs == 1:
            print(
                "window_op",
                name,
                capture,
                [
                    (tuple(a.shape), str(a.dtype)) if isinstance(a, torch.Tensor) else a
                    for a in args
                ],
                flush=True,
            )
        return variant(*args, **kw)

    path = Path(__file__).with_name(script)
    sys.argv = [str(path)] + rest
    with patch.object(torch.ops._C, "octave_decode_sparse", forward):
        runpy.run_path(str(path), run_name="__main__")
    print("window_calls", name, calls, graphs, flush=True)
    assert calls and graphs


if __name__ == "__main__":
    main()
