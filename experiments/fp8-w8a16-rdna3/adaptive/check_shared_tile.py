"""Replay the shared-LDS control that improved QKVZ at 32 rows."""

from dataclasses import replace

import torch
from strategies import run
from tuned import _SHARED


def shared_tiles(m, t):
    assert m <= t.block_m == 32
    for k in (64, 128):
        yield f"shared{k}", replace(_SHARED, stage_k=k)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.cuda.set_stream(torch.cuda.Stream())
    for source in ("qkvz", "qkv", "out"):
        run(
            source,
            "shared",
            0,
            (17, 24, 32),
            "shared",
            shared_tiles,
            (2909, 5231, 8087),
            True,
        )
    for source in ("qkvz", "qkv"):
        run(
            source,
            "range",
            0,
            range(17, 33),
            "range",
            lambda m, t: (("shared64", _SHARED),),
            (3571, 6827, 9851),
            True,
        )
