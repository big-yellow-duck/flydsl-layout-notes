"""Compile exactly the selected SwiGLU and down stages for the requested ISA."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import os, json
from unittest.mock import patch

import torch
import flydsl.expr as fx

from .grid import geometry
from . import kernels, packed
from lab1151.isa import inspect_code


def inspect(arch, table):
    assert os.environ.get("FLYDSL_GPU_ARCH") == arch
    with (
        torch.inference_mode(),
        patch.object(torch.cuda, "device", side_effect=nullcontext),
        patch.object(torch.cuda, "current_stream", return_value=None),
    ):
        for key, spec in sorted(table.items()):
            isa, *dims = key.split("/")
            m, n, k, pitch = map(int, dims)
            assert isa == arch and k == 2048 and n in (512, 1024)
            for up in (True, False):
                stage = "up" if up else "down"
                cfg = spec[stage]
                if not cfg:
                    continue
                ts = geometry(m, pitch, up, n // 2)
                for native in (False, True) if up else (False,):
                    if "sigmoid" in cfg:
                        from . import ordered

                        params = ordered.parameters(
                            m,
                            up,
                            ordered.Ordered(**cfg),
                            n // 2,
                            fused_activation=native,
                        )
                        obj = ordered.compile_tile(up, ts, params, fx.Stream(None))
                    elif "waves_k" in cfg:
                        from . import wide

                        params = wide.parameters(
                            m, up, wide.Matrix(**cfg), n // 2, fused_activation=native
                        )
                        obj = wide.compile_tile(up, ts, params, fx.Stream(None))
                    elif "lanes" in cfg:
                        params = packed.parameters(m, n // 2, packed.Packed(**cfg))
                        obj = packed.compile_tile(ts, params, fx.Stream(None))
                    else:
                        params = kernels.parameters(
                            m, up, kernels.Tile(**cfg), n // 2, fused_activation=native
                        )
                        obj = kernels.compile_tile(up, ts, params, fx.Stream(None))
                    stats = inspect_code(obj)
                    assert stats["wavefront_size"] == 32
                    assert stats["wmma" if "waves_k" in cfg else "dot"] > 0
                    assert not any(
                        stats[c]
                        for c in (
                            "vgpr_spill_count",
                            "sgpr_spill_count",
                            "private_segment_fixed_size",
                            "scratch",
                        )
                    ), (key, stage, cfg, stats)
                    yield dict(
                        key=key, stage=stage, fp32_silu=native, spec=cfg, **stats
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arch")
    p.add_argument("table", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(inspect(args.arch, json.loads(args.table.read_bytes())))
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(
        args.arch,
        len(rows),
        "kernels checked",
        max(r["vgpr_count"] for r in rows),
        "max VGPR",
    )
