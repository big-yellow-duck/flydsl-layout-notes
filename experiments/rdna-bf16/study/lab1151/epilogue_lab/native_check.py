"""Exercise the real cold and cached wrappers with CPU tensor metadata."""

import json
import sys
from unittest.mock import patch

from preflight import Device, Runtime, Tensor

from .targets import ROOT


def check():
    runtime = Runtime()
    with patch.dict(sys.modules, runtime.modules()):
        from lab1151.rdna_linear import ops

        from .vector_store import VectorStoreConfig, matmul_vector_store

        with patch.dict(
            ops.KERNELS, {"vector_store": (VectorStoreConfig, matmul_vector_store)}
        ):
            plan = json.loads((ROOT / "native.json").read_text())
            count = 0
            for key, specs in plan.items():
                for spec in specs:
                    assert runtime.check(key, spec, "bf16") == 1
                    count += 1
            for key in ("gfx1151/131072/8192/256/320", "gfx1151/64/262144/4096/4160"):
                assert runtime.check(key, {"kernel": "vector_store"}, "bf16") == 2
            for key in (
                "gfx1151/63/8192/256/320",
                "gfx1151/64/8200/256/320",
                "gfx1151/64/8192/264/320",
            ):
                try:
                    runtime.check(key, {"kernel": "vector_store"}, "bf16")
                except ValueError:
                    continue
                raise AssertionError(("bad geometry accepted", key))
            wrong = Device("gfx1201")
            try:
                matmul_vector_store(
                    Tensor((64, 256), 2, wrong),
                    Tensor((8192, 256), 2, wrong),
                    VectorStoreConfig(),
                )
            except ValueError as error:
                assert "gfx1151" in str(error)
            else:
                raise AssertionError("wrong GPU accepted")
    print(
        count,
        "cold/cached wrappers matched, two slab boundaries and four rejection cases passed",
    )


if __name__ == "__main__":
    check()
