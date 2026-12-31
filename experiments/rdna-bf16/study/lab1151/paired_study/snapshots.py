"""Check all pairs against checkpoint bytes without allocating GPU tensors.

Independently reconstruct captured probe values from component offsets, before
the GPU trial rebuilds the complete matrices and both rank-local views.
"""

import json
import os
import struct
from contextlib import ExitStack
from pathlib import Path

from review import F, R, obj, save, sha


def header(f):
    size = struct.unpack("<Q", f.read(8))[0]
    return size + 8, json.loads(f.read(size))


def read_probes(model):
    files = obj(model / "model.safetensors.index.json")["weight_map"]
    opened = {}
    with ExitStack() as stack:

        def matrix(key):
            name = files[key]
            if name not in opened:
                f = stack.enter_context((model / name).open("rb"))
                opened[name] = f, *header(f)
            f, start, schemas = opened[name]
            meta = schemas[key]
            n, k = meta["shape"]
            assert k == 2048 and meta["dtype"] == "BF16"
            return f, start + meta["data_offsets"][0], n

        expected = {}
        for layer in range(40):
            if layer % 4 == 3:
                parts = (("q_proj", "k_proj", "v_proj"), ("indexer.index_qk_proj",))
                module, sizes = "self_attn", ((8192, 512, 512), (640,))
            else:
                parts = (("in_proj_qkv", "in_proj_z"), ("in_proj_b", "in_proj_a"))
                module, sizes = "linear_attn", ((8192, 4096), (32, 32))
            prefix = f"model.language_model.layers.{layer}.{module}."
            for position, names in enumerate(parts):
                matrices = [matrix(prefix + p + ".weight") for p in names]
                assert tuple(n for _, _, n in matrices) == sizes[position]
                total = sum(sizes[position])
                probe = bytearray()
                for index in range(96):
                    row = (index * 107 + 5) % total
                    col = (index * 307 + 71) % 2048
                    for f, start, rows in matrices:
                        if row < rows:
                            f.seek(start + 2 * (2048 * row + col))
                            probe += f.read(2)
                            break
                        row -= rows
                assert len(probe) == 192
                expected[3 * layer + position] = probe
    return expected


def verify():
    model = Path(os.environ["MODEL_PATH"])
    root = R / "dec31/bf16"
    cfg, *rows = map(json.loads, (root / "capture.jsonl").read_text().splitlines())
    assert cfg["model"] == model.name
    assert cfg["kv"] == "bfloat16" and cfg["dtype"] == "torch.bfloat16"
    expected = read_probes(model)
    assert len(expected) == 80
    snapshots = {}
    for row in rows:
        if "pairs" not in row["sha256"]:
            continue
        m = row["m"]
        assert row["qsa_bf16"][str(m)] == 10
        path = root / "pairs" / f"{m}.safetensors"
        assert row["sha256"]["pairs"] == sha(path)
        with path.open("rb") as f:
            start, tensors = header(f)
            for key, shape in (
                ("gdn", [30, m, 2048]),
                ("qsa", [10, m, 2048]),
                ("samples", [120, 96]),
            ):
                assert (
                    tensors[key]["dtype"] == "BF16" and tensors[key]["shape"] == shape
                )
            pos = start + tensors["samples"]["data_offsets"][0]
            for index, values in expected.items():
                f.seek(pos + 192 * index)
                assert f.read(192) == values, (m, index)
        assert m not in snapshots
        snapshots[m] = row["sha256"]["pairs"]
    assert sorted(snapshots) == [
        *range(1, 9),
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        128,
        256,
        512,
    ]
    save(
        F / "inputs.json",
        {"capture": cfg, "pairs": snapshots, "checked_per_file": 80 * 96},
    )
    print(len(snapshots), "BF16 inputs,", 80 * 96, "paired probe values per input")


if __name__ == "__main__":
    verify()
