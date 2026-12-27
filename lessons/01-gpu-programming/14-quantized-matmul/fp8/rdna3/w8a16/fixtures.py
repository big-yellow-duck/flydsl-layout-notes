"""Real Qwen3.8 FP8 projections, plus deterministic offline fixtures."""

import argparse
import json
import struct
from pathlib import Path

import torch

MODEL = "nvidia/Qwen3.8-27B-NVFP4-QAD"
REVISION = "cd46ab575a5a687f0bc3e54251016fc2cc1a6aef"
SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--nvidia--Qwen3.8-27B-NVFP4-QAD/snapshots"
    / REVISION
)
# (layer, group, (projection, N) pairs, K)
PROJECTIONS = {
    "out": (3, "self_attn", (("o_proj", 5120),), 6144),
    "qkv": (
        3,
        "self_attn",
        (("q_proj", 12288), ("k_proj", 1024), ("v_proj", 1024)),
        5120,
    ),
    "qkvz": (0, "linear_attn", (("in_proj_qkv", 10240), ("in_proj_z", 6144)), 5120),
    "k": (3, "self_attn", (("k_proj", 1024),), 5120),
    "q": (3, "self_attn", (("q_proj", 12288),), 5120),
    "z": (0, "linear_attn", (("in_proj_z", 6144),), 5120),
    "linear-qkv": (0, "linear_attn", (("in_proj_qkv", 10240),), 5120),
    "linear-out": (0, "linear_attn", (("out_proj", 5120),), 6144),
}


def _header(f):
    size = int.from_bytes(f.read(8), "little")
    if not 0 < size < 100_000_000:
        raise ValueError("invalid safetensors header length")
    return json.loads(f.read(size)), 8 + size


def inventory(root):
    """Count FP8 weights and verify the scale granularity using just shard metadata and scalars."""
    weights = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    groups = {}
    scales = {}
    total = 0
    for shard in sorted(set(weights.values())):
        with (root / shard).open("rb") as f:
            header, offset = _header(f)
            for name, entry in header.items():
                if not name.endswith(".weight") or entry["dtype"] != "F8_E4M3":
                    continue
                scale = header[name + "_scale"]
                start, stop = scale["data_offsets"]
                if scale["dtype"] != "F32" or scale["shape"] or stop - start != 4:
                    raise ValueError(f"expected scalar FP32 multiplier for {name}")
                f.seek(offset + start)
                (value,) = struct.unpack("<f", f.read(4))
                if not 0 < value < float("inf"):
                    raise ValueError(f"invalid scale for {name}")
                layer, group, proj = name.split(".")[-4:-1]
                n, k = entry["shape"]
                start, stop = entry["data_offsets"]
                if stop - start != n * k:
                    raise ValueError(f"expected one byte per code for {name}")
                groups.setdefault((group + "." + proj, n, k), []).append(int(layer))
                scales[(group, int(layer), proj)] = value
                total += n * k
    if not groups:
        raise ValueError("no FP8 projections found")
    stacked = {}
    for name in ("qkv", "qkvz"):
        _, group, parts, _ = PROJECTIONS[name]
        layers = sorted({i for g, i, _ in scales if g == group})
        stacked[name] = [
            i
            for i in layers
            if len({scales[group, i, suffix] for suffix, _ in parts}) == 1
        ]
    return {
        "revision": root.resolve().name,
        "weight_dtype": "F8_E4M3",
        "scale_dtype": "F32",
        "scale_shape": [],
        "weight_count": len(scales),
        "weight_bytes": total,
        "projections": [
            {"name": name, "shape": [n, k], "layers": sorted(ids)}
            for (name, n, k), ids in sorted(groups.items())
        ],
        "layers_with_equal_scales": stacked,
    }


def _read(path, names):
    # Read only the requested tensors. The lesson environment has no safetensors dependency.
    with path.open("rb") as f:
        header, offset = _header(f)
        result = []
        for name, dtype, count in names:
            entry = header[name]
            start, stop = entry["data_offsets"]
            if entry["dtype"] != dtype or stop - start != count or start < 0:
                raise ValueError(f"unexpected storage for {name}")
            f.seek(offset + start)
            raw = bytearray(count)
            if f.readinto(raw) != count:
                raise ValueError(f"short read for {name}")
            values = torch.frombuffer(
                raw, dtype=torch.uint8 if dtype == "F8_E4M3" else torch.float32
            )
            result.append(values.reshape(entry["shape"]))
        return result


def projection(name, snapshot=None, repeat=0):
    layer, group, parts, k = PROJECTIONS[name]
    layer += (4 if group == "self_attn" else 1) * repeat
    n = sum(count for _, count in parts)
    if snapshot is None:
        gen = torch.Generator().manual_seed(20261223 + layer + n)
        b = (
            (torch.randn((n, k), generator=gen) * 24)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        return b.cuda(), torch.tensor(0.00083, device="cuda")
    root = Path(snapshot)
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights, scales = [], []
    for suffix, count in parts:
        key = f"model.language_model.layers.{layer}.{group}.{suffix}.weight"
        if index[key] != index[key + "_scale"]:
            raise ValueError("expected scale in the same shard")
        w, scale = _read(
            root / index[key], [(key, "F8_E4M3", count * k), (key + "_scale", "F32", 4)]
        )
        if w.shape != (count, k) or scale.ndim or not 0 < scale < float("inf"):
            raise ValueError(f"unexpected projection {key}")
        weights.append(w)
        scales.append(scale)
    if not all(s == scales[0] for s in scales):
        raise ValueError("stacked projections require equal scales")
    b = torch.cat(weights).view(torch.float8_e4m3fn)
    if torch.isnan(b.float()).any():
        raise ValueError("only finite checkpoint weights are supported")
    return b.cuda(), scales[0].cuda()


def activations(m, k, seed):
    return (
        torch.randn((m, k), generator=torch.Generator().manual_seed(seed))
        .bfloat16()
        .cuda()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=inventory.__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    print(json.dumps(inventory(parser.parse_args().snapshot), indent=2))
