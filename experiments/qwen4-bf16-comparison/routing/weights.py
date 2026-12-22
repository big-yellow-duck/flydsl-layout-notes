"""Weight staging for a routing study on a memory-limited single GPU.

Only the expert projections come from the Intel W4A16 checkpoint in int4
mode. Load the same original dense tensors for both modes. The embedding
table and BF16 experts are backed by their original safetensors on disk.
All projections are computed by the vLLM BF16 backend. No timing claims.
"""

import json
import mmap
import os
import re
import struct
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from safetensors import safe_open

BASE = Path(os.environ["H"])
INT4 = Path(os.environ["J"])
PREFIX = "model.language_model.layers."
EMBED = PREFIX + "1.ple.ple_embedding.ngram_embedding.shard_"


@triton.jit
def _expand(packed, scales, active, weight, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    # compressed-tensors pack-quantized format. Each row has a multiple
    # of 128 inputs, so groups of 128 never cross an output row boundary.
    expert = tl.load(active + tl.program_id(1))
    i = expert * STRIDE + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(packed + i // 8).to(tl.uint32)
    code = ((q >> ((i % 8) * 4)) & 15).to(tl.int32) - 8
    scale = tl.load(scales + i // 128).to(tl.float32)
    tl.store(weight + i, code.to(tl.float32) * scale)


def expand(pair, active, out):
    stride = out.shape[1] * out.shape[2]
    assert stride % 1024 == 0 and out.is_contiguous() and out.dtype == torch.bfloat16
    assert active.dtype == torch.int32 and active.is_contiguous()
    _expand[(stride // 1024, len(active))](
        *pair, active, out, stride, 1024, num_warps=4
    )


def index(path):
    return json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]


class Mapped:
    def __init__(self, root):
        self.root = root
        self.files = index(root)
        self.handles = {}
        self.headers = {}

    def get(self, k):
        file = self.files[k]
        if file not in self.handles:
            self.handles[file] = safe_open(
                self.root / file, framework="pt", device="cpu"
            )
        return self.handles[file].get_tensor(k)

    def ngram(self, k):
        file = self.root / self.files[k]
        if file not in self.headers:
            with file.open("rb") as fd:
                n = struct.unpack("<Q", fd.read(8))[0]
                self.headers[file] = 8 + n, json.loads(fd.read(n))
        offset, header = self.headers[file]
        spec = header[k]
        assert spec["dtype"] == "BF16" and spec["shape"] == [1250028, 128], spec
        # Read exact bit patterns. Limit speculative read-ahead of random rows.
        x = np.memmap(
            file,
            mode="r",
            dtype="<u2",
            shape=tuple(spec["shape"]),
            offset=offset + spec["data_offsets"][0],
        )
        x._mmap.madvise(mmap.MADV_RANDOM)
        return x


class Store:
    def __init__(self, mode="int4"):
        assert mode in ("int4", "bf16")
        self.mode = mode
        self.b = Mapped(BASE)
        self.w = Mapped(INT4) if mode == "int4" else None
        self.w4 = {}
        self.checks = {}
        self.table = None
        self.bf16_checked = set()

    def use_original_experts(self):
        """Run the BF16 control in the same process with all dense state unchanged."""
        assert self.mode == "int4" and len(self.w4) == 40
        torch.cuda.synchronize()
        self.w4.clear()
        self.w = None
        self.mode = "bf16"
        self.checks = {
            k: v for k, v in self.checks.items() if not k.startswith(("w4_", "int4_"))
        }
        torch.cuda.empty_cache()
        print(
            "Original BF16 experts selected",
            torch.cuda.memory_allocated() / 2**30,
            "GiB",
        )

    def embeddings(self, ids):
        idx = ids.detach().cpu().numpy().astype(np.int64, copy=False).reshape(-1)
        assert idx.min() >= 0 and idx.max() < 160003584
        # Repeated ngrams are common both within a prompt and across requests.
        rows, order = np.unique(idx, return_inverse=True)
        output = np.empty((len(rows), 128), dtype=np.uint16)
        bounds = rows.searchsorted(np.arange(129) * 1250028)
        for i in np.flatnonzero(np.diff(bounds)):
            sl = slice(bounds[i], bounds[i + 1])
            output[sl] = self.table[i][rows[sl] - i * 1250028]
        result = torch.from_numpy(output[order]).view(torch.bfloat16)
        return result.reshape(*ids.shape, 128).to(ids.device)

    def load_table(self):
        self.table = [self.b.ngram(f"{EMBED}{i}.weight") for i in range(128)]
        # Cross-check independent mmap addressing against safetensors on all shards.
        for i, t in enumerate(self.table):
            view = self.b.get(f"{EMBED}{i}.weight")
            for row in (0, 17, 1250027):
                assert np.array_equal(t[row], view[row].view(torch.uint16).numpy())
        self.checks["ple_safetensors_rows"] = 128 * 3

    def load_model(self, model):
        start = time.time()
        keys = [
            k
            for k in self.b.files
            if (k.startswith("model.language_model.") or k == "lm_head.weight")
            and ".mlp.experts." not in k
            and not k.startswith(EMBED)
        ]
        assert len(keys) == 894, len(keys)
        loaded = model.load_weights((k, self.b.get(k)) for k in sorted(keys))
        names = set(dict(model.named_parameters()))
        missing = names - loaded
        unexpected = [
            k
            for k in missing
            if not re.search(r"\.mlp\.experts\.routed_experts\.w(13|2)_weight$", k)
        ]
        assert not unexpected and len(missing) == 80, (
            len(missing),
            sorted(unexpected)[:30],
        )
        self.checks.update(
            dense_checkpoint_tensors=len(keys),
            dense_parameters=len(names) - 80,
            staged_expert_parameters=len(missing),
        )
        print(
            "Dense model loaded", self.checks, round(time.time() - start, 2), flush=True
        )
        self.load_table()
        self.active = torch.arange(256, dtype=torch.int32, device="cuda")
        if self.mode == "int4":
            self.load_int4()
        print("Weights ready", self.checks, round(time.time() - start, 2), flush=True)

    def load_int4(self):
        cfg = json.loads((INT4 / "config.json").read_text())["quantization_config"]
        g = cfg["config_groups"]["group_0"]
        q = g["weights"]
        assert (g["format"], q["num_bits"], q["symmetric"], q["group_size"]) == (
            "pack-quantized",
            4,
            True,
            128,
        )
        assert (
            len(
                [
                    k
                    for k in self.w.files
                    if k.startswith(PREFIX) and ".mlp.experts." in k
                ]
            )
            == 92160
        )
        for i in range(40):
            self.w4[i] = self.quant_layer(i)
            if (i + 1) % 5 == 0:
                print(
                    "Loaded routed W4",
                    i + 1,
                    "GiB",
                    round(torch.cuda.memory_allocated() / 2**30, 2),
                    flush=True,
                )
        self.w.handles.clear()
        self.checks["w4_expert_matrices"] = 256 * 40 * 3
        self.validate_expand()

    def quant_layer(self, i):
        def pack(projs, n, k):
            # Gate first, then up, following Qwen's fused checkpoint layout.
            base = [
                [f"{PREFIX}{i}.mlp.experts.{e}.{p}_proj.weight_" for e in range(256)]
                for p in projs
            ]
            for names in base:
                assert all(
                    self.w.get(name + "shape").tolist() == [n, k] for name in names
                )

            def join(leaf, dtype, cols):
                result = torch.empty(
                    (256, n * len(base), cols), device="cpu", dtype=dtype
                )
                for j, names in enumerate(base):
                    tensors = [self.w.get(name + leaf) for name in names]
                    assert all(
                        x.shape == (n, cols) and x.dtype == dtype for x in tensors
                    )
                    torch.stack(tensors, out=result[:, j * n : (j + 1) * n, :])
                return result.to("cuda")

            return join("packed", torch.int32, k // 8), join(
                "scale", torch.float16, k // 128
            )

        return pack(("gate", "up"), 512, 2048), pack(("down",), 2048, 512)

    def validate_expand(self):
        from compressed_tensors.compressors.pack_quantized.helpers import (
            unpack_from_int32,
        )

        tested = 0
        for i in (0, 17, 39):
            for j, (n, k) in enumerate(((1024, 2048), (2048, 512))):
                chosen = [0, 101, 255]
                weights = torch.empty((256, n, k), dtype=torch.bfloat16, device="cuda")
                pair = self.w4[i][j]
                expand(
                    pair,
                    torch.tensor(chosen, device="cuda", dtype=torch.int32),
                    weights,
                )
                for e in chosen:
                    p, s = pair
                    raw = unpack_from_int32(p[e].cpu(), 4, torch.Size((n, k)))
                    reference = (
                        raw.float() * s[e].cpu().float().repeat_interleave(128, dim=1)
                    ).bfloat16()
                    assert torch.equal(reference, weights[e].cpu()), (i, e, j)
                    assert torch.isfinite(reference).all()
                    tested += n * k
                del weights
        self.checks["int4_values_vs_compressed_tensors"] = tested
        torch.cuda.empty_cache()

    def stage(self, i, ids, gate_up, down):
        active = self.active
        if ids.shape[0] < 128 or (self.mode == "bf16" and ids.shape[0] < 512):
            active = ids.flatten().to(torch.int32).unique()
        if self.mode == "int4":
            pair = self.w4[i]
            expand(pair[0], active, gate_up)
            expand(pair[1], active, down)
            return
        assert self.mode == "bf16" and not self.w4
        for dest, name in ((gate_up, "gate_up"), (down, "down")):
            x = self.b.get(f"{PREFIX}{i}.mlp.experts.{name}_proj")
            assert x.shape == dest.shape and x.dtype == dest.dtype
            if len(active) == 256:
                dest.copy_(x)
            else:
                # Select only live experts for small BF16 control runs.
                cpu = active.cpu().tolist()
                for e in cpu:
                    dest[e].copy_(x[e])
            if (i, name) not in self.bf16_checked:
                e = int(active[(i * 31) % len(active)])
                for row in (0, x.shape[1] // 2, -1):
                    assert torch.equal(x[e, row], dest[e, row].cpu())
                self.bf16_checked.add((i, name))
                self.checks["bf16_staged_tensors_sampled"] = len(self.bf16_checked)
