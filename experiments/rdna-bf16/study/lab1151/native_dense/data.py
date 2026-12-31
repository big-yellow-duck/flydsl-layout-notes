"""Layer-ordered operands for the stock-order dense qualification on gfx1151."""

import hashlib
import json
from functools import lru_cache

import torch
from safetensors.torch import load_file
from vllm.models.qwen4_exp.amd.hyperconnection import hc_silu

from checkpoint import CAP, loaded

from .grid import BASE, SIZES


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=64)
def snapshot(family, m):
    root = BASE.parent / ("bf16_extra" if family == "extra" else "bf16")
    meta, *rows = map(json.loads, (root / "capture.jsonl").read_text().splitlines())
    (row,) = [r for r in rows if r["m"] == m]
    assert meta["kv"] == "bfloat16" and meta["dtype"] == "torch.bfloat16"
    assert row["qsa_bf16"][str(m)] == 10
    f = root / family / f"{m}.safetensors"
    assert row["sha256"][family] == sha(f)
    return f, row["sha256"][family]


def weights(sid, single=False):
    if single or sid in (120, 154):
        n, k, s = SIZES[sid]
        f = CAP / f"{n}-{k}-{s}.safetensors"
        mat = load_file(str(f))["weight"]
        assert mat.shape == (n, k) and mat.dtype == torch.bfloat16
        w = torch.full((n, s), float("nan"), device="cuda", dtype=mat.dtype)[:, :k]
        w.copy_(mat)
        return (w,)
    return loaded(sid, "cuda")


def operands(sid, m, ws, *, fake=False):
    n, k, s = SIZES[sid]
    if fake:
        return [
            (torch.randn(m, k, dtype=torch.bfloat16, device="cuda"), w) for w in ws
        ], None
    if sid in (120, 154):
        path, digest = snapshot("extra", m)
        data = load_file(str(path))
        x = data[str(sid)][None].cuda()
    elif sid in (155, 111):
        path, digest = snapshot("hc", m)
        data = load_file(str(path))
        if sid == 111:
            assert m not in (1, 2, 4)
            x = torch.stack([hc_silu(t, 4) for t in data["a"].cuda().unbind()])
        else:
            x = data["x"][:80].cuda()
    elif sid in (117, 112):
        path, digest = snapshot("shared", m)
        data = load_file(str(path))
        x = data["x" if sid == 117 else "hidden"].cuda()
    else:
        path, digest = snapshot("stack_inputs", m)
        data = load_file(str(path))
        if sid == 24:
            x = data["after"].cuda()
            ids = list(range(40))
            group = 2
        else:
            assert sid in (109, 110, 115, 116)
            ids = [i for i in range(40) if (i % 4 == 3) == (sid in (110, 116))]
            x = data["before"][ids].cuda()
            group = int(sid in (115, 116))
        idx = torch.arange(96, device="cuda")
        seen = torch.stack([w[(idx * 107 + 5) % n, (idx * 307 + 71) % k] for w in ws])
        expected = data["samples"][[3 * i + group for i in ids[: len(ws)]]]
        assert torch.equal(seen.cpu(), expected)
    assert x.shape[1:] == (m, k) and x.dtype == torch.bfloat16 and x.is_contiguous()
    assert all(
        w.stride() == (s, 1) and w.shape == (n, k) and w.dtype == x.dtype for w in ws
    )
    return list(zip(x[: len(ws)].unbind(), ws, strict=True)), digest
