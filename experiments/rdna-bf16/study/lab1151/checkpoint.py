"""Reconstruct Qwen4 TP1 BF16 projections in model layer order for a rotation test.

Check the first logical matrix against weights captured inside the actual vLLM
post-load operator. The last 12 unused physical rows in HC down are zeroed.
"""

import os, json, sys
from pathlib import Path
import torch
from safetensors import safe_open
from real_roles import roles
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
CAP = ROOT / "runs" / "captured"
BASE = Path(os.environ["MODEL_PATH"])
FILES = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]


def project(sid):
    prefix = "model.language_model."
    for i in range(40):
        layer = f"{prefix}layers.{i}."
        gdn = layer + "linear_attn.in_proj_qkv.weight" in FILES

        def block(mod, *keys):
            return [layer + mod + "." + field + ".weight" for field in keys]

        if sid == 109 and gdn:
            yield block("linear_attn", "in_proj_qkv", "in_proj_z")
        if sid == 115 and gdn:
            yield block("linear_attn", "in_proj_b", "in_proj_a")
        if sid == 110 and not gdn:
            yield block("self_attn", "q_proj", "k_proj", "v_proj")
        if sid == 116 and not gdn:
            yield block("self_attn", "indexer.index_qk_proj")
        if sid == 24:
            yield (
                block("linear_attn", "out_proj")
                if gdn
                else block("self_attn", "o_proj")
            )
        if sid == 117:
            yield block("mlp.shared_expert", "gate_proj", "up_proj")
        if sid == 112:
            yield block("mlp.shared_expert", "down_proj")
        if sid in (111, 155):
            for branch in ("attn_hyper_connection", "mlp_hyper_connection"):
                if sid == 111:
                    yield block(branch, "input_mix_weight_up")
                else:
                    yield block(branch, "input_mix_weight_down", "block_inject_weight")
    if sid == 111:
        yield [prefix + "hyper_connection_mixer.input_mix_weight_up.weight"]


def load_tensor(key):
    with safe_open(BASE / FILES[key], framework="pt") as f:
        x = f.get_tensor(key)
        assert x.dtype == torch.bfloat16
        return x


def loaded(sid, device="cpu"):
    n, k, stride, count = roles[sid]
    captured = load_file(str(CAP / f"{n}-{k}-{stride}.safetensors"))["weight"]
    assert captured.shape == (n, k)
    views = []
    for i, names in enumerate(project(sid)):
        parts = [load_tensor(name) for name in names]
        w = torch.cat(parts) if len(parts) > 1 else parts[0]
        valid = 260 if sid == 155 else n
        assert w.shape == (valid, k)
        if i == 0 and not torch.equal(w, captured[:valid]):
            raise ValueError((names, (w != captured[:valid]).float().mean().item()))
        storage = torch.zeros(n, stride, dtype=w.dtype, device=device)
        storage[:valid, :k].copy_(w)
        views.append(storage[:, :k])
    assert len(views) == count and len({x.data_ptr() for x in views}) == count
    return tuple(views)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for sid, role in roles.items():
        ws = loaded(sid)
        print(sid, role, "equal first, distinct matrices", len(ws))
        del ws
