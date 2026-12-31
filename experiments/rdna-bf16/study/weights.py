"""Read only the safetensors headers of selected local model snapshots."""

import json
import os
import re
from collections import Counter
from pathlib import Path

from qwen_trace import QWEN

SNAPSHOTS = {
    "nvidia/Qwen4-35B-A3B-NVFP4": "00b1f612ea8c24739c2fc38d010d92ce54349e22",
    "Qwen/Qwen4-35B-A3B": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    "nvidia/Qwen3.8-27B-NVFP4-QAD": "cd46ab575a5a687f0bc3e54251016fc2cc1a6aef",
    "QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4": "a07bf63ed441cfa8b58731c2ad1ff60fe243ce91",
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4": "10be8b0abc62ea899ac715f7d9ad29517b203604",
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant": "29586efd3008f8df8f0c6fd573ec283e3cd85e43",
}
HOME = Path(os.getenv("HF_HOME", Path.home() / ".cache/huggingface"))
HUB = Path(os.getenv("HF_HUB_CACHE", HOME / "hub"))


def extract():
    result = []
    for model, revision in SNAPSHOTS.items():
        path = HUB / ("models--" + model.replace("/", "--")) / "snapshots" / revision
        files = sorted(path.glob("*.safetensors"))
        assert files, path
        amounts = Counter()
        for file in files:
            with file.open("rb") as src:
                length = int.from_bytes(src.read(8), "little")
                assert 1 <= length <= 100_000_000
                tensors = json.loads(src.read(length))
            for name, t in tensors.items():
                if (
                    name == "__metadata__"
                    or len(t["shape"]) != 2
                    or not name.endswith((".weight", ".weight_packed"))
                ):
                    continue
                if any(
                    v in name
                    for v in (
                        "experts.",
                        "visual.",
                        "vision",
                        "mtp.",
                        "embed",
                        "encoder.",
                    )
                ):
                    continue
                key = re.sub(r"^.*?layers\.\d+\.", "", name)
                key = key.removeprefix("model.language_model.")
                amounts[(key, t["dtype"], *t["shape"])] += 1
        for (name, dtype, n, k), count in sorted(amounts.items()):
            result.append(
                dict(
                    model=model,
                    revision=revision,
                    parameter=name,
                    storage_dtype=dtype,
                    stored_n=n,
                    stored_k=k,
                    tensors=count,
                )
            )
    validate(result)
    return result


def check_qwen4(weights):
    def merged(role, parts, count=None, pad=0):
        k, n, calls = QWEN[role]
        width = 0
        for name in parts.split():
            dtype, rows, cols, num = weights[name + ".weight"]
            assert dtype == "BF16" and cols == k and num == (count or calls), (
                name,
                weights[name + ".weight"],
            )
            width += rows
        assert width + pad == n, (role, width)

    merged("gdn_qkvz", "linear_attn.in_proj_qkv linear_attn.in_proj_z")
    merged("gdn_ba", "linear_attn.in_proj_b linear_attn.in_proj_a")
    merged("attn_out", "linear_attn.out_proj", 30)
    merged("attn_out", "self_attn.o_proj", 10)
    merged("qsa_qkv", "self_attn.q_proj self_attn.k_proj self_attn.v_proj")
    merged("qsa_indexer", "self_attn.indexer.index_qk_proj")
    merged("ple_kv", "ple.key_proj ple.value_proj")
    merged(
        "shared_gate_up",
        "mlp.shared_expert.gate_proj mlp.shared_expert.up_proj",
    )
    merged("shared_down", "mlp.shared_expert.down_proj")
    merged("router", "mlp.gate")
    merged("shared_scalar_gate", "mlp.shared_expert_gate")
    for side in ("attn_hyper_connection", "mlp_hyper_connection"):
        merged(
            "hc_down_inject",
            f"{side}.input_mix_weight_down {side}.block_inject_weight",
            40,
            pad=12,
        )
        merged("hc_up", f"{side}.input_mix_weight_up", 40)
    merged("hc_final_down", "hyper_connection_mixer.input_mix_weight_down")
    merged("hc_up", "hyper_connection_mixer.input_mix_weight_up", 1)
    merged("lm_head", "lm_head")


def validate(records):
    for model in SNAPSHOTS:
        weights = {
            r["parameter"]: (
                r["storage_dtype"],
                int(r["stored_n"]),
                int(r["stored_k"]),
                int(r["tensors"]),
            )
            for r in records
            if r["model"] == model and r["revision"] == SNAPSHOTS[model]
        }
        if "Qwen4" in model:
            check_qwen4(weights)
        elif model.startswith("nvidia/Qwen3.8"):
            for side in "ab":
                assert weights[f"linear_attn.in_proj_{side}.weight"] == (
                    "BF16",
                    48,
                    5120,
                    48,
                )
            assert weights["lm_head.weight"] == ("U8", 248320, 2560, 1)
        elif model.startswith("QUASAR-QAT"):
            assert weights["lm_head.weight"] == ("BF16", 248320, 5120, 1)
        elif model.endswith("-assistant"):
            for side in ("attention_conv", "mlp_conv"):
                assert weights[side + ".kernel_projection.weight"] == (
                    "BF16",
                    1664,
                    6656,
                    5,
                )
        else:
            assert weights["lm_head.weight"] == ("U8", 202048, 3328, 1)
