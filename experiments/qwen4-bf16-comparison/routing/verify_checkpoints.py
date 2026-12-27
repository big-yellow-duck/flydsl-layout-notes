"""Sanity-check projection order, scale and shared tensors on the pinned weights."""

import json
from pathlib import Path

import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
from weights import BASE, INT4, PREFIX, Mapped


def audit():
    a, b = Mapped(BASE), Mapped(INT4)
    checked, missing = 0, 0
    for k, f in b.files.items():
        if k not in a.files or (
            not k.startswith("model.language_model.") and k != "lm_head.weight"
        ):
            continue
        if "ngram_embedding.shard" in k:
            continue
        if not (b.root / f).exists():
            missing += 1
            continue
        assert torch.equal(a.get(k), b.get(k)), k
        checked += 1
    print(
        "Identical dense checkpoint tensors",
        checked,
        "not downloaded in Intel files",
        missing,
    )
    results = []
    for i in (0, 7, 13, 19, 23, 31, 35, 39):
        for e in (0, 107, 255):
            for p in ("gate", "up", "down"):
                prefix = f"{PREFIX}{i}.mlp.experts."
                name = f"{prefix}{e}.{p}_proj.weight_"
                q, s, shape = (b.get(name + n) for n in ("packed", "scale", "shape"))
                unpacked = unpack_from_int32(q, 4, torch.Size(shape.tolist()))
                w = (
                    (unpacked.float() * s.repeat_interleave(128, dim=1).float())
                    .bfloat16()
                    .float()
                )
                if p == "down":
                    ref = a.get(prefix + "down_proj")[e]
                else:
                    ref = a.get(prefix + "gate_up_proj")[e].chunk(2)[int(p == "up")]
                assert w.shape == ref.shape
                cos = torch.nn.functional.cosine_similarity(
                    w.flatten(), ref.flatten().float(), dim=0
                ).item()
                results.append(
                    {"layer": i, "expert": e, "projection": p, "cosine": cos}
                )
                assert cos > 0.9, (i, e, p, cos)
    sims = [r["cosine"] for r in results]
    print(
        "Expert weights cosine min / mean / max",
        min(sims),
        sum(sims) / len(sims),
        max(sims),
    )
    Path("results").mkdir(exist_ok=True)
    Path("results/checkpoints.json").write_text(
        json.dumps(
            {
                "base": BASE.name,
                "int4": INT4.name,
                "dense_equal": checked,
                "dense_not_compared": missing,
                "expert_samples": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    audit()
