"""Gather M1856 and M2048 using the existing HC model setup and prompt.

Write each layer to contiguous, file-backed BF16 storage while the model
is live. This avoids holding all layer copies plus their stacked tensors
and a full-sized finite mask in the APU's unified memory.
"""

import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def mapped(folder, m):
    shapes = {
        "x": (81, m, 8192),
        "a": (81, m, 256),
        "samples": (81, 96),
        "y": (81, m, 2048),
    }
    return {
        name: torch.from_file(
            str(folder / name),
            shared=True,
            size=prod(shape),
            dtype=torch.bfloat16,
            device="cpu",
        ).view(shape)
        for name, shape in shapes.items()
    }


def persist(path, data, pitches):
    metadata = {"baseline": "separate", "pitches": json.dumps(pitches)}
    save_file(data, str(path), metadata=metadata)
    with safe_open(str(path), framework="pt") as f:
        assert f.metadata() == metadata
        for name, t in data.items():
            seen = f.get_tensor(name)
            assert seen.shape == t.shape and seen.dtype == t.dtype
            assert all(torch.equal(seen[i], t[i]) for i in (0, 40, 80))


def capture(llm, m, *, requests=1):
    from capture_hc import ROOT, SamplingParams, hc

    assert 512 < m <= 2048 and 1 <= requests <= 8 and m % requests == 0
    path = ROOT / f"{m}.safetensors"
    if path.exists():
        return
    assert llm.reset_prefix_cache()
    mix = hc.GatedResidual._mix_normalized
    silu = hc.hc_silu
    pitches = []
    layers = 0
    with TemporaryDirectory(prefix=f".capture_{m}_", dir=ROOT) as tmp:
        folder = Path(tmp)
        data = mapped(folder, m)

        def record(k, i, t):
            row = data[k][i]
            assert row.shape == t.shape and t.dtype == torch.bfloat16
            # Copy through one host slice to avoid pinning an entire mapping.
            host = t.cpu()
            assert torch.isfinite(host).all(), (m, k, i)
            row.copy_(host)

        def save_silu(t, hc_count):
            if t.size(0) == m:
                assert hc_count == 4 and len(pitches) == layers
                record("a", layers, t)
                pitches.append(t.stride(0))
            return silu(t, hc_count)

        def save_mix(layer, hidden, x):
            nonlocal layers
            out = mix(layer, hidden, x)
            if x.size(0) == m:
                assert len(pitches) == layers + 1 and x.is_contiguous()
                b = layer.input_mix_weight_up.weight
                assert b.shape == (8192, 256) and b.is_contiguous()
                idx = torch.arange(96, device=b.device)
                record(
                    "samples", layers, b[(idx * 73 + 257) % 8192, (idx * 79 + 5) % 256]
                )
                record("x", layers, x)
                record("y", layers, out[1])
                layers += 1
            return out

        prompts = [
            {
                "prompt_token_ids": [
                    (7139 + 197 * i + s * 7) % 18000 + 32 for s in range(m // requests)
                ]
            }
            for i in range(requests)
        ]
        params = SamplingParams(
            temperature=0, ignore_eos=True, max_tokens=1, detokenize=False
        )
        with (
            patch.object(hc.GatedResidual, "_mix_normalized", save_mix),
            patch.object(hc, "hc_silu", save_silu),
        ):
            replies = llm.generate(prompts, params, use_tqdm=False)
        assert (
            len(replies) == requests and layers == 81 and pitches == [272] * 80 + [256]
        )
        temp = folder / path.name
        persist(temp, data, pitches)
        temp.replace(path)
        print(
            m, "separate", layers, sum(t.numel() * 2 for t in data.values()), flush=True
        )


def smoke():
    with TemporaryDirectory(prefix="capture_smoke_") as tmp:
        folder = Path(tmp)
        data = mapped(folder, 1)
        for t in data.values():
            t.normal_()
        persist(folder / "check.safetensors", data, [272] * 80 + [256])


if __name__ == "__main__":
    import capture_hc as source

    with torch.inference_mode(), patch.object(source, "capture", capture):
        torch.set_num_threads(4)
        smoke()
        source.main((1856, 2048))
