"""Collect the actual four-stream inputs before the Qwen4 HC up projection.

Run in process with no selector and forced eager execution. No captures leave
the lab. Save a small weight sample for verifying layer order at replay time.
"""

import argparse, json, os
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from vllm import LLM, SamplingParams
from vllm.models.qwen4_exp.amd import hyperconnection as hc

DEFAULT = (*range(1, 9), 16, 24, 32, 40, 48, 56, 64, 128, 256, 512)
ROOT = Path(__file__).resolve().parent / "runs" / "hc_inputs"


def capture(llm, m):
    mix = hc.GatedResidual._mix_normalized
    silu = hc.hc_silu
    small = hc.hc_silu_up_mix
    records = []
    activations = []

    def save_silu(t, hc_count):
        if t.size(0) == m:
            assert hc_count == 4
            activations.append(("separate", t.stride(0), t.cpu()))
        return silu(t, hc_count)

    def save_small(x, t, b):
        if t.size(0) == m:
            activations.append(("fused", t.stride(0), t.cpu()))
        return small(x, t, b)

    def save_mix(layer, hidden, x):
        out = mix(layer, hidden, x)
        if x.size(0) == m:
            b = layer.input_mix_weight_up.weight
            assert b.shape == (8192, 256) and b.is_contiguous() and x.is_contiguous()
            assert len(activations) == len(records) + 1
            idx = torch.arange(96, device=b.device)
            samples = b[(idx * 73 + 257) % 8192, (idx * 79 + 5) % 256].cpu()
            records.append((x.cpu(), samples, out[1].cpu()))
        return out

    assert llm.reset_prefix_cache()
    b, n = (m, 32) if m <= 8 else (1, m)
    prompts = [
        dict(prompt_token_ids=[(7139 + i * 197 + s * 7) % 18000 + 32 for s in range(n)])
        for i in range(b)
    ]
    params = SamplingParams(
        temperature=0, ignore_eos=True, max_tokens=2 if m <= 8 else 1, detokenize=False
    )
    with (
        patch.object(hc.GatedResidual, "_mix_normalized", save_mix),
        patch.object(hc, "hc_silu", save_silu),
        patch.object(hc, "hc_silu_up_mix", save_small),
    ):
        replies = llm.generate(prompts, params, use_tqdm=False)
    assert len(replies) == b
    assert len(activations) == len(records) == 81, (m, len(activations), len(records))
    active, pitches, low = zip(*activations)
    assert set(active) == ({"fused"} if m in (1, 2, 4) else {"separate"})
    assert pitches == (272,) * 80 + (256,), pitches
    x, samples, y = zip(*records)
    data = dict(
        x=torch.stack(x),
        a=torch.stack(low),
        samples=torch.stack(samples),
        y=torch.stack(y),
    )
    for name, t in data.items():
        assert t.dtype == torch.bfloat16 and torch.isfinite(t).all(), (m, name)
    path = ROOT / f"{m}.safetensors"
    temp = path.with_suffix(".tmp")
    save_file(
        data,
        str(temp),
        metadata={"baseline": active[0], "pitches": json.dumps(pitches)},
    )
    temp.replace(path)
    print(
        m,
        active[0],
        len(records),
        sum(t.numel() * 2 for t in data.values()),
        flush=True,
    )


def main(rows):
    ROOT.mkdir(parents=True, exist_ok=True)
    todo = [m for m in rows if not (ROOT / f"{m}.safetensors").is_file()]
    if not todo:
        return
    llm = LLM(
        model=os.environ["MODEL_PATH"],
        trust_remote_code=True,
        language_model_only=True,
        dtype="bfloat16",
        quantization="modelopt",
        moe_backend="flydsl",
        max_num_seqs=8,
        max_model_len=24576,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        kv_cache_dtype="octave_k3v3_compact",
        kv_cache_memory_bytes=4 << 30,
        gpu_memory_utilization=0.95,
        seed=42,
        enforce_eager=True,
    )
    try:
        for m in todo:
            capture(llm, m)
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--ms", type=lambda t: tuple(map(int, t.split(","))), default=DEFAULT
    )
    with torch.inference_mode():
        torch.set_num_threads(4)
        main(ap.parse_args().ms)
