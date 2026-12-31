"""Get PLE_KV and final HC inputs under the same BF16 attention as the layer stack."""

from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from vllm import SamplingParams

import capture_bf16 as source
import ordered

from .grid import SIZES

EXTRA = (120, 154)


class Recorder(ordered.Recorder):
    def __call__(self, x, w, bias=None):
        if self.rows and x.ndim == w.ndim == 2 and len(x) in self.rows:
            shape = len(w), x.size(1), w.stride(0)
            if shape in (SIZES[120], SIZES[154]):
                return super().__call__(x, w, bias)
        return self.impl(x, w, bias)


def record(model, tap, root, m, counts):
    tap.calls.clear()
    counts.clear()
    assert model.reset_prefix_cache()
    b, n = (m, 32) if m <= 8 else (1, m)
    prompts = [
        {"prompt_token_ids": [(7139 + i * 197 + s * 7) % 18000 + 32 for s in range(n)]}
        for i in range(b)
    ]
    params = SamplingParams(
        temperature=0, ignore_eos=True, max_tokens=2 if m <= 8 else 1, detokenize=False
    )
    tap.rows = {m}
    try:
        answers = model.generate(prompts, params, use_tqdm=False)
    finally:
        tap.rows.clear()
    assert len(answers) == b and counts[m] == 10
    calls = tap.calls[m]
    assert len(calls) == 2, [c.shape for c in calls]
    data = {}
    for sid in EXTRA:
        (call,) = [s for s in calls if s.shape[1:] == SIZES[sid]]
        n, k, stride = call.shape[1:]
        previous = (
            Path(ordered.__file__).parent
            / "runs/captured"
            / f"{n}-{k}-{stride}.safetensors"
        )
        assert torch.equal(call.w.cpu(), load_file(str(previous))["weight"])
        x = call.x.cpu()
        assert (
            x.shape == (m, k) and x.dtype == torch.bfloat16 and torch.isfinite(x).all()
        )
        data[str(sid)] = x
    folder = root / "extra"
    folder.mkdir(exist_ok=True)
    path = folder / f"{m}.safetensors"
    save_file(data, str(path))
    return {
        "m": m,
        "observed": {"projections": len(calls)},
        "sha256": {"extra": source.file_digest(path)},
        "qsa_bf16": dict(counts),
        "collector": source.file_digest(Path(__file__)),
    }


if __name__ == "__main__":
    with (
        patch.object(source, "Recorder", Recorder),
        patch.object(source, "record", record),
    ):
        source.main()
