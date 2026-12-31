"""Record one set of 40 shared-expert inputs and check the data dependencies."""

import argparse
import json
import os
import torch
from safetensors.torch import save_file
from vllm import LLM
from integration import _override
from ordered import Recorder, capture, describe
from common import RUNS
from shared_mlp.bench import ordinary


def collect(dense, m):
    group = [
        r
        for r in dense
        if r.shape[1:] in ((1024, 2048, 2112), (1, 2048, 2112), (2048, 512, 512))
    ]
    assert len(group) == 120
    xs = []
    hs = []
    tags = []
    streams = []
    for j in range(40):
        a, b, c = group[j * 3 : j * 3 + 3]
        assert len(a.w) == 1024 and len(b.w) == 2048 and len(c.w) == 1
        assert a.ptr == c.ptr and torch.equal(a.x, c.x)
        assert a.stream == b.stream == c.stream
        h, _ = ordinary(a.x, a.w, c.w)
        assert torch.equal(h, b.x), (m, j, (h != b.x).sum())
        xs.append(a.x)
        hs.append(b.x)
        tags.append(torch.stack([a.w[173, 119], a.w[721, 192], c.w[0, 7], b.w[89, 12]]))
        streams.append(a.stream)
    return dict(
        x=torch.stack(xs).cpu(),
        hidden=torch.stack(hs).cpu(),
        check=torch.stack(tags).cpu(),
    ), len(set(streams))


class ExpertRecorder(Recorder):
    """Keep only shared projections so a long prefill fits in UMA memory."""

    def __call__(self, x, w, bias=None):
        if x.ndim == w.ndim == 2 and (len(w), x.size(1), w.stride(0)) in (
            (1024, 2048, 2112),
            (1, 2048, 2112),
            (2048, 512, 512),
        ):
            return super().__call__(x, w, bias)
        return self.impl(x, w, bias)


def main(prefill=None):
    folder = RUNS / ("wide" if prefill else "shared") / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    tap = ExpertRecorder() if prefill else Recorder()
    lib = _override(tap)
    assert lib is not None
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
    with (folder / "results.jsonl").open("x") as f:
        for m in prefill or range(1, 9):
            if prefill:
                calls = capture(llm, tap, 1, m, 179997)
                dense = calls[m]
                assert len(dense) == 120
            else:
                calls = capture(llm, tap, m, 32 * m, 634171)
                _, dense, _ = describe(calls[m], m)
            observations, streams = collect(dense, m)
            save_file(observations, str(folder / f"{m}.safetensors"))
            row = dict(
                m=m,
                projections=len(dense),
                layers=len(observations["x"]),
                streams=streams,
            )
            print(json.dumps(row), file=f, flush=True)
            print(row, flush=True)
            del calls, dense, observations
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prefill", type=int, nargs="+")
    args = p.parse_args()
    with torch.inference_mode():
        main(args.prefill)
