"""Collect fixed inputs for the APU trials with BF16 QSA and KV.

The hooks observe stock vLLM on a synthetic token history. No wall or GPU
timing is collected here. Time each candidate later using isolated graphs.
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from integration import _override
from safetensors.torch import load_file, save_file
from vllm import LLM
from vllm.models.qwen4_exp.amd.ops import qsa

import capture_hc
import capture_shared
import ordered
from real_roles import roles


class Recorder(ordered.Recorder):
    def __init__(self):
        super().__init__()
        self.expert = {(1024, 2048, 2112), (1, 2048, 2112), (2048, 512, 512)}
        self.pairs = {roles[i][:3] for i in (109, 115, 110, 116, 24)}

    def __call__(self, x, w, bias=None):
        if self.rows and x.ndim == w.ndim == 2 and len(x) in self.rows:
            key = len(w), x.size(1), w.stride(0)
            if key in self.expert or (key in self.pairs and len(x) <= 512):
                return super().__call__(x, w, bias)
        return self.impl(x, w, bias)


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(model, tap, root, m, counts):
    tap.calls.clear()
    counts.clear()
    if m <= 512:
        tap.rows = {m}
        try:
            capture_hc.capture(model, m)
        finally:
            tap.rows.clear()
        torch.cuda.synchronize()
        facts, dense, _ = ordered.describe(tap.calls[m], m)
        assert facts["projections"] == 240 and facts["same_values"] == 30
        assert facts["qsa"]["same_values"] == 10
        ordered.save_operands(m, dense)
        payload = load_file(str(root / "stack_inputs" / f"{m}.safetensors"))
        groups = payload["before"].reshape(10, 4, m, 2048)
        samples = payload["samples"]
        assert samples.shape == (120, 96)
        pairs = {
            "gdn": groups[:, :3].reshape(30, m, 2048).contiguous(),
            "qsa": groups[:, 3].contiguous(),
            "samples": samples,
        }
        save_file(pairs, str(root / "pairs" / f"{m}.safetensors"))
        folders = ["hc", "stack_inputs", "pairs", "shared"]
    else:
        # A single long request can cross an SSM prefix-checkpoint boundary
        # and produce smaller GEMMs. Record that control, then try equal
        # shorter requests without changing the cache or scheduler settings.
        attempts = []
        for batch in (1, 2, 4, 8):
            if m % batch:
                continue
            counts.clear()
            calls = ordered.capture(model, tap, batch, m, 179997)
            dense = calls.get(m, [])
            details = {
                "requests": batch,
                "tokens_per_request": m // batch,
                "qsa_bf16": dict(counts),
                "projections": len(dense),
            }
            attempts.append(details)
            print("observed", m, details, flush=True)
            if len(dense) == 120:
                assert counts[m] == 10
                break
            assert not dense
        else:
            raise AssertionError((m, attempts))
        facts = {"projections": len(dense), "attempts": attempts}
        folders = ["shared"]
    data, streams = capture_shared.collect(dense, m)
    assert data["x"].shape == (40, m, 2048) and data["hidden"].shape == (40, m, 512)
    assert all(
        t.dtype == torch.bfloat16 and torch.isfinite(t).all() for t in data.values()
    )
    save_file(data, str(root / "shared" / f"{m}.safetensors"))
    paths = {name: file_digest(root / name / f"{m}.safetensors") for name in folders}
    if m <= 8:
        assert sum(counts.values()) >= 10
    tap.calls.clear()
    return {
        "m": m,
        "sha256": paths,
        "observed": facts,
        "shared_streams": streams,
        "qsa_bf16": dict(counts),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--ms", nargs="+", type=int, default=[*capture_hc.DEFAULT, 1024, 1856, 2048]
    )
    args = p.parse_args()
    assert os.environ["KV_DTYPE"] == "bfloat16"
    assert (
        torch.cuda.get_device_properties(0).gcnArchName.partition(":")[0] == "gfx1151"
    )
    torch.set_num_threads(4)
    root = args.out
    for folder in ("stack_inputs", "hc", "pairs", "shared"):
        (root / folder).mkdir(exist_ok=True, parents=True)
    tap = Recorder()
    lib = _override(tap)
    assert lib is not None
    orig = qsa.qsa_sparse_paged_attention
    counts = Counter()

    def observe(q, k_cache, v_cache, *args, **kwargs):
        assert q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
        counts[len(q)] += 1
        return orig(q, k_cache, v_cache, *args, **kwargs)

    with (
        torch.inference_mode(),
        patch.object(qsa, "qsa_sparse_paged_attention", observe),
        patch.object(capture_hc, "ROOT", root / "hc"),
        patch.object(ordered, "RUNS", root),
        (root / "capture.jsonl").open("x") as out,
    ):
        model = LLM(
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
            kv_cache_dtype="bfloat16",
            kv_cache_memory_bytes=4 << 30,
            gpu_memory_utilization=0.95,
            seed=42,
            enforce_eager=True,
        )
        try:
            cfg = model.llm_engine.vllm_config
            assert (
                cfg.cache_config.cache_dtype == "bfloat16"
                and cfg.model_config.dtype == torch.bfloat16
            )
            meta = {
                "model": Path(os.environ["MODEL_PATH"]).name,
                "kv": cfg.cache_config.cache_dtype,
                "dtype": str(cfg.model_config.dtype),
                "widths": args.ms,
                "source": {
                    Path(path).name: file_digest(Path(path))
                    for path in (
                        __file__,
                        ordered.__file__,
                        capture_hc.__file__,
                        capture_shared.__file__,
                    )
                },
            }
            print(json.dumps(meta), file=out, flush=True)
            for m in args.ms:
                row = record(model, tap, root, m, counts)
                print(json.dumps(row), file=out, flush=True)
                print(
                    "captured",
                    m,
                    row["observed"]["projections"],
                    row["qsa_bf16"],
                    flush=True,
                )
        finally:
            model.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
