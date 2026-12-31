"""Collect a small local sample of real BF16 operands for numerical regression.

Runs a deterministic synthetic prompt through the existing Qwen4 Octave control.
This run is for validation only. The saved inputs never leave the local machine.
"""

import os, json, torch, collections
from pathlib import Path
import vllm
from vllm import LLM, SamplingParams
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from safetensors.torch import save_file

root = Path(__file__).resolve().parent / "runs" / "captured"
root.mkdir(exist_ok=True)
print(vllm.__file__)
assert "norm_tree" in vllm.__file__
active = False
counts = collections.Counter()
xs = {}
ws = {}
seen = {}


def trace(x, w, bias=None):
    if active and x.ndim == 2 and x.dtype == w.dtype == torch.bfloat16:
        n, k = w.shape
        sig = f"{n}-{k}-{w.stride(0)}"
        m = x.size(0)
        counts[f"{m}/{sig}/{bias is not None}/{x.stride(0)}/{x.stride(1)}"] += 1
        if sig not in ws:
            ws[sig] = w.detach()
        if ws[sig].data_ptr() == w.data_ptr() and m <= 512:
            input_sig = f"{m}-{sig}"
            if input_sig not in xs:
                xs[input_sig] = x.detach().clone()
    return rocm_unquantized_gemm_impl(x, w, bias)


@torch.inference_mode()
def main():
    global active
    lib = torch.library.Library("vllm", "IMPL")
    lib.impl("rocm_unquantized_gemm", trace, "CUDA")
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
        disable_log_stats=False,
    )
    for b in [1, 2, 4, 8, 3, 5, 6, 7]:
        llm.reset_prefix_cache()
        prompts = [
            dict(
                prompt_token_ids=[
                    (101 + i * 197 + r * 7) % 18000 + 32
                    for r in range(512 if b == 1 else 32)
                ]
            )
            for i in range(b)
        ]
        active = True
        llm.generate(
            prompts,
            SamplingParams(
                temperature=0, ignore_eos=True, max_tokens=2, detokenize=False
            ),
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        active = False
        print("counts", b, dict(counts))
        seen[b] = dict(counts)
        counts.clear()
        (root / "counts.json").write_text(json.dumps(seen, indent=2))
    print("inputs", list(xs), list(ws))
    save_file(
        {key: x.contiguous().cpu() for key, x in xs.items()},
        str(root / "inputs.safetensors"),
    )
    for sig, w in ws.items():
        save_file({"weight": w.contiguous().cpu()}, str(root / (sig + ".safetensors")))


if __name__ == "__main__":
    main()
