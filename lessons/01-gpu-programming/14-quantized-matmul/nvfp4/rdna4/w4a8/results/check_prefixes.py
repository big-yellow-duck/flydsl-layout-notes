"""Compare short Qwen3-4B prefixes with the preceding RDNA 4 selector."""

import sys
from pathlib import Path

import previous.activation as act
import previous.config as prev
import pyarrow.parquet as pq
import torch
from previous.wmma import packed_wmma
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm.model_executor.kernels.linear.nvfp4.base import NvFp4LinearLayerConfig
from vllm.model_executor.kernels.linear.nvfp4.rdna4.config import (
    select_activation as updated,
)
from vllm.model_executor.kernels.linear.nvfp4.rdna4_flydsl import (
    Rdna4FlydslNvFp4LinearKernel,
)
from vllm.model_executor.layers.quantization.online.nvfp4 import _quantize_nvfp4


def control(layer, x):
    x = x.reshape(-1, x.size(-1)).contiguous()
    n = layer.nvfp4_out_features
    m, k = x.shape
    factor = layer.weight_global_scale.reshape(1)
    y = x.new_empty(m, n)
    width, columns = prev.select_activation(m, n, k)
    assert not columns and updated(m, n, k) == (128, 32)
    a, t = act.quantize_or_dot(
        x, layer.weight, layer.weight_scale, factor, y, width, columns
    )
    packed_wmma(
        a, layer.weight, layer.weight_scale, factor, t, y, prev.select_schedule(m, n, k)
    )
    if layer.bias is not None:
        y = y + layer.bias
    return y


path = Path(sys.argv[1])
print("revision", path.name, flush=True)
tokenizer = AutoTokenizer.from_pretrained(path)


def test_tokens():
    t = pq.read_table(Path(sys.argv[2]))
    return tokenizer(
        "\n\n".join(
            q + "\n" + a
            for q, a in zip(
                t["question"][:50].to_pylist(), t["answer"][:50].to_pylist()
            )
        ),
        return_tensors="pt",
    ).input_ids.cuda()


tokens = test_tokens()[:, :4096].reshape(-1, 256)
model = AutoModelForCausalLM.from_pretrained(
    path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
).eval()


class Linear(torch.nn.Module):
    def __init__(self, lin):
        super().__init__()
        w = lin.weight.data
        self.weight, self.weight_scale, self.weight_global_scale = _quantize_nvfp4(
            w, w.abs().max()
        )
        self.bias = lin.bias

    def forward(self, x):
        if self.nvfp4_in_features == 4096 and self.nvfp4_out_features == 2560 and prior:
            return control(self, x).reshape(*x.shape[:-1], -1)
        return self.kernel.apply_weights(
            self, x.reshape(-1, x.shape[-1]), self.bias
        ).reshape(*x.shape[:-1], -1)


with torch.inference_mode():
    linears = [
        (key, lin)
        for key, lin in model.model.named_modules()
        if isinstance(lin, torch.nn.Linear)
    ]
    layers = []
    for name, lin in linears:
        layer = Linear(lin)
        layers.append(layer)
        model.model.set_submodule(name, layer)
    del linears
    print("layers", len(layers), flush=True)
    for layer in layers:
        layer.kernel = Rdna4FlydslNvFp4LinearKernel(
            NvFp4LinearLayerConfig(use_a16=True)
        )
        layer.kernel.process_weights_after_loading(layer)
    hits = sum(
        layer.nvfp4_in_features == 4096 and layer.nvfp4_out_features == 2560
        for layer in layers
    )
    assert hits == 36
    print("hits", hits, flush=True)
    # Each pair changes only the attention output projection schedule.
    for m in (9, 16):
        vals = []
        for prior in [True, False]:
            outputs = []
            for ids in tokens[:, :m].split(1):
                logits = model(ids, use_cache=False).logits[:, :-1].float()
                assert logits.isfinite().all()
                outputs.append(logits)
            vals.append(torch.cat(outputs, 0))
            loss = torch.nn.functional.cross_entropy(
                vals[-1].flatten(0, 1), tokens[:, 1:m].flatten()
            )
            print(m, "prev" if prior else "new", loss.item(), flush=True)
        print(
            "top1",
            m,
            (vals[0].argmax(-1) == vals[1].argmax(-1)).float().mean().item(),
            "relative l2",
            ((vals[1] - vals[0]).norm() / vals[0].norm()).item(),
            flush=True,
        )
