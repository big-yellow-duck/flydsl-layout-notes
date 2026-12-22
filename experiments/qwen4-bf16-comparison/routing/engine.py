"""Instrument an in-process, single GPU vLLM engine for Qwen4 text inference.

The live vLLM router, shared expert, attention, residuals and TritonExperts stay
in place. The 40 sequential MoE layers share one pair of BF16 weight buffers.
Local Python hooks are confined to this process. Use env.sh.
"""

import os
import re
from pathlib import Path

import torch
from torch import nn
from vllm import LLM
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.models.qwen4_exp.amd import ple_layer
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

BASE = Path(os.environ["H"])
INT4 = Path(os.environ["J"])


class HostNgram(nn.Module):
    supports_prefetch = False

    def __init__(self, rows, width, **kwargs):
        super().__init__()
        self.org_vocab_size = rows
        self.embedding_dim = width
        self.weight = torch.empty((1, width), device="cpu", dtype=torch.bfloat16)
        print("Staging embeddings:", rows, width, flush=True)
        assert width == 128

    def forward(self, ids):
        return self.store.embeddings(ids)

    def dequantize(self, x, dtype):
        assert x.dtype == dtype
        return x


def bound_startup():
    """Avoid minutes of cache flushing per tiny linear-attention op on UMA."""
    import triton.runtime.autotuner as at
    import triton.testing

    original = at.Autotuner._bench

    def compact(self, *args, **kwargs):
        if "flash_linear_attention" in self.base_fn.__module__:
            self.do_bench = lambda fn, quantiles: triton.testing.do_bench(
                fn, warmup=0.002, rep=0.015, quantiles=quantiles
            )
        return original(self, *args, **kwargs)

    at.Autotuner._bench = compact


class Controller:
    def __init__(self, store):
        self.store = store
        self.calls = []
        self.modules = {}
        self.trace = None
        self.buf = None

    def install(self):
        bound_startup()
        controller = self
        store = self.store
        HostNgram.store = store
        ple_layer.Qwen4ExpPLEDeviceEmbedding = HostNgram
        ple_layer.Qwen4ExpPLEPinnedHostEmbedding = HostNgram
        orig_create = UnquantizedFusedMoEMethod.create_weights

        def create(
            method,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **kwargs,
        ):
            assert (
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
            ) == (256, 2048, 512, torch.bfloat16)
            assert method.unquantized_backend.name == "TRITON"
            if controller.buf is None:
                orig_create(
                    method,
                    layer,
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition,
                    params_dtype,
                    **kwargs,
                )
                controller.buf = (layer.w13_weight.detach(), layer.w2_weight.detach())
                print(
                    "Expert backend",
                    method.unquantized_backend,
                    "storage",
                    layer.w13_weight.shape,
                    layer.w2_weight.shape,
                    flush=True,
                )
            else:
                for name, x in zip(("w13_weight", "w2_weight"), controller.buf):
                    layer.register_parameter(name, nn.Parameter(x, requires_grad=False))
            i = int(re.search(r"layers\.(\d+)\.", layer.layer_name)[1])
            assert i not in controller.modules
            controller.modules[i] = layer
            layer.trace_layer = i

        UnquantizedFusedMoEMethod.create_weights = create
        orig_select = BaseRouter._select_experts

        def select(router, hidden_states, router_logits, *args, **kwargs):
            if controller.trace is not None:
                controller.trace.router(router_logits)
            return orig_select(router, hidden_states, router_logits, *args, **kwargs)

        BaseRouter._select_experts = select
        orig_fwd = RoutedExperts.forward_modular

        def modular(layer, x, topk_weights, topk_ids, *args, **kwargs):
            i = layer.trace_layer
            if controller.trace is not None:
                controller.trace.experts(i, topk_ids, topk_weights)
            if i == 0:
                controller.calls.append([int(x.shape[0]), 0])
            assert controller.calls[-1] == [int(x.shape[0]), i], (
                controller.calls[-1],
                x.shape,
                i,
            )
            controller.calls[-1][1] += 1
            assert layer.w13_weight.data_ptr() == controller.buf[0].data_ptr()
            assert layer.w2_weight.data_ptr() == controller.buf[1].data_ptr()
            store.stage(i, topk_ids, layer.w13_weight, layer.w2_weight)
            return orig_fwd(layer, x, topk_weights, topk_ids, *args, **kwargs)

        RoutedExperts.forward_modular = modular
        orig_prepare = GPUModelRunner.prepare_inputs

        def prepare(worker, *args, **kwargs):
            batch = orig_prepare(worker, *args, **kwargs)
            if controller.trace is not None:
                controller.trace.prepare(batch)

            return batch

        GPUModelRunner.prepare_inputs = prepare

        def load(loader, model, model_config):
            return store.load_model(model)

        DefaultModelLoader.load_weights = load

    def init(self, limit=1536, step=512, seqs=8, cache_mib=1536):
        self.install()
        self.llm = LLM(
            model=str(BASE),
            tokenizer=str(BASE / "tokenizer-compat"),
            skip_tokenizer_init=True,
            language_model_only=True,
            dtype="bfloat16",
            load_format="safetensors",
            enforce_eager=True,
            tensor_parallel_size=1,
            max_model_len=limit,
            max_num_batched_tokens=step,
            max_num_seqs=seqs,
            async_scheduling=False,
            enable_chunked_prefill=True,
            kv_cache_memory_bytes=cache_mib * 1024**2,
            gpu_memory_utilization=0.75,
            enable_prefix_caching=False,
            moe_backend="triton",
            seed=37,
            disable_log_stats=True,
            generation_config="vllm",
        )
        assert sorted(self.modules) == list(range(40))
        print(
            "ENGINE_READY",
            len(self.modules),
            "MoE layers, warmup calls",
            self.calls[-5:],
            "allocated GiB",
            torch.cuda.memory_allocated() / 2**30,
            flush=True,
        )
        return self.llm
