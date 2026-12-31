"""Check the installed AMD Inkling projection paths with metadata-only tensors."""

import csv
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.distributed import parallel_state
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.models.inkling.amd import attention as original_attention
from vllm.models.inkling.amd import mlp, moe
from vllm.models.inkling2.amd import attention, model, sconv
from vllm.models.inkling2.configs import Inkling2ModelConfig

HERE = Path(__file__).resolve().parent


def run(config, tp):
    seen = Counter()

    def project(x, w, bias=None):
        assert x.ndim == w.ndim == 2 and x.shape[1] == w.shape[1]
        assert x.dtype == w.dtype == torch.bfloat16 and bias is None
        seen[x.shape[1], w.shape[0]] += 1
        return x.new_empty((len(x), w.shape[0]))

    def tap(x, w, dtype):
        assert dtype == x.dtype
        return project(x, w)

    context = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto"),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    with ExitStack() as stack, torch.device("meta"), torch.inference_mode():
        stack.enter_context(
            patch.object(
                parallel_state, "_TP", SimpleNamespace(world_size=tp, rank_in_group=0)
            )
        )
        stack.enter_context(
            patch.object(attention, "get_current_vllm_config", return_value=context)
        )
        stack.enter_context(
            patch.object(attention, "max_decode_query_len", return_value=1)
        )
        stack.enter_context(
            patch.object(attention, "max_split_query_len", return_value=16)
        )
        stack.enter_context(
            patch.object(attention.Inkling2Attention, "_attention", return_value=None)
        )
        stack.enter_context(patch.object(sconv, "linear_k_groups", tap))
        stack.enter_context(patch.object(torch.nn.functional, "linear", project))
        layers = {}
        for local in (True, False):
            attn = attention.Inkling2Attention(
                config, local, None, "local" if local else "global"
            )
            layers[local] = SimpleNamespace(is_local=local, attn=attn)
        positions = torch.arange(4)
        visits = []
        for i in range(config.num_hidden_layers):
            for p, t in enumerate(config.layer_visit_ids(i)):
                visits.append((t, i, p))
        assert sorted(t for t, _, _ in visits) == list(range(config.num_layer_visits))
        for _, i, p in sorted(visits):
            local = i in config.local_layer_ids
            # The loop's additional visits supply three distinct streams.
            count = 1 if local and p == 0 else 3
            xs = [torch.empty(4, config.hidden_size) for j in range(count)]
            y = model.Inkling2DecoderLayer.attention(
                layers[local], positions, xs, None, pass_idx=p
            )
            assert y.shape == xs[0].shape
    return seen


def original(config, tp):
    """Exercise the older AMD layer constructors and inspect allocated weight views."""
    c = SimpleNamespace(
        **config, rms_norm_eps=1e-6, log_scaling_n_floor=8192, log_scaling_alpha=0.1
    )
    ctx = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto", block_size=16),
        model_config=SimpleNamespace(dtype=torch.bfloat16, max_model_len=8192),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=8192),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    with ExitStack() as stack, torch.device("meta"), torch.inference_mode():
        stack.enter_context(
            patch.object(
                parallel_state, "_TP", SimpleNamespace(world_size=tp, rank_in_group=0)
            )
        )
        stack.enter_context(
            patch.object(
                original_attention, "get_current_vllm_config", return_value=ctx
            )
        )
        stack.enter_context(
            patch.object(original_attention, "register_fa4_warmup", return_value=None)
        )
        actual = {}
        for local in (True, False):
            a = original_attention.InklingAttention(
                c,
                num_heads=c.num_attention_heads,
                num_kv_heads=c.swa_num_key_value_heads
                if local
                else c.num_key_value_heads,
                head_dim=c.head_dim,
                rel_extent=c.rel_extent,
                local_extent=c.sliding_window_size,
                is_local=local,
                prefix="local" if local else "full",
                conv_owner=None,
            )
            actual["local_qkvr" if local else "full_qkvr"] = a.qkvr.weight
            actual["attn_out"] = a.wo_ud.weight
        dense = mlp.InklingDenseMLP(c.hidden_size, c.dense_intermediate_size)
        actual["dense_gate_up"] = dense.gate_up_proj.weight
        actual["dense_down"] = dense.down_proj.weight
        shared = moe.InklingSinkExperts(
            c.n_shared_experts, c.hidden_size, c.intermediate_size
        )
        actual["sink_gate_up"] = shared.w13_weight.flatten(0, 1)
        actual["sink_down"] = shared.w2_weight
        actual["router"] = moe.InklingGate(
            c.hidden_size,
            c.n_routed_experts,
            c.n_shared_experts,
            c.num_experts_per_tok,
            1.0,
        ).weight
        return {role: (int(w.shape[1]), int(w.shape[0])) for role, w in actual.items()}


def main():
    torch.set_default_dtype(torch.bfloat16)
    print(attention.__file__)
    sources = json.loads((HERE / "inkling_sources.json").read_text())
    with (HERE / "inkling.csv").open() as f:
        table = list(csv.DictReader(f))
    for name in ("Inkling-2-Mini", "Inkling-2-Small", "Inkling-Small", "Inkling"):
        cfg = sources[name]["config"]
        for tp in (1, 2):
            rows = [
                r
                for r in table
                if r["model"] == name
                and int(r["tp"]) == tp
                and r["scope"] in ("target", "special", "protect")
                and r["role"] != "lm_head"
            ]
            if name.startswith("Inkling-2-"):
                config = Inkling2ModelConfig(**cfg)
                result = run(config, tp)
                want = Counter()
                for row in rows:
                    if row["scope"] != "protect":
                        want[int(row["k"]), int(row["n"])] += int(row["calls"])
            else:
                result = original(cfg, tp)
                want = {row["role"]: (int(row["k"]), int(row["n"])) for row in rows}
            assert result == want, (result, want)
            (head,) = [
                r
                for r in table
                if r["model"] == name and int(r["tp"]) == tp and r["role"] == "lm_head"
            ]
            with (
                patch.object(
                    parallel_state,
                    "_TP",
                    SimpleNamespace(world_size=tp, rank_in_group=0),
                ),
                torch.device("meta"),
            ):
                weight = ParallelLMHead(cfg["vocab_size"], cfg["hidden_size"]).weight
                assert weight.shape == (int(head["n"]), int(head["k"]))
            print(name, tp, "OK", dict(result))


if __name__ == "__main__":
    main()
