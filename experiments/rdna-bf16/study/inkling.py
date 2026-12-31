"""Derive rank-local Inkling shapes for AMD vLLM, using pinned header samples."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAMILIES = {
    "Inkling-2-Mini": "Inkling-2-Mini-Base",
    "Inkling-2-Small": "Inkling-2-Small-MXFP8",
    "Inkling-Small": "Inkling-Small-NVFP4",
    "Inkling": "Inkling-NVFP4",
}


def align8(width):
    return width + (-width) % 8


def validate(spec):
    c = spec["config"]
    h = c["hidden_size"]
    heads = c["num_attention_heads"]
    q = heads * c["head_dim"]
    assert c["swa_num_attention_heads"] == heads and c["swa_head_dim"] == c["head_dim"]
    assert not c["q_bias"] and not c["o_bias"]

    def weight(key, *shape):
        sample = spec["sample"][key]
        assert sample["dtype"] == "BF16" and sample["shape"] == list(shape), (
            key,
            sample,
            shape,
        )
        assert sample["shard"] in spec["checked_headers"]

    weight("attn.wq_du.weight", q, h)
    weight("attn.wr_du.weight", heads * c["d_rel"], h)
    weight("attn.wo_ud.weight", h, q)
    for mode, prefix in [("swa", "swa_"), ("full", "")]:
        kv = c[prefix + "num_key_value_heads"] * c[prefix + "head_dim"]
        for part in "kv":
            weight(f"{mode}attn.w{part}_dv.weight", kv, h)
    weight("head", c["vocab_size"], h)
    weight("mlp.gate.weight", c["n_routed_experts"] + c["n_shared_experts"], h)
    if c["n_shared_experts"] == 0:
        weight("attn.attn_sink_proj.weight", heads, h)
        weight("attn.gate_attn.weight", q, h)
        for side in "kv":
            weight(
                f"attn.{side}_sconv.weight_proj",
                c["num_key_value_heads"] * c["sconv_kernel_size"],
                h,
            )
        if "loop_config" in c:
            rank = c["loop_config"]["gate_rank"]
            weight("controllers.attn.down_weight", rank, 2 * h)
            weight("controllers.attn.gain_weight", h, rank)
        draft = spec["draft"]
        if draft:
            assert draft["hidden_size"] == h
            qi = draft["head_dim"] * draft["num_attention_heads"]
            ki = draft["head_dim"] * draft["num_key_value_heads"]
            weight("draft.self_attn.q_proj.weight", qi, h)
            weight("draft.self_attn.o_proj.weight", h, qi)
            for suffix in ("k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"):
                weight("draft.self_attn." + suffix + ".weight", ki, h)
            for suffix in ("gate", "up"):
                weight(
                    "draft.mlp." + suffix + "_proj.weight",
                    draft["intermediate_size"],
                    h,
                )
            weight("draft.mlp.down_proj.weight", h, draft["intermediate_size"])
    else:
        f = c["intermediate_size"]
        weight("mlp.shared_experts.shared_w13_weight", c["n_shared_experts"], 2 * f, h)
        weight("mlp.shared_experts.shared_w2_weight", c["n_shared_experts"], h, f)
        dense = c["dense_intermediate_size"]
        weight("mlp.w13_dn.weight", 2 * dense, h)
        weight("mlp.w2_md.weight", h, dense)
        weight("draft.input_proj.weight", h, 2 * h)
        weight("draft.transformer_block.mlp.w13_dn.weight", 2 * dense, h)
        weight("draft.transformer_block.mlp.w2_md.weight", h, dense)


def projections(name, spec, tp):
    c = spec["config"]
    h = c["hidden_size"]
    q_heads = c["num_attention_heads"] // tp
    q = q_heads * c["head_dim"]
    r = q_heads * c["d_rel"]
    local_kv = c["swa_num_key_value_heads"] * c["swa_head_dim"] // tp
    kv = c["num_key_value_heads"] * c["head_dim"] // tp
    layers = c["num_hidden_layers"]
    local = len(c["local_layer_ids"])
    full = layers - local
    draft = spec["draft"]
    cases = []

    def add(role, k, n, calls, path, scope="target"):
        cases.append(
            dict(
                model=name,
                tp=tp,
                scope=scope,
                role=role,
                k=k,
                n=n,
                calls=calls,
                path=path,
                logical_mib=round(2 * k * n / 2**20, 5),
            )
        )

    if name.startswith("Inkling-2-"):
        assert local_kv == kv
        repeat = 0
        loop = c.get("loop_config")
        if loop:
            core = range(loop["core_start"], loop["core_end"])
            repeat = len(core) * (loop["num_passes"] - 1)
            full += sum(i not in c["local_layer_ids"] for i in core) * (
                loop["num_passes"] - 1
            )
        query = 2 * q + r + q_heads
        split = layers + repeat - local
        add("merged_qkvr", h, align8(query + 2 * kv), local, "F.linear")
        add("query_side", h, align8(query), split, "F.linear")
        add("key_or_value", h, kv, 2 * split, "F.linear")
        add("attn_out", q, h, layers + repeat, "F.linear")
        add("lm_head", h, c["vocab_size"] // tp, 1, "ParallelLMHead")
        add(
            "kv_dynamic_taps",
            h,
            (c["num_key_value_heads"] // tp) * c["sconv_kernel_size"],
            2 * full,
            "F.linear" if h < 2560 else "linear_k_groups",
            "special",
        )
        add(
            "router",
            h,
            c["n_routed_experts"],
            layers + repeat,
            "fused routing",
            "protect",
        )
        if loop:
            rank = loop["gate_rank"]
            add(
                "controller_down",
                2 * h,
                rank,
                2 * repeat,
                "bmm with batch 3 or 1",
                "protect",
            )
            add(
                "controller_gain_forget",
                rank,
                2 * h,
                2 * repeat,
                "bmm with FP32 output and batch 3 or 1",
                "protect",
            )
        if draft:
            # Separate context and query calls have different row counts.
            dq = draft["head_dim"] * draft["num_attention_heads"] // tp
            dk = draft["head_dim"] * draft["num_key_value_heads"] // tp
            df = draft["intermediate_size"] // tp
            count = draft["num_hidden_layers"]
            for role, k, n in [
                ("qkv", h, dq + 2 * dk),
                ("context_kv", h, 2 * dk),
                ("out", dq, h),
                ("gate_up", h, 2 * df),
                ("down", df, h),
            ]:
                add(role, k, n, count, "F.linear", "DSpark")
    else:
        add("local_qkvr", h, q + r + 2 * local_kv, local, "MergedColumnParallelLinear")
        add("full_qkvr", h, q + r + 2 * kv, full, "MergedColumnParallelLinear")
        add("attn_out", q, h, layers, "RowParallelLinear")
        dense = c["dense_mlp_idx"]
        width = c["dense_intermediate_size"] // tp
        shared = c["n_shared_experts"] * c["intermediate_size"] // tp
        add("dense_gate_up", h, 2 * width, dense, "ColumnParallelLinear")
        add("dense_down", width, h, dense, "RowParallelLinear")
        add("sink_gate_up", h, 2 * shared, layers - dense, "direct matmul")
        add("sink_down", shared, h, layers - dense, "direct matmul")
        add("lm_head", h, c["vocab_size"] // tp, 1, "scaled torch.addmm", "special")
        add(
            "router",
            h,
            align8(c["n_routed_experts"] + c["n_shared_experts"]),
            layers - dense,
            "FP32 gate output",
            "protect",
        )
        add("input_proj", 2 * h, h, 1, "ReplicatedLinear per active depth", "MTP")
    return cases


def extract(shapes):
    pinned = json.loads((HERE / "inkling_sources.json").read_text())
    rows = []
    for name, variant in FAMILIES.items():
        spec = pinned[name]
        validate(spec)
        validate(pinned[variant])
        assert spec["config"] == pinned[variant]["config"]
        assert name == "Inkling-2-Mini" or spec["draft"] == pinned[variant]["draft"]
        for tp in (1, 2):
            for r in projections(name, spec, tp):
                s = shapes.get((r["k"], r["n"]))
                r["gfx1201_shape_id"] = s["id"] if s else ""
                r["variant"] = (
                    variant
                    if r["scope"] != "DSpark" or pinned[variant]["draft"]
                    else ""
                )
                rows.append(r)
    return rows
