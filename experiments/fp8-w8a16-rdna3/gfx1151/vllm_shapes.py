"""Check dense W8A16 projection counts on vLLM's TP=1 model definitions."""

import argparse
import copy
import json
import tempfile
from collections import Counter
from pathlib import Path

from fetch import MODELS
from workload import digest

FLY = "Rdna3FlydslW8A16Fp8LinearKernel"
TORCH = "TorchW8A16Fp8LinearKernel"


def integration_sources():
    """Identify the actual installed vLLM selector and ROCm implementation."""
    import vllm

    linear = Path(vllm.__file__).parent / "model_executor/kernels/linear"
    return {
        "registry": digest(linear / "__init__.py"),
        "bridge": digest(linear / "fp8/rdna3_flydsl.py"),
        "torch": digest(linear / "fp8/pytorch.py"),
        "overrides": digest(Path(__file__)),
    }


def projection(layer):
    # ModelOpt stores its kernel on the quantization method. Compressed
    # tensors stores it on the selected scheme.
    kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    if kernel is None:
        kernel = getattr(getattr(layer, "scheme", None), "linear_kernel", None)
    return kernel


def weight_only(config):
    """Opt in to BF16 activations for the FP8 layers in the pinned QAD."""
    # vLLM probes this callable with a dummy model type.
    if not hasattr(config, "quantization_config"):
        return config
    recipes = config.quantization_config["quantized_layers"]
    assert Counter(x["quant_algo"] for x in recipes.values()) == {
        "FP8": 94,
        "NVFP4": 307,
    }
    for spec in recipes.values():
        if spec["quant_algo"] == "FP8":
            spec["quant_algo"] = "W8A16_FP8"
    return config


def dense_only(config):
    """Keep dynamic FP8 for routed experts when testing dense W8A16."""
    if not hasattr(config, "quantization_config"):
        return config
    qc = config.quantization_config
    assert qc["quant_method"] == "compressed-tensors"
    groups = qc["config_groups"]
    assert len(groups) == 1
    linear = next(iter(groups.values()))
    assert linear["targets"] == ["Linear"]
    assert linear["weights"]["strategy"] == "channel"
    assert linear["input_activations"]["dynamic"]
    if getattr(config, "model_type", None) == "gemma4" and getattr(
        config.text_config, "num_experts", 0
    ):
        groups["dynamic_experts"] = copy.deepcopy(linear)
        groups["dynamic_experts"]["targets"] = ["RoutedExperts"]
    linear["input_activations"] = None
    return config


def inspect_layers(model):
    kinds = Counter()
    shapes = Counter()
    size = 0
    for layer in model.modules():
        kernel = projection(layer)
        if kernel is None:
            continue
        name = type(kernel).__name__
        kinds[name] += 1
        if name in (FLY, TORCH):
            n, k = kernel.config.weight_shape
            shapes[f"{n}x{k}"] += 1
            size += layer.weight.nbytes
    return {"kernels": dict(kinds), "shapes": dict(shapes), "weight_bytes": size}


def expected_shapes(key):
    return {
        f"{case['n']}x{case['k']}": case["layers"]
        for case in MODELS[key]["cases"].values()
    }


def metadata(key):
    """Construct modules on the meta device without loading model weights."""
    import torch
    from huggingface_hub import snapshot_download
    from vllm.config import (
        CacheConfig,
        ModelConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.workspace import init_workspace_manager

    meta = MODELS[key]
    root = snapshot_download(
        meta["model"],
        revision=meta["rev"],
        allow_patterns=["*.json", "*.model", "*.jinja", "*.txt"],
    )
    model_config = ModelConfig(
        model=root,
        language_model_only=True,
        dtype="bfloat16",
        max_model_len=512,
        enforce_eager=True,
        hf_overrides=dense_only,
    )
    conf = VllmConfig(
        model_config=model_config,
        parallel_config=ParallelConfig(distributed_executor_backend="mp"),
        cache_config=CacheConfig(block_size=16),
    )
    device = torch.device("cuda", 0)
    torch.accelerator.set_device_index(device)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            with set_current_vllm_config(conf):
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    local_rank=0,
                    distributed_init_method=f"file://{tmp}/dist_store",
                    backend="nccl",
                )
                ensure_model_parallel_initialized(1, 1)
                init_workspace_manager(device)
                with set_default_torch_dtype(torch.bfloat16), torch.device("meta"):
                    model = initialize_model(conf)
            layers = inspect_layers(model)
            expected = expected_shapes(key)
            assert layers["shapes"] == expected, (layers, expected)
            assert layers["kernels"].get(FLY) == sum(expected.values()), layers
            assert layers["weight_bytes"] == sum(
                c["n"] * c["k"] * c["layers"] for c in meta["cases"].values()
            )
            return dict(
                model=meta["model"], revision=meta["rev"], device="meta", **layers
            )
        finally:
            cleanup_dist_env_and_memory()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=["q35", "gran", "g26", "g31"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = metadata(args.key)
    print(result)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
