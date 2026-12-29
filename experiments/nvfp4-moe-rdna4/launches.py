"""Exercise the standalone dispatch and argument binding without a GPU."""

import inspect
from contextlib import ExitStack, nullcontext
from unittest.mock import Mock, patch

import torch
from common import ACT, SHAPES


def empty(*shape, dtype=torch.int32):
    return torch.empty(*shape, device="meta", dtype=dtype)


def inputs(m, h, e, i, top):
    return (
        empty(m, h, dtype=torch.bfloat16),
        empty(e, 2 * i, h // 2, dtype=torch.uint8),
        empty(e, h, i // 2, dtype=torch.uint8),
        empty(e, 2 * i, h // 16, dtype=torch.uint8),
        empty(e, h, i // 16, dtype=torch.uint8),
        empty(e, dtype=torch.float32),
        empty(e, dtype=torch.float32),
        empty(m, top, dtype=torch.float32),
        empty(m, top),
    )


def describe(value):
    if isinstance(value, torch.Tensor):
        assert value.is_meta
        return value.shape, value.stride(), value.storage_offset(), value.dtype
    return value


def verify(selector, traces=None):
    """Trace the launchers and compare automatic dispatch with explicit pins."""
    calls = []
    stages = []
    tokens = None

    def capture(name, launcher):
        signature = inspect.signature(launcher.func)

        def bind(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            if traces is not None:
                stage = name.removeprefix("_launch_").removesuffix("_impl")
                if stage == "schedule":
                    # The parallel scheduler clears the counts before
                    # launching the histogram, scan and scatter.
                    stages.extend(("clear", "bucket", "index", "order"))
                else:
                    if "ACT" in bound.arguments:
                        prefix = (
                            "down"
                            if bound.arguments["ACT"] == selector.DOWN
                            else "gate"
                        )
                        stage = f"{prefix}_{stage}"
                    elif stage in ("batch", "encode", "quantize"):
                        stage = ("token_" if args[0] is tokens else "route_") + stage
                    elif stage in ("front", "armed") and bound.arguments["MERGE"]:
                        stage += "_token"
                    stages.append(stage)
            calls.append((name, tuple(map(describe, bound.arguments.values()))))

        return bind

    def run(*args, **kwargs):
        nonlocal tokens
        tokens = args[0]
        calls.clear()
        stages.clear()
        out = torch.empty_like(args[0])
        result = selector.moe_nvfp4(*args, out=out, **kwargs)
        assert result is out and bool(calls) == bool(out.shape[0])
        return tuple(calls)

    tested = 0
    sizes = {1 << j for j in range(14)}
    sizes.update((0, 3, 7, 22, 23, 33, 63, 129, 255, 1025, 2049, 8193))
    # These tensors have shapes and strides only. The GPU edge tests cover
    # actual storage addresses, overlap, stream dependencies and numerical data.
    with ExitStack() as stack:
        for name, launcher in tuple(vars(selector).items()):
            if name.startswith("_launch_"):
                stack.enter_context(
                    patch.object(selector, name, capture(name, launcher))
                )
        for name in ("check_storage", "check_buffer"):
            stack.enter_context(patch.object(selector, name, lambda *args: None))
        stack.enter_context(patch.object(selector.fx, "Stream", return_value=None))
        stack.enter_context(patch("torch.cuda.current_stream", return_value=Mock()))
        stack.enter_context(patch("torch.cuda.Stream", return_value=Mock()))
        stack.enter_context(patch("torch.cuda.device", return_value=nullcontext()))
        for model, (h, i, e, top) in SHAPES.items():
            act = ACT.get(model, "silu")
            labels = [f"{model}-m{1 << j}" for j in range(14)]
            for m in sorted(sizes):
                shape = (m, h, e, i, top)
                args = inputs(*shape)
                auto = run(*args, activation=act)
                chosen = selector.select_config(*shape)
                assert chosen in labels
                if traces is not None and chosen == f"{model}-m{m}":
                    traces[chosen] = list(stages)
                for label in [*labels, "generic"]:
                    pinned = run(*args, activation=act, config=label)
                    if label == chosen:
                        assert auto == pinned, (model, m, label)
                    tested += 1
    assert not torch.cuda.is_initialized()
    return tested
