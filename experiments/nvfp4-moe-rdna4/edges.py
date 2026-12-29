"""Stress routing, graph replay, reusable scratch and the host selector."""

import argparse
from pathlib import Path

import torch
from common import MOE, SHAPES, append, capture, device, digest, error, lesson

CASES = {
    3: [(3, 128, 4, 64, 1), (11, 192, 12, 128, 7)],
    4: [(11, 128, 32, 192, 3), (17, 64, 4, 128, 2)],
    5: [
        (3, 64, 4, 128, 1),
        (5, 192, 11, 320, 7),
        (3, 512, 32, 256, 32),
        (9, 576, 13, 704, 10),
    ],
    6: [(31, 64, 7, 128, 5), (128, 192, 21, 320, 8), (129, 256, 7, 192, 8)],
    7: [(165, 128, 9, 64, 7), (255, 192, 21, 320, 8), (8193, 64, 4, 64, 2)],
    8: [
        (1, 128, 32, 64, 32),
        (3, 192, 1024, 128, 2),
        (32, 64, 1023, 192, 32),
        (513, 64, 5, 128, 2),
    ],
}


def expect_error(fn):
    try:
        fn()
    except (TypeError, ValueError, RuntimeError) as exc:
        return type(exc).__name__
    raise AssertionError("Malformed input accepted")


def lookup(mod):
    checks = 0
    for model, (h, i, e, top) in SHAPES.items():
        for size in range(1, 8194):
            lower = min(8192, 1 << (size.bit_length() - 1))
            bucket = min(8192, 2 * lower) if size * size >= 2 * lower * lower else lower
            name = f"{model}-m{bucket}"
            assert mod.select_config(size, h, e, i, top) == name
            checks += 1
    assert mod.select_config(0, 192, 3, 64, 2) == "generic"
    expect_error(lambda: mod.select_config(1, 63, 3, 64, 2))
    expect_error(lambda: mod.select_config(1, 64, 3, 65, 2))
    expect_error(lambda: mod.select_config(-1, 64, 3, 64, 2))
    expect_error(lambda: mod.select_config(1, 64, 3, 64, 33))
    expect_error(lambda: mod.select_config(1, 64, 1025, 64, 1))
    expect_error(lambda: mod.select_config(1, 8192, 1024, 8192, 1))
    expect_error(lambda: mod.select_config(10**8, 64, 3, 64, 1))
    return checks


def api(mod, level):
    args = mod.make_inputs(3, 128, 7, 64, 2)
    x, *_ = args
    zero = mod.make_inputs(0, 128, 7, 64, 2)
    assert mod.moe_nvfp4(*zero).shape == zero[0].shape

    def call(**kw):
        return mod.moe_nvfp4(*args, **kw)

    # Contiguity alone does not guarantee a vector-aligned base. Also test
    # overlap between two different pointers into one aligned allocation.
    slab = x.new_empty(x.numel() + 8)
    offset = slab[1 : 1 + x.numel()].view_as(x)
    left = slab[: x.numel()].view_as(x)
    right = slab[8:].view_as(x)
    assert offset.is_contiguous() and offset.data_ptr() % 16 == 2
    assert left.data_ptr() != right.data_ptr() and right.data_ptr() % 16 == 0
    checks = {
        "in_place": expect_error(lambda: call(out=x)),
        "partial_overlap": expect_error(
            lambda: mod.moe_nvfp4(left, *args[1:], out=right)
        ),
        "misaligned_input": expect_error(lambda: mod.moe_nvfp4(offset, *args[1:])),
        "misaligned_output": expect_error(lambda: call(out=offset)),
        "misaligned_scratch": expect_error(
            lambda: call(workspace={"mid": offset.view(6, 64)})
        ),
        "strided": expect_error(lambda: call(out=torch.empty_like(x.T.contiguous()).T)),
        "wrong_dtype": expect_error(lambda: call(out=x.float())),
        "activation": expect_error(lambda: call(activation="relu")),
        "cap": expect_error(lambda: call(activation=("situ", 0, 1))),
        "workspace": expect_error(lambda: call(workspace=[])),
        "scratch_alias": expect_error(lambda: call(workspace={"mid": x.view(6, 64)})),
        "invalid_indices": expect_error(
            lambda: mod.moe_nvfp4(*args[:-1], args[-1].long())
        ),
    }
    with torch.inference_mode(False), torch.enable_grad():
        tracked = x.clone().requires_grad_(True)
        checks["autograd"] = expect_error(lambda: mod.moe_nvfp4(tracked, *args[1:]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        checks["autocast"] = expect_error(call)
    if level == 8:
        checks.update(
            geometry=expect_error(lambda: call(config="Qwen4-m1")),
            missing=expect_error(lambda: call(config="unknown")),
        )
    return checks


def poison(workspace):
    for buf in workspace.values():
        buf.view(torch.uint8).fill_(255)


def stress(mod, shape, activation):
    m, h, e, i, top = shape
    args = list(mod.make_inputs(m, h, e, i, min(top, e)))
    if top > e:
        args[-1] = args[-1][:, :1].expand(m, top).clone()
        args[-2] = torch.full((m, top), 1 / top, device="cuda")
    x, ids, weights = args[0], args[-1], args[-2]
    ids[:, 0] = e - 1
    if top > 1:
        ids[:, 1] = e - 1
        weights[::2, 1] *= -1
    if top > 2:
        ids[::2, 2] = -17
    if m > 1:
        ids[-1] = e + 1
    if m > 2:
        x[0].zero_()
    # Pass real FP8 scale tensors at the public boundary.
    args[3] = args[3].view(torch.float8_e4m3fn)
    args[4] = args[4].view(torch.float8_e4m3fn)
    storage = {
        k: torch.empty(dims, device=x.device, dtype=dt)
        for k, dims, dt in mod._workspace_spec(shape)
    }
    out = torch.empty_like(x)

    def run():
        return mod.moe_nvfp4(*args, activation=activation, out=out, workspace=storage)

    poison(storage)
    assert run() is out
    checks = {"eager": error(out, mod.reference(*args, activation=activation))}
    graph = capture(run)
    for label in ("duplicate", "one_expert", "all_invalid", "last_expert"):
        if label == "one_expert":
            ids.zero_()
            x.neg_()
        if label == "all_invalid":
            ids.fill_(e)
            ids[::2] = -1
        if label == "last_expert":
            ids.fill_(e - 1)
            x.mul_(0.25)
        poison(storage)
        out.fill_(float("nan"))
        graph.replay()
        if label == "all_invalid":
            assert torch.count_nonzero(out) == 0
            checks[label] = True
        else:
            checks[label] = error(out, mod.reference(*args, activation=activation))
    return checks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--lessons", type=Path, default=MOE)
    parser.add_argument("--levels", nargs="+", type=int, default=list(CASES))
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError("Choose a fresh result file")
    mods = {
        index: lesson(MOE if index < 5 else args.lessons, index)
        for index in args.levels
    }
    append(
        args.out,
        {
            "device": device(),
            "source": digest(__file__),
            "modules": {
                str(index): digest(mod.__file__) for index, mod in mods.items()
            },
        },
    )
    for index, mod in mods.items():
        record = {"index": index, "api": api(mod, index)}
        if index == 8:
            record["lookups"] = lookup(mod)
        append(args.out, record)
        for pos, shape in enumerate(CASES[index]):
            act = ("silu", "gelu_tanh", ("situ", 7.0, None), ("situ", 7.0, 7.0))[
                pos % 4
            ]
            result = stress(mod, shape, act)
            append(
                args.out,
                {"index": index, "shape": shape, "activation": act, "checks": result},
            )
            print(index, shape, act, "pass", flush=True)


if __name__ == "__main__":
    main()
