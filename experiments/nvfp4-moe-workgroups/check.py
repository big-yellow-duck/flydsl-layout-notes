"""Replay boundary row counts without recapturing and compare to two references."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from run import capture, metadata, module, sha, source


def misalign(t):
    view = t.new_empty(t.numel() + 1)[1:].view(t.shape)
    return view.copy_(t)


def descriptors(counts, height, tail=0):
    full, short = [], []
    start = 0
    for expert, count in enumerate(counts):
        for j in range(0, count, height):
            size = min(height, count - j)
            (short if size <= tail else full).append([expert, start + j, size])
        start += count
    return full, short


def check_lists(work, ids, experts, schedule):
    flat = ids.flatten()
    valid = torch.where((flat >= 0) & (flat < experts))[0]
    order = work["sorted_ids"][: len(valid)].long()
    assert torch.equal(order.sort().values, valid)
    assert torch.equal(flat[order], flat[valid].sort().values)
    counts = torch.bincount(flat[valid].long(), minlength=experts).tolist()
    if "counts" in work:
        assert work["counts"].tolist() == counts
    if schedule == "LONG":
        main, tails = descriptors(counts, 64, 32)
        height = 128 if flat.numel() <= 128 * experts else 96
        gates, _ = descriptors(counts, height)
        assert work["total"].tolist() == [len(main), len(valid), len(gates), len(tails)]
        assert work["gate_tiles"][: len(gates)].tolist() == gates
        assert work["short_down"][: len(tails)].tolist() == tails
    elif schedule == "MEDIUM":
        main, _ = descriptors(counts, 48)
        assert work["total"].tolist() == [len(main), len(valid)]
    else:
        return
    assert work["tiles"][: len(main)].tolist() == main


def patterns(r, t, e):
    edges = [0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97]
    edges = edges[:e]
    while sum(edges) > r:
        edges.pop()
    slots = [k for k, n in enumerate(edges) for _ in range(n)]
    slots.extend([e - 1] * (r - len(slots)))
    # Put consecutive rows at different token/slot positions.
    yield (
        torch.tensor(slots, dtype=torch.int32, device="cuda").view(-1, t).T.contiguous()
    )
    yield torch.full((t, r // t), e - 1, dtype=torch.int32, device="cuda")
    yield torch.full((t, r // t), -1, dtype=torch.int32, device="cuda")


def verify(base, candidate, shape, name, activation, offset):
    t, _h, e, _i, k = shape
    tensors = base["make_inputs"](*shape)
    if offset:
        tensors = tuple(misalign(a) for a in tensors)
    x, *_, weights, ids = tensors
    choose = candidate["Schedule"][name]
    value = candidate["moe_nvfp4"]
    first = ids.clone()
    work = {
        key: torch.empty(size, device="cuda", dtype=dtype)
        for key, size, dtype in candidate["_workspace_spec"](shape, choose)
    }
    out = torch.empty_like(x)
    if offset:
        out = misalign(out)
        for key in ("activated", "parts"):
            work[key] = misalign(work[key])

    def call():
        assert (
            value(
                *tensors, config=choose, workspace=work, out=out, activation=activation
            )
            is out
        )

    graph = capture(call)
    original = weights.clone()
    changed = first.roll(1, 1)
    changed[::2, 0] = -1
    changed[1::2, -1] = e
    if k >= 3:
        changed[:, 1] = changed[:, 2]
    states = [first, *patterns(t * k, t, e), changed, first]
    errors = []
    for j, now in enumerate(states):
        ids.copy_(now)
        weights.copy_(original if j != len(states) - 2 else original.flip(1))
        out.fill_(float("nan"))
        for key in ("activated", "parts"):
            work[key].fill_(float("nan"))
        graph.replay()
        reference = base["moe_nvfp4"](
            *tensors, config=base["Schedule"][name], activation=activation
        )
        assert torch.equal(out, reference), (name, shape, j)
        if "sorted_ids" in work:
            check_lists(work, ids, e, name)
        oracle = base["reference"](*tensors, activation=activation)
        torch.testing.assert_close(out.float(), oracle.float(), atol=0.008, rtol=0.018)
        errors.append((out.float() - oracle.float()).abs().max().item())
    print(name, shape, activation, offset, max(errors), flush=True)
    return {
        "shape": shape,
        "schedule": name,
        "activation": activation,
        "offset": offset,
        "reference_max_abs": errors,
    }


def rebase(base, candidate):
    # Compare against a compact two-expert bank. Both weights cross byte 2**31.
    compact = base["make_inputs"](65, 2048, 2, 2048, 2)
    x, *weights, coeff, ids = compact
    bank = []
    for w in weights:
        expanded = w.new_empty((1025, *w.shape[1:]))
        expanded[0].copy_(w[0])
        expanded[1024].copy_(w[1])
        if w.ndim == 1:
            expanded[1:1024].zero_()
        bank.append(expanded)
    assert bank[1][1024].data_ptr() - bank[1].data_ptr() == 2**31
    oracle = base["reference"](*compact)
    for name in ("MEDIUM", "LONG"):
        out = candidate["moe_nvfp4"](
            x, *bank, coeff, ids * 1024, config=candidate["Schedule"][name]
        )
        ref = base["moe_nvfp4"](*compact, config=base["Schedule"][name])
        assert torch.equal(out, ref)
        torch.testing.assert_close(out.float(), oracle.float(), atol=0.008, rtol=0.018)
    return "expert 1024 starts at +4 GiB gate and +2 GiB down"


def check(base, candidate):
    tests = [
        ((32, 128, 17, 64, 4), name, "silu", False)
        for name in ("DIRECT", "STRIPS", "BATCHED", "MIXED")
    ]
    tests += [
        ((513, 128, 20, 64, 1), "MEDIUM", "silu", False),
        ((512, 128, 20, 64, 2), "MEDIUM", "silu", False),
        ((513, 256, 20, 128, 2), "MEDIUM", "silu", False),
        ((632, 2048, 12, 768, 8), "MEDIUM", "silu", False),
        ((513, 192, 20, 384, 3), "MEDIUM", "gelu_tanh", True),
        ((529, 80, 19, 112, 3), "MEDIUM", ("situ", 4.0, None), False),
        ((64, 128, 1025, 64, 16), "MEDIUM", ("situ", 4.0, 25.0), False),
        ((1537, 80, 19, 112, 4), "LONG", "gelu_tanh", True),
        ((1537, 256, 20, 128, 3), "LONG", ("situ", 7.0, 7.0), False),
        ((1541, 128, 20, 192, 1), "LONG", "silu", False),
        ((128, 768, 20, 256, 8), "LONG", "silu", False),
        ((64, 2048, 20, 512, 16), "LONG", "silu", False),
        ((129, 2048, 17, 128, 8), "LONG", "silu", False),
        ((2175, 64, 17, 64, 1), "LONG", "silu", False),
        ((2176, 64, 17, 64, 1), "LONG", "silu", False),
        ((2177, 64, 17, 64, 1), "LONG", "silu", False),
    ]
    for n in range(8193):
        assert base["select_schedule"](n).name == candidate["select_schedule"](n).name
    for name in candidate["Schedule"]:
        shape = (0, 64, 2, 32, 2)
        assert candidate["_workspace_spec"](shape, name) == []
        assert candidate["moe_nvfp4"](
            *base["make_inputs"](*shape), config=name
        ).shape == (0, 64)
    result = [verify(base, candidate, *args) for args in tests]
    return {"tests": result, "rebase": rebase(base, candidate)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        code = source(args.name)
        base = module(Path(folder) / "original.py", source("11"))
        candidate = module(Path(folder) / "candidate.py", code)
        doc = {
            "environment": metadata(),
            "candidate": sha(code.encode()),
            "base": sha(source("11").encode()),
            **check(base, candidate),
        }
        args.output.write_text(json.dumps(doc, indent=2) + "\n")
