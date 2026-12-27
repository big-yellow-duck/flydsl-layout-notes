"""Exercise both selectors, forced schedules and changing routes in captured graphs."""

import argparse
from pathlib import Path

import integration as env
import torch
from integration import check, compare

# Both sides of every selector edge, plus the BF16 projection change.
EDGES = (1, 3, 4, 12, 13, 128, 129, 512, 513, 1023, 1024, 1536, 1537, 2048, 2049)
FORCED = {
    "bf16": [(13, 65, 33, 31, 4), (137, 64, 16, 64, 8)],
    "nvfp4": [(13, 48, 64, 80, 4), (137, 64, 16, 64, 8)],
}


def reject(error, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except error:
        return
    raise AssertionError(f"Expected {error.__name__} from {function.__name__}")


def contract(kind, module):
    api = getattr(module, "moe_" + kind)
    choose = module.select_config
    for n in range(8193):
        shape = (n, *env.QWEN)
        assert choose(n) is choose(*shape)
        assert choose(n).value == env.original(kind, shape)
        alt = (n, 64, 16, 64, 4)
        assert choose(*alt).value == env.original(kind, alt)
    for dims in [(-1,), (1, 0), (1, 32, 1, 32, 2), (1, 32, 2, 32, 0)]:
        reject(ValueError, choose, *dims)
    for invalid in (1.5, False, None):
        reject(TypeError, choose, invalid)
    if kind == "nvfp4":
        assert choose(1, 32, 257, 32, 9) is module.Schedule.DIRECT
        assert choose(1, 2048, 513, 2048, 16) is module.Schedule.DIRECT
        for dims in [(1, 31), (1, 32, 257, 31), (1, 65536, 1, 32768, 1)]:
            reject(ValueError, choose, *dims)
    shape = (2, 32, 4, 32, 2)
    args = tuple(x.cuda() for x in module.make_inputs(*shape))
    x, *_, weights, ids = args
    wrong = next(
        iter(env.load(env.CAPSTONES[env.KINDS[1 - env.KINDS.index(kind)]]).Config)
    )
    for config in (wrong, choose(*shape).value, 0):
        reject(TypeError, api, *args, config=config)
        reject(TypeError, module._workspace_spec, shape, config)
    reject(ValueError, api, *args, out=x)
    reject(TypeError, api, *args[:-1], ids.long())
    reject(ValueError, api, *args[:-2], weights.T, ids)
    reject(ValueError, api, *args[:-1], ids.cpu())
    reject(TypeError, api, *args, workspace=[])
    reject(TypeError, api, x.float(), *args[1:])
    with torch.enable_grad():
        reject(RuntimeError, api, x.clone().requires_grad_(), *args[1:])
    empty = (0, *shape[1:])
    empty_args = tuple(x.cuda() for x in module.make_inputs(*empty))
    for config in (None, *module.Config):
        assert not module._workspace_spec(empty, config)
        assert api(*empty_args, config=config).shape == (0, shape[1])
        spec = env.specs(module, shape, config)
        if "sorted_ids" in spec:
            reject(
                ValueError,
                api,
                *args,
                workspace={"sorted_ids": ids.flatten()},
                config=config,
            )
        first = next(iter(spec))
        reject(
            ValueError,
            api,
            *args,
            workspace={first: x.new_empty((0,), dtype=spec[first][1])},
            config=config,
        )
    if kind == "nvfp4":
        for activation in ("unknown", ("situ", 0, None), ("situ", 4, float("inf"))):
            reject(ValueError, api, *args, activation=activation)
        palette = env.allocate(module, shape)["palette"]
        reject(
            ValueError, api, *args, workspace={"palette": check.offset_view(palette)}
        )


def bf16_tiles(workspace, ids, weights, shape, preset):
    if "sorted_ids" not in workspace:
        return
    t, _, e, _, k = shape
    flat = ids.flatten()
    valid = torch.where((flat >= 0) & (flat < e))[0]
    routes = workspace["sorted_ids"][: len(valid)].long()
    assert torch.equal(routes.sort().values, valid)
    assert torch.equal(flat[routes], flat[valid].sort().values)
    counts = flat[valid].bincount(minlength=e)
    grouped = preset.name != "COUNTED"
    if grouped:
        assert torch.equal(workspace["counts"], counts)
        assert torch.equal(
            workspace["sorted_weights"][: len(valid)], weights.flatten()[routes]
        )
        rows = 16 if shape[1:] != env.QWEN else 64 if t <= 2048 else 128
    else:
        rows = 1 if t == 1 else 8 if t * k <= 128 else 16
    expected = []
    offset = 0
    for expert, count in enumerate(counts.tolist()):
        starts = range(0, count, rows)
        extra = [len(expected), len(starts)] if grouped else []
        for start in starts:
            expected.append([expert, offset + start, min(rows, count - start), *extra])
        offset += count
    assert workspace["tile_count"].tolist() == [len(expected)] + (
        [len(valid)] if grouped else []
    )
    assert workspace["tiles"][: len(expected)].tolist() == expected


def capture(module, kind, shape, inputs, config=None, offset=False, activation=None):
    kwargs = {} if config is None else {"config": config}
    if activation is not None:
        kwargs["activation"] = activation
    ws = env.allocate(module, shape, config)
    out = torch.empty_like(inputs[0])
    if offset:
        out = check.offset_view(out)
        if "activated" in ws:
            ws["activated"] = check.offset_view(ws["activated"])
    api = getattr(module, "moe_" + kind)
    for _ in range(2):
        assert api(*inputs, out=out, workspace=ws, **kwargs) is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        assert api(*inputs, out=out, workspace=ws, **kwargs) is out
    return graph, out, ws


def exercise(kind, module, shape, config):
    inputs = tuple(check.offset_view(x.cuda()) for x in module.make_inputs(*shape))
    x, *_, weights, ids = inputs
    path = env.POLICIES[kind][config.value]
    assert env.specs(env.load(path), shape) == env.specs(module, shape, config)
    graph, out, ws = capture(module, kind, shape, inputs, config, offset=True)
    original = ids.clone()
    errors = {}
    for state in ("original", "empty", "skew", "split", "restored"):
        if state == "empty":
            ids.fill_(-1)
        if state == "skew":
            ids.fill_(0)
            weights.mul_(0.75)
            x.neg_()
        if state == "split":
            # Exactly four and five rows, plus invalid slots and a long tail.
            ids.fill_(2)
            ids.flatten()[:4] = 0
            ids.flatten()[4:9] = 1
            ids.flatten()[9::7] = shape[2]
            ids.flatten()[10::11] = -2
            weights[ids < 0] = float("nan")
        if state == "restored":
            ids.copy_(original)
            weights.nan_to_num_(nan=0.125)
        for value in ws.values():
            value.fill_(float("nan") if value.is_floating_point() else -1)
        out.fill_(float("nan"))
        graph.replay()
        if kind == "bf16":
            bf16_tiles(ws, ids, weights, shape, config)
        else:
            fixed = env.load(path)
            check.inspect(
                inputs,
                compare.expand(inputs[1:7]),
                ws,
                out,
                *check.layout(fixed, shape),
            )
        errors[state] = compare.check(out, module.reference(*inputs))
    return errors


def nvfp4_layouts(module):
    """Check new K windows and sparse worklists after changing captured routes."""
    errors = {}
    for shape, activation in [
        ((3, 64, 513, 128, 16), ("situ", 1.75, None)),
        ((64, 128, 1025, 64, 16), "gelu_tanh"),
        ((129, 384, 9, 192, 3), ("situ", 4.0, 25.0)),
        ((513, 192, 9, 384, 3), "gelu_tanh"),
        ((1537, 64, 5, 128, 2), ("situ", 4.0, 25.0)),
    ]:
        inputs = tuple(check.offset_view(x) for x in module.make_inputs(*shape))
        graph, out, ws = capture(
            module, "nvfp4", shape, inputs, offset=True, activation=activation
        )
        ids = inputs[-1]
        ids[:, 0] = shape[2] - 1
        ids[::2, -1] = -1
        if shape[2] == 1025:
            assert "counts" in ws
        out.fill_(float("nan"))
        graph.replay()
        errors[str(shape)] = compare.check(
            out, module.reference(*inputs, activation=activation)
        )
    return errors


def nvfp4_expert_offset(module):
    """Make expert 512 begin at byte 2**31 without expanding the full bank."""
    compact = module.make_inputs(129, 2048, 2, 2048, 2)
    x, *weights, coefficients, ids = compact
    bank = []
    for tensor in weights:
        expanded = tensor.new_empty((513, *tensor.shape[1:]))
        expanded[0].copy_(tensor[0])
        expanded[512].copy_(tensor[1])
        bank.append(expanded)
    assert bank[0][512].data_ptr() - bank[0].data_ptr() == 2**31
    inputs = (x, *bank, coefficients, ids * 512)
    reference = module.reference(*compact)
    return compare.check(module.moe_nvfp4(*inputs), reference)


def edges():
    checkpoint = compare.tensors()
    dense = compare.expand(checkpoint)
    records = {}
    for tokens in EDGES:
        shape = (tokens, *env.QWEN)
        print("Qwen4", tokens, flush=True)
        rng = torch.Generator(device="cuda").manual_seed(128 + tokens)
        x = torch.randn(
            (tokens, compare.H), generator=rng, device="cuda", dtype=torch.bfloat16
        )
        logits = torch.rand((tokens, compare.E), generator=rng, device="cuda")
        top, ids = logits.topk(compare.TOP)
        ids = ids.int()
        weights = top.softmax(dim=1)
        gpu = (x, *checkpoint, weights, ids)
        expected = compare.reference(gpu, dense)
        record = {}
        for kind in env.KINDS:
            preset, modules = env.pair(kind, shape)
            inputs = gpu if kind == "nvfp4" else (x, *dense, weights, ids)
            graph, out, workspace = capture(modules["integrated"], kind, shape, inputs)
            out.fill_(float("nan"))
            graph.replay()
            if kind == "bf16":
                bf16_tiles(workspace, ids, weights, shape, preset)
            fixed = getattr(modules["original"], "moe_" + kind)(*inputs)
            assert torch.equal(out, fixed), (kind, tokens)
            record[kind] = {
                "preset": preset.name,
                "error": compare.check(out, expected),
            }
        records[str(tokens)] = record
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = env.report(__file__)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for kind in env.KINDS:
            path = env.CAPSTONES[kind]
            module = env.load(path)
            contract(kind, module)
            forced = {}
            for shape in FORCED[kind]:
                for config in module.Config:
                    print(kind, shape, config, flush=True)
                    forced[f"{shape}/{config.name}"] = exercise(
                        kind, module, shape, config
                    )
            result[kind] = {"files": check.standalone(path), "forced": forced}
        nvfp4 = env.load(env.CAPSTONES["nvfp4"])
        result["nvfp4_layouts"] = nvfp4_layouts(nvfp4)
        result["nvfp4_expert_offset"] = nvfp4_expert_offset(nvfp4)
        result["edges"] = edges()
    env.save(args.output, result)


if __name__ == "__main__":
    main()
