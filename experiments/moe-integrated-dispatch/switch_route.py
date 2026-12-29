"""Move one recorded slot across a live tile threshold without recapturing."""

import argparse
from pathlib import Path

import integration as env
import torch
from integration import compare

CASE = "m316"
TARGETS = {"bf16": 98, "nvfp4": 28}


def snapshot(kind, ws, target, route):
    totals = ws["tile_count" if kind == "bf16" else "total"].tolist()
    tiles = ws["tiles"][: totals[0]]
    table = {"tiles": tiles}
    if kind == "bf16":
        fused = int((tiles[:, 2] <= 16).sum())
        work = {"fused": fused, "grouped": len(tiles) - fused}
    else:
        table["light"] = ws["light"][: totals[2]]
        work = {"dot": totals[2], "wmma": totals[0], "down": totals[0] + totals[2]}
    (location,) = (
        (key, i, row)
        for key, descriptors in table.items()
        for i, row in enumerate(descriptors.tolist())
        if row[0] == target
    )
    key, index, row = location
    start, count = row[1:3]
    routes = ws["sorted_ids"][start : start + count]
    return {
        "totals": totals,
        "work": work,
        "list": key,
        "index": index,
        "descriptor": row,
        "contains_route": bool((routes == route).any()),
    }


def activations(ws, routes):
    # Atomic scatter order can differ. Invert the permutation before
    # comparing the same original routes across graphs.
    inverse = torch.argsort(ws["sorted_ids"])
    return ws["activated"][inverse[routes]]


def example(kind, gpu, dense):
    x, *_, weights, ids = gpu
    target = TARGETS[kind]
    token, slot = 4, 3
    assert ids[token, slot].item() == 225 and not (ids[token] == target).any()
    shape = (len(x), *env.QWEN)
    module = env.load(env.CAPSTONES[kind])
    assert module.select_config(*shape) is module.Config.MIXED
    launch = getattr(module, "moe_" + kind)
    inputs = (x, *dense, weights, ids) if kind == "bf16" else gpu
    ws = env.allocate(module, shape)
    out = torch.empty_like(x)
    for _ in range(2):
        launch(*inputs, workspace=ws, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        launch(*inputs, workspace=ws, out=out)

    existing = torch.where(ids.flatten() == target)[0]
    results = []
    for expert in (225, target, 225):
        ids[token, slot] = expert
        out.fill_(float("nan"))
        graph.replay()
        # Everything below is verification outside capture and timing.
        record = snapshot(kind, ws, target, token * shape[-1] + slot)
        record["expert_id"] = expert
        record["out_4_5"] = out[token, 5].item()
        record["max_abs_error"] = compare.check(out, compare.reference(gpu, dense))
        assert record["contains_route"] == (expert == target)
        if kind == "nvfp4":
            # Force a second schedule with only one gate algorithm.
            # The four pre-existing routes must follow the matching gate.
            if expert == target:
                # The archived WMMA-only kernel is an independent control.
                control = env.load(env.POLICIES[kind]["prefil/medium/06"])
                other = env.allocate(control, shape)
                control.moe_nvfp4(*inputs, workspace=other)
            else:
                other = env.allocate(module, shape, module.Config.BATCHED)
                launch(*inputs, config=module.Config.BATCHED, workspace=other)
            selected = activations(ws, existing)
            assert torch.equal(selected, activations(other, existing))
            record["gate_control"] = "MEDIUM" if expert == target else "BATCHED"
            if not results:
                original_act = selected
        if not results:
            baseline = out.clone()
        delta = (out.float() - baseline.float()).abs()
        changed = torch.where(delta.any(1))[0].tolist()
        record["changed_tokens"] = changed
        if expert == target:
            assert token in changed
            assert set(changed) <= {token, *(existing // shape[-1]).tolist()}
            if kind == "nvfp4":
                route_idx, channel = torch.where(original_act != selected)
                record["gate_deltas"] = [
                    [
                        int(existing[i]),
                        j,
                        float(original_act[i, j]),
                        float(selected[i, j]),
                    ]
                    for i, j in zip(route_idx.tolist(), channel.tolist(), strict=True)
                ]
                assert set(changed) - {token} <= set(
                    (existing[route_idx] // shape[-1]).tolist()
                )
            delta[token].zero_()
            record["other_channels_changed"] = int((delta > 0).sum())
            record["other_rows_max_abs_delta"] = delta.max().item()
            record["other_rows_max_at"] = (
                torch.nonzero(delta == delta.max())[0].tolist()
                if delta.max().item()
                else None
            )
        else:
            assert not changed
        results.append(record)
    assert results[0] == results[-1]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        checkpoint = compare.tensors()
        dense = compare.expand(checkpoint)
        gpu = compare.inputs(CASE, checkpoint)
        data = env.report(__file__)
        data["fixture"] = compare.digest(
            compare.REPLAYS / (compare.CASES[CASE] + ".npz")
        )
        data["coefficient"] = gpu[-2][4, 3].item()
        for kind in env.KINDS:
            data[kind] = example(kind, gpu, dense)
    env.save(args.output, data)


if __name__ == "__main__":
    main()
