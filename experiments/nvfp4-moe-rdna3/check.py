"""Check independent lesson files, tile coverage and changing inputs on a captured graph."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import compare
import torch


def standalone(solution):
    sys.path.insert(0, str(compare.ROOT / "tools"))
    from check_lesson_style import complete_practice

    practice = solution.with_name("practice.py").read_text()
    code = solution.read_text()
    observations = {}
    for kind, source in (
        ("solution", code),
        ("starter", practice),
        ("completed", complete_practice(practice, code)),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / f"{kind}.py"
            file.write_text(source)
            result = subprocess.run(
                [sys.executable, "-I", str(file)],
                cwd=tmp,
                check=False,
                text=True,
                capture_output=True,
            )
            expected = (
                "Practice not finished:" if kind == "starter" else "Exercise passed:"
            )
            output = (result.stdout + result.stderr).strip()
            if (
                expected not in output
                or result.returncode != int(kind == "starter")
                or "Traceback" in output
            ):
                raise RuntimeError(f"{file.name} exit {result.returncode}\n{output}")
            observations[kind] = next(
                line for line in output.splitlines() if expected in line
            )
    assert observations["completed"] == observations["solution"]
    return observations


def offset_view(tensor, elements=1):
    flat = tensor.new_empty(tensor.numel() + elements)
    return flat[elements:].view_as(tensor).copy_(tensor)


def operands(module, shape, offset):
    data = list(module.make_inputs(*shape))
    if offset:
        if hasattr(module, "_groups_per_window"):
            # Exercise the minimum permitted base alignment for each row width.
            _, hidden, _, intermediate, _ = shape
            offsets = [
                8,
                *[min(16, k // 2 & -(k // 2)) for k in (hidden, intermediate)],
                *[min(4, k // 16 & -(k // 16)) for k in (hidden, intermediate)],
                1,
                1,
                1,
                1,
            ]
            data = [offset_view(t, n) for t, n in zip(data, offsets, strict=True)]
        else:
            data = list(map(offset_view, data))
    # Exercise all 16 E2M1 codes and both signs of every finite E4M3FN
    # scale, including subnormals. Keep products in the normal BF16 range.
    for index in (1, 2):
        packed, scales, global_scale = data[index], data[index + 2], data[index + 4]
        packed.flatten()[:256].copy_(
            torch.arange(min(packed.numel(), 256), device="cuda").byte()
        )
        if offset:
            raw = torch.arange(scales.numel(), device="cuda") % 256
            raw[(raw & 127) == 127] -= 1
            scales.view(-1).copy_(raw.byte())
            global_scale.mul_(1 / 128)
            data[index + 2] = scales.view(torch.float8_e4m3fn)
    return tuple(data)


def inspect(gpu, dense, ws, output, block, cutoff, gate_rows, tail_limit):
    x, *_, weights, ids = gpu
    n, slots = ids.shape
    experts = dense[0].size(0)
    flat = ids.flatten()
    valid = (flat >= 0) & (flat < experts)
    routes = torch.where(valid)[0]
    counts = flat[routes].long().bincount(minlength=experts).tolist()
    direct = "sorted_ids" not in ws
    if direct:
        sorted_ids = routes[flat[routes].argsort()]
    else:
        total = ws["total"].tolist()
        assert total[1] == len(routes)
        sorted_ids = ws["sorted_ids"][: len(routes)].long()
        torch.testing.assert_close(sorted_ids.sort().values, routes)
        torch.testing.assert_close(flat[sorted_ids], flat[routes].sort().values)

    def verify_tiles(key, ntiles, width):
        expected = []
        first = 0
        for expert, rows in enumerate(counts):
            if (key == "light") == (0 < rows <= cutoff):
                for i in range(0, rows, width):
                    live = min(width, rows - i)
                    if (
                        "short_down" in ws
                        and key in ("tiles", "short_down")
                        and (key == "short_down") != (live <= tail_limit)
                    ):
                        continue
                    expected.append([expert, first + i, live])
            first += rows
        assert ntiles == len(expected) <= len(ws[key])
        assert expected == ws[key][:ntiles].tolist()

    if not direct:
        verify_tiles("tiles", total[0], block)
    if "light" in ws:
        verify_tiles("light", total[2], 4)
    if "gate_tiles" in ws:
        verify_tiles("gate_tiles", total[2], gate_rows)
    if "short_down" in ws:
        verify_tiles("short_down", total[3], block)
    gate_up, down = dense
    parts = torch.zeros_like(ws["parts"])
    first = 0
    for e, rows in enumerate(counts):
        if not rows:
            continue
        rows_slice = slice(first, first + rows)
        r = sorted_ids[rows_slice]
        linear = x[r // slots].float() @ gate_up[e].float().T
        gate, up = linear.bfloat16().chunk(2, dim=-1)
        act = torch.nn.functional.silu(gate) * up
        compare.check(ws["activated"][r if direct else rows_slice], act)
        projected = act.float() @ down[e].float().T
        parts[r] = (projected * weights.view(-1, 1)[r]).bfloat16()
        compare.check(ws["parts"][r], parts[r])
        first += rows
    expected = parts.view(n, slots, -1).float().sum(1).bfloat16()
    return compare.check(output, expected)


def layout(module, shape):
    if hasattr(module, "select_config"):
        # The integrated module contains every layout. Infer the one this
        # shape actually uses independently of the descriptor builder.
        if hasattr(module, "ShapeConfig"):
            plan = module._resolve(shape, None)
            if plan.schedule is module.Schedule.STRIPS:
                return (0, 0, 0, 0)
            mixed = plan.schedule is module.Schedule.MIXED
            tail = module.TAIL_ROWS if plan.schedule is module.Schedule.LONG else 0
            return (plan.rows, module.DOT_LIMIT if mixed else 0, plan.gate_rows, tail)
        return {
            "STRIPS": (0, 0, 0, 0),
            "BATCHED": (16, 0, 4, 0),
            "MIXED": (16, 4, 4, 0),
            "LONG": (64, 0, 96, 32),
        }[module.select_config(*shape).name]
    block = next(
        getattr(module, key)
        for key in ("DOT_ROWS", "BLOCK", "BLOCK_M", "MMA", "GROUP_K")
        if hasattr(module, key)
    )
    if hasattr(module, "DOT_LIMIT"):
        block = module.MMA
    return (
        block,
        getattr(module, "DOT_LIMIT", 0),
        getattr(module, "GATE_M", 4),
        getattr(
            module,
            "TAIL_LIMIT",
            getattr(module, "TAIL_ROWS", getattr(module, "BLOCK_M", 0)),
        ),
    )


def exercise(module, shape, offset):
    gpu = operands(module, shape, offset)
    x, *_, weights, ids = gpu
    dense = compare.expand(gpu[1:7])
    inputs = compare.prepare_inputs(module, gpu)
    kwargs, ws = compare.workspace_args(module, shape)
    out = torch.empty_like(x)
    if offset:
        if "workspace13" not in kwargs:
            ws["activated"] = offset_view(ws["activated"])
        elif hasattr(module, "_groups_per_window"):
            ws["activated"] = offset_view(ws["activated"], 8)
            kwargs["workspace13"] = ws["activated"]
        out = offset_view(out)
    for _ in range(2):
        result = module.moe_nvfp4(*inputs, out=out, **kwargs)
        assert result is out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        module.moe_nvfp4(*inputs, out=out, **kwargs)
    experts = shape[2]
    saved = ids.clone()
    errors = {}
    for tag in ("original", "empty", "skew", "mixed", "restored"):
        if tag == "empty":
            ids.fill_(-1)
        if tag == "skew":
            ids.fill_(experts - 1)
            weights.mul_(0.875)
            x.neg_()
            gpu[5].mul_(0.75)
            if hasattr(module, "prepare_palette"):
                # Refresh the captured buffer in place after a weight reload.
                inputs[5].copy_(module.prepare_palette(*gpu[5:7]))
        if tag == "mixed":
            ids.copy_(saved)
            ids.view(-1)[::7] = experts
            ids.view(-1)[1::13] = -2
            ids.view(-1)[2::5] = 0
            weights.copy_(weights.flip(1))
        if tag == "restored":
            ids.copy_(saved)
            gpu[1].bitwise_xor_(0x88)
        if tag in ("skew", "restored"):
            dense = compare.expand(gpu[1:7])
        out.fill_(float("nan"))
        for value in ws.values():
            value.fill_(float("nan") if value.is_floating_point() else -1)
        graph.replay()
        errors[tag] = inspect(gpu, dense, ws, out, *layout(module, shape))
    return errors


def large_bank(module):
    """Compare high expert offsets with the same weights in a compact bank."""
    compact = module.make_inputs(7, 2048, 3, 2048, 2)
    x, *checkpoint, coefficients, ids = compact
    # Exercise both short and full gate tiles above the signed offset boundary.
    ids[:, 0] = 1
    ids[:, 1] = 0
    ids[-1, 1] = 2
    expected = module.reference(*compact)
    mapping = torch.tensor([0, 1024, 1025], device=x.device, dtype=torch.int32)
    bank = []
    for tensor in checkpoint:
        expanded = tensor.new_empty((1026, *tensor.shape[1:]))
        if tensor.ndim == 1:
            # Palette preparation may read multipliers for inactive experts.
            expanded.zero_()
        expanded[0].copy_(tensor[0])
        expanded[1024:].copy_(tensor[1:])
        bank.append(expanded)
    assert bank[0][1024].data_ptr() - bank[0].data_ptr() == 2**32
    assert bank[1][1024].data_ptr() - bank[1].data_ptr() == 2**31
    inputs = compare.prepare_inputs(
        module, (x, *bank, coefficients, mapping[ids.long()])
    )
    actual = module.moe_nvfp4(*inputs)
    return compare.check(actual, expected)


def validation(module):
    args = compare.prepare_inputs(module, module.make_inputs(2, 16, 2, 16, 2))
    empty = compare.prepare_inputs(module, module.make_inputs(0, 16, 2, 16, 2))
    assert module.moe_nvfp4(*empty).shape == (0, 16)
    x, *_, weights, ids = args

    def reject(error, *inputs, **kwargs):
        try:
            module.moe_nvfp4(*inputs, **kwargs)
        except error:
            return
        raise AssertionError(f"Expected {error.__name__}")

    reject(TypeError, x.half(), *args[1:])
    reject(TypeError, *args[:-1], ids.long())
    for slots in (0, 3):
        reject(
            ValueError, *args[:-2], weights.new_zeros(2, slots), ids.new_zeros(2, slots)
        )
    reject(ValueError, *args[:-2], weights.T, ids)
    reject(ValueError, *args[:-1], ids.cpu())
    if hasattr(module, "_groups_per_window"):
        shape = (2, 64, 2, 32, 2)
        aligned = compare.prepare_inputs(module, module.make_inputs(*shape))
        for index in range(5):
            bad = list(aligned)
            bad[index] = offset_view(bad[index])
            reject(ValueError, *bad)
        scratch, _ = compare.workspace_args(module, shape)
        reject(ValueError, *aligned, workspace13=offset_view(scratch["workspace13"]))
    if hasattr(module, "workspace_shapes"):
        kwargs, _ = compare.workspace_args(module, (2, 16, 2, 16, 2))
        if hasattr(module, "prepare_palette"):
            reject(ValueError, *args[:5], offset_view(args[5]), *args[-2:])
            reject(ValueError, *args, workspace13=x)
        else:
            reject(ValueError, *args, workspace13=offset_view(kwargs["workspace13"]))
        reject(ValueError, *args, workspace2=x)
        reject(TypeError, *args, workspace2=kwargs["workspace2"].float())
        reject(ValueError, *args, out=x[:1])
        return
    reject(ValueError, *args, out=x)
    if any(
        key == "sorted_ids" for key, *_ in module._workspace_spec((2, 16, 2, 16, 2))
    ):
        reject(ValueError, *args, workspace={"sorted_ids": ids.view(-1)})
    reject(ValueError, *args, workspace={"parts": x})
    reject(TypeError, *args, workspace=[])
    with torch.enable_grad():
        reject(RuntimeError, x.clone().requires_grad_(), *args[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*")
    parser.add_argument("--standalone", action="store_true")
    parser.add_argument("--only-files", action="store_true")
    parser.add_argument(
        "--large-bank",
        action="store_true",
        help="Test 4 GiB and 2 GiB expert offsets (requires about 7 GiB of free GPU memory)",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    names = args.variants or [
        str(p.parent.relative_to(compare.LESSONS).parent / p.parent.name[:2])
        for p in sorted(compare.LESSONS.rglob("solution.py"))
    ]
    report = {"software": compare.metadata(args), "checks": {}}
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        for label in names:
            path = compare.module_path(label)
            print(label, file=sys.stderr, flush=True)
            record = {"sha256": compare.digest(path)}
            if args.standalone or args.only_files:
                record.update(standalone(path))
            if not args.only_files:
                module = compare.load(label)
                validation(module)
                if args.large_bank:
                    record["large_bank"] = large_bank(module)
                cases = [
                    ((1, 16, 1, 16, 1), False),
                    ((3, 64, 32, 128, 4), False),
                    ((73, 80, 4, 48, 2), True),
                    ((128, 64, 256, 64, 8), False),
                    ((129, 48, 8, 80, 8), False),
                    ((11, 256, 8, 256, 3), True),
                    # Exercise a partial final wave and the global worklist
                    # with the highest expert ID selected during skew replay.
                    ((3, 32, 513, 32, 16), False),
                    ((4, 32, 1025, 32, 9), False),
                ]
                if hasattr(module, "_groups_per_window"):
                    cases.extend([((3, 32, 4, 64, 2), True), ((4, 64, 4, 96, 2), True)])
                if hasattr(module, "select_config"):
                    cases.extend(
                        [
                            ((513, 64, 32, 64, 1), False),
                            ((1536, 48, 16, 80, 3), True),
                            ((1537, 64, 8, 128, 2), False),
                        ]
                    )
                for shape, offset in cases:
                    print(shape, file=sys.stderr, flush=True)
                    record[str(shape)] = exercise(module, shape, offset)
            report["checks"][label] = record
            if args.output:
                args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not args.output:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
