"""Check lesson structure, public GPU APIs, and temporary practice completions.

Run: pixi run python tools/check_lesson_style.py --gpu --practices \
    --output /tmp/lesson-style-check
"""

import argparse
import ast
import contextlib
import inspect
import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LESSONS = ROOT / "lessons"
sys.path.insert(0, str(ROOT / "examples"))
from layout_walkthrough import supports_lesson


def supported_on_device(path):
    import torch

    arch = torch.cuda.get_device_properties().gcnArchName.split(":")[0]
    return supports_lesson(path, arch)


# Production NVFP4 lessons preserve the backend kernel and launcher names.
NVFP4_APIS = {
    "_rdna4_nvfp4_wmma": ("matmul_nvfp4_repacked", "_launch_nvfp4_wmma"),
    "_rdna3_nvfp4_wmma": ("matmul_nvfp4_repacked", "_launch_nvfp4_wmma"),
    "_rdna4_nvfp4_dot": ("matmul_nvfp4_packed_dot", "_launch_nvfp4_dot"),
    "_rdna3_nvfp4_dot": ("matmul_nvfp4_packed_dot", "_launch_nvfp4_dot"),
}


def kernels(tree):
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and any(
            ast.unparse(decorator) == "flyc.kernel" for decorator in node.decorator_list
        )
    ]


FIXED_MXFP4 = {"_matmul_pipeline", "_matmul_general", "_gemv_mxfp4_dot2"}


def kernel_api(kernel, functions):
    if kernel.name in FIXED_MXFP4 and "matmul_mxfp4_repacked" in functions:
        return "matmul_mxfp4_repacked", "_launch"
    # The LDS tuning lesson uses the WMMA backend directly with a required
    # output buffer. Its solve() checks all three layouts against a reference.
    if kernel.name == "_rdna3_nvfp4_wmma" and "packed_wmma" in functions:
        return "packed_wmma", "_launch_nvfp4_wmma"
    name = kernel.name[1:]
    return NVFP4_APIS.get(kernel.name, (name, "_launch_" + name))


def unfinished(source):
    """Find guarded assignments and explicit TODOs replacing a final return."""
    found = []
    tree = ast.parse(source)
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef):
            continue
        tail = function.body[-1]
        if (
            isinstance(tail, ast.Raise)
            and isinstance(tail.exc, ast.Call)
            and isinstance(tail.exc.func, ast.Name)
            and tail.exc.func.id == "NotImplementedError"
            and tail.exc.args
            and isinstance(tail.exc.args[0], ast.Constant)
            and str(tail.exc.args[0].value).startswith("TODO ")
        ):
            found.append(function)
    for parent in ast.walk(tree):
        for _, statements in ast.iter_fields(parent):
            if not isinstance(statements, list):
                continue
            for index, guard in enumerate(statements):
                if not isinstance(guard, ast.If) or not any(
                    isinstance(node, ast.Raise)
                    and isinstance(node.exc, ast.Call)
                    and isinstance(node.exc.func, ast.Name)
                    and node.exc.func.id == "NotImplementedError"
                    for node in guard.body
                ):
                    continue
                names = {
                    node.id
                    for node in ast.walk(guard.test)
                    if isinstance(node, ast.Name)
                }
                for assignment in reversed(statements[:index]):
                    if not isinstance(assignment, ast.Assign):
                        break
                    for target in assignment.targets:
                        if isinstance(target, ast.Name) and target.id in names:
                            if isinstance(
                                assignment.value, ast.Constant
                            ) and assignment.value.value in (None, Ellipsis):
                                found.append(assignment)
                            names.remove(target.id)
    return sorted(found, key=lambda node: node.lineno)


def complete_practice(source, solution):
    """Fill only unfinished expressions in a temporary copy."""
    solved = ast.parse(solution)
    assignments = {}
    for node in sorted(
        (node for node in ast.walk(solved) if isinstance(node, ast.Assign)),
        key=lambda node: node.lineno,
    ):
        assignments.setdefault(ast.unparse(node.targets[0]), []).append(node.value)
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    source_assignments = {}
    for node in sorted(
        (node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Assign)),
        key=lambda node: node.lineno,
    ):
        source_assignments.setdefault(ast.unparse(node.targets[0]), []).append(node)
    edits = []
    for node in unfinished(source):
        if isinstance(node, ast.FunctionDef):
            fn = next(
                f
                for f in solved.body
                if isinstance(f, ast.FunctionDef) and f.name == node.name
            )
            assert ast.dump(fn.args) == ast.dump(node.args), node.name
            assert isinstance(fn.body[-1], ast.Return), node.name
            hole = node.body[-1]
            edits.append(
                (
                    offsets[hole.lineno - 1] + hole.col_offset,
                    offsets[hole.end_lineno - 1] + hole.end_col_offset,
                    ast.unparse(fn.body[-1]),
                )
            )
            continue
        name = ast.unparse(node.targets[0])
        index = next(
            index
            for index, assignment in enumerate(source_assignments[name])
            if assignment.lineno == node.lineno
        )
        expression = assignments[name][index]
        edits.append(
            (
                offsets[node.value.lineno - 1] + node.value.col_offset,
                offsets[node.value.end_lineno - 1] + node.value.end_col_offset,
                ast.unparse(expression),
            )
        )
    for start, stop, value in sorted(edits, reverse=True):
        source = source[:start] + value + source[stop:]
    return source


def structure():
    paths = sorted(
        path
        for path in LESSONS.rglob("*.py")
        if path.name
        in (
            "solution.py",
            "practice.py",
            "practice-4x4.py",
            "layout_solution.py",
            "layout_practice.py",
        )
        and "results" not in path.parts
    )
    rows = []
    for path in paths:
        tree = ast.parse(path.read_text())
        assert not any(
            (
                isinstance(node, ast.Import)
                and any(a.name == "runpy" for a in node.names)
            )
            or (isinstance(node, ast.ImportFrom) and node.module == "runpy")
            for node in ast.walk(tree)
        ), path
        kernel_nodes = kernels(tree)
        assert all(node in tree.body for node in kernel_nodes), path
        assert all(node.name.startswith("_") for node in kernel_nodes), path
        functions = {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        assert "solve" in functions, path
        assert (
            not {"run", "build", "launch_for", "make_workspace"} & functions.keys()
        ), path
        for kernel in kernel_nodes:
            operation = kernel.name[1:]
            if operation.endswith("_impl"):
                # A private kernel can share a JIT bridge with other pipeline stages.
                assert any(
                    any(ast.unparse(d) == "flyc.jit" for d in fn.decorator_list)
                    and any(
                        isinstance(node, ast.Attribute)
                        and node.attr == "launch"
                        and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Name)
                        and node.value.func.id == kernel.name
                        for node in ast.walk(fn)
                    )
                    for fn in functions.values()
                ), (path, kernel.name)
                continue
            operation, launcher = kernel_api(kernel, functions)
            assert operation in functions and launcher in functions, path
            assert not functions[operation].decorator_list, path
            bridge = functions[launcher]
            assert any(ast.unparse(d) == "flyc.jit" for d in bridge.decorator_list), (
                path
            )
            if operation == "packed_wmma":
                assert any(
                    isinstance(n, ast.Call)
                    and ast.unparse(n.func) == "flyc.compile"
                    and n.args
                    and ast.unparse(n.args[0]) == launcher
                    for n in ast.walk(functions[operation])
                ), path
            else:
                assert any(
                    isinstance(n, ast.Raise) for n in ast.walk(functions[operation])
                ), path
        rows.append(
            {
                "file": str(path.relative_to(ROOT)),
                "kernels": [n.name for n in kernel_nodes],
            }
        )
    print(f"Structure passed: {len(rows)} lesson programs", flush=True)
    return rows


def public_api_checks():
    import torch

    torch.set_num_threads(1)
    rows = []
    source_cases = {
        "01-logical": (32, torch.int32),
        "02-zipped": (32, torch.int32),
        "03-tiled": (32, torch.int32),
        "04-flat": (32, torch.int32),
        "06-select-block-tile": (32, torch.float32),
        "08-tiled-copy": (8, torch.float32),
        "09-register-fragments": (8, torch.float32),
        "10-predicates-and-tails": (19, torch.float32),
        "11-vector-addition": (19, torch.float32),
        "12-inspect-and-tune": (256, torch.float32),
    }
    for path in sorted(LESSONS.rglob("*solution.py")):
        if not supported_on_device(path):
            continue
        # Match the import directory of a directly invoked lesson script.
        sys.path.insert(0, str(path.parent))
        try:
            module = runpy.run_path(str(path))
        finally:
            sys.path.pop(0)
        # Private preparation kernels may precede the public operation.
        kernel_nodes = [
            k
            for k in kernels(ast.parse(path.read_text()))
            if not k.name.endswith("_impl")
        ]
        if (
            not kernel_nodes
            or "16-attention" in path.parts
            or "matmul_nvfp4_unfused" in module
            or "router_example" in module
        ):
            module["solve"]()
            rows.append({"file": str(path.relative_to(ROOT)), "operation": "solve"})
            print("Check passed:", path.relative_to(LESSONS), flush=True)
            continue
        kernel = kernel_nodes[0]
        operation, _ = kernel_api(kernel, module)
        launch = module[operation]
        if (
            operation == "packed_wmma"
            or "out" not in inspect.signature(launch).parameters
        ):
            module["solve"]()
            rows.append({"file": str(path.relative_to(ROOT)), "operation": "solve"})
            print("Check passed:", path.relative_to(LESSONS), flush=True)
            continue
        kwargs = {}
        if operation == "matmul_bf16":
            config = next(iter(module.get("CONFIGS_BY_SHAPE", {}).values()), None)
            m = (
                config.group_tile_m * getattr(config, "wave_groups_m", 1)
                if config
                else module.get("BLOCK_M", 16)
            )
            n = (
                config.group_tile_n
                * getattr(config, "wave_groups_n", getattr(config, "wave_groups", 1))
                if config
                else module.get("BLOCK_N", 16)
            )
            k = (
                config.stage_k * getattr(config, "split_k", 1)
                if config
                else module.get("BLOCK_K", 16)
            )
            if config:
                kwargs["config"] = config
            a_cpu = ((torch.arange(m * k).reshape(m, k) % 5) - 2).bfloat16()
            b_cpu = ((torch.arange(k * n).reshape(k, n) % 7) - 3).bfloat16()
            a, b = a_cpu.cuda(), b_cpu.cuda()
            if module.get("RIGHT_LAYOUT") == "column-major":
                b = b.T.contiguous().T
            args = (a, b)
            reference = (a_cpu.float() @ b_cpu.float()).bfloat16()
        elif operation == "decode_expert_palette":
            factors = torch.tensor([0.5, 0.25], device="cuda")
            args = (
                torch.full((2, 8), 0xD5, dtype=torch.uint8, device="cuda"),
                torch.full((2, 1), 0x30, dtype=torch.uint8, device="cuda"),
                module["prepare_palette"](factors),
            )
            pair = torch.tensor([0.375, -0.375]).repeat(8)
            reference = torch.stack((pair * 2, pair)).bfloat16()
        elif operation in ("decode_experts", "project_experts"):
            # Expert 1 uses scale 2 and factor 0.5. Route 1 is masked.
            args = (
                torch.full((2, 3, 8), 0xD2, dtype=torch.uint8, device="cuda"),
                torch.full((2, 3, 1), 0x40, dtype=torch.uint8, device="cuda"),
                torch.tensor([0.25, 0.5], device="cuda"),
                torch.tensor([1, -1, 0], dtype=torch.int32, device="cuda"),
            )
            pair = torch.tensor([1.0, -3.0]).repeat(3, 8)
            reference = torch.stack((pair, pair * 0, pair * 0.5)).bfloat16()
            if operation == "project_experts":
                activations = torch.zeros((3, 16), dtype=torch.bfloat16, device="cuda")
                activations[:, :2] = 1
                args = (*args, activations)
                reference = reference[:, :, :2].float().sum(-1)
        elif operation in ("moe_bf16", "moe_nvfp4"):
            inputs = module["trace_inputs"]()
            args = tuple(tensor.cuda() for tensor in inputs)
            reference = module["reference"](*inputs)
            if "prepare_palette" in module:
                args = (*args[:5], module["prepare_palette"](*args[5:7]), *args[-2:])
        elif operation in (
            "dequantize_scaled",
            "matmul_nvfp4_fp8",
            "matmul_nvfp4_repacked",
            "matmul_nvfp4_packed_dot",
        ):
            packed = torch.full((16, 16), 0x22, dtype=torch.uint8, device="cuda")
            scales = torch.tensor([[0x38, 0x3C]] * 16, dtype=torch.uint8, device="cuda")
            args = (packed, scales, torch.tensor([0.5], device="cuda"))
            if operation == "dequantize_scaled":
                reference = torch.tensor([[0.5] * 16 + [0.75] * 16] * 16).bfloat16()
            else:
                a = torch.ones(16, 32, device="cuda").to(torch.float8_e4m3fn)
                args = (a, *args)
                reference = torch.full((16, 16), 20.0)
                if operation in ("matmul_nvfp4_repacked", "matmul_nvfp4_packed_dot"):
                    args = (a, module["repack_nvfp4_weights"](*args[1:]))
                    reference = reference.bfloat16()
        elif operation == "decode_fp8":
            packed = torch.full((2, 16), 0x91, dtype=torch.uint8, device="cuda")
            scales = torch.full((2, 2), 0x38, dtype=torch.uint8, device="cuda")
            multiplier = torch.ones(1, device="cuda")
            args = (packed, scales, multiplier)
            reference = torch.tensor([0.5, -0.5]).repeat(2, 16).to(torch.float8_e4m3fn)

            def launch(packed, scales, multiplier, *, out=None, decode=launch):
                values, blocks, factor = decode(packed, scales, multiplier, out=out)
                assert blocks is scales and factor is multiplier
                return values

        elif operation == "dequantize_mxfp4":
            # K=1, N=3. Each packed byte has one valid low nibble.
            packed = torch.tensor(
                [[0xF1], [0xF3], [0xF9]], dtype=torch.uint8, device="cuda"
            )
            scales = torch.tensor(
                [[128], [127], [126]], dtype=torch.uint8, device="cuda"
            )
            args = (packed, scales, 1)
            dtype = torch.float8_e4m3fn if "w4a8" in path.parts else torch.bfloat16
            reference = torch.tensor([[1.0], [1.5], [-0.25]], dtype=dtype)
        elif operation in (
            "dequantize_lut",
            "dequantize_scale_reuse",
            "dequantize_scaled_bf16_lut",
        ):
            # The final GPU tile has one complete MXFP4 group.
            k = 1056
            packed = torch.tensor(
                [[0x11], [0x33], [0x99]], dtype=torch.uint8, device="cuda"
            ).repeat(1, k // 2)
            scales = torch.tensor(
                [[128], [127], [126]], dtype=torch.uint8, device="cuda"
            ).repeat(1, k // 32)
            if operation == "dequantize_scaled_bf16_lut":
                args = (module["repack_mxfp4_weights"](packed, scales),)
            elif operation == "dequantize_lut":
                args = (packed, scales, k)
            else:
                args = (packed, scales)
            reference = torch.tensor(
                [[1.0], [1.5], [-0.25]], dtype=torch.bfloat16
            ).repeat(1, k)
        elif operation in (
            "matmul_mxfp4_repacked",
            "matmul_mxfp4_padded_lds",
            "matmul_mxfp4_lanes",
        ):
            m, n, k = 17, 19, 32
            if kernel.name in FIXED_MXFP4:
                m, n, k = module["M"], module["N"], module["K"]
            dtype = torch.float8_e4m3fn if "w4a8" in path.parts else torch.bfloat16
            a = torch.ones((m, k), device="cuda").to(dtype)
            packed = torch.full((n, k // 2), 0x21, device="cuda", dtype=torch.uint8)
            scales = torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8)
            if operation == "matmul_mxfp4_lanes":
                args = (a, module["prepare_lane_weights"](packed, scales))
            elif operation == "matmul_mxfp4_repacked":
                args = (a, module["repack_mxfp4_weights"](packed, scales))
            else:
                args = (a, packed, scales)
            reference = torch.full((m, n), 0.75 * k, dtype=torch.bfloat16)
        elif operation in ("matmul_mxfp4_w4a16", "matmul_mxfp4_w4a8"):
            shape = (32, 1024, 8192)
            m, n, k = shape
            kwargs["config"] = module["default_config"](shape)
            a_cpu = ((torch.arange(m * k).reshape(m, k) % 5) - 2).bfloat16()
            b_cpu = ((torch.arange(k * n).reshape(k, n) % 7) - 3).bfloat16()
            packed_cpu, scales_cpu, dense_cpu = module["quantize_mxfp4"](b_cpu)
            packed, scales = packed_cpu.cuda(), scales_cpu.cuda()
            if operation == "matmul_mxfp4_w4a8":
                a_cpu = a_cpu.to(torch.float8_e4m3fn)
            args = (a_cpu.cuda(), packed, scales)
            reference = (a_cpu.float() @ dense_cpu.float()).bfloat16()
        elif operation in (
            "dequantize_rows",
            "dequantize_words",
            "dequantize_bit_scales",
            "dequantize_scale_group",
        ):
            k = 32
            packed_bytes = k // 2
            packed = torch.tensor(
                [[0x32] * packed_bytes, [0x54] * packed_bytes],
                dtype=torch.uint8,
                device="cuda",
            )
            scales = torch.tensor(
                [[0x38, 0x3C], [0x38, 0x01]], dtype=torch.uint8, device="cuda"
            )
            multiplier = torch.tensor([0.5], dtype=torch.float32, device="cuda")
            args = (packed, scales, multiplier, k)
            reference = torch.tensor(
                [
                    [0.5, 0.75] * 8 + [0.75, 1.125] * 8,
                    [1.0, 1.5] * 8 + [2**-9, 3 * 2**-10] * 8,
                ],
                dtype=torch.bfloat16,
            )[:, :k]
        elif operation in ("dequantize_repacked_weights", "dequantize_lookup"):
            packed, scales, divisor = module["_trace_inputs"]()
            k = packed.shape[1] * 2
            reference = module["_reference_weights"](
                packed, scales, divisor, k, scale_is_divisor=True
            )
            repack = module["repack_nvfp4_weights"]
            if operation == "dequantize_repacked_weights":
                args = (repack(packed.cuda(), scales.cuda()), divisor.cuda())
                kwargs["scale_is_divisor"] = True
            else:
                prepared = repack(
                    packed.cuda(), scales.cuda(), divisor.cuda(), scale_is_divisor=True
                )
                args = (prepared,)
        elif operation == "matmul_nvfp4_padded_lds":
            a = torch.zeros((2, 32), dtype=torch.bfloat16, device="cuda")
            a[0, 16] = 1
            a[1, 15:17] = 1
            packed = torch.tensor(
                [[0x22] * 16, [0x44] * 16], dtype=torch.uint8, device="cuda"
            )
            scales = torch.tensor(
                [[0x38, 0x3C], [0x38, 0x38]],
                dtype=torch.uint8,
                device="cuda",
            )
            multiplier = torch.tensor(0.5, device="cuda")
            args = (a, packed, scales, multiplier)
            reference = torch.tensor([[0.75, 1.0], [1.25, 2.0]], dtype=a.dtype)
        elif operation in ("dequantize_nvfp4", "matmul_nvfp4_w4a16"):
            a, b_packed, b_scales, b_tensor_scale = module["_trace_inputs"]()
            k = a.shape[1]
            operands = (b_packed, b_scales, b_tensor_scale)
            b = module["_reference_b"](*operands, k)
            gpu_operands = tuple(tensor.cuda() for tensor in operands)
            if operation == "dequantize_nvfp4":
                args, reference = (*gpu_operands, k), b
            else:
                args = (a.cuda(), *gpu_operands)
                reference = (a.float() @ b.float()).bfloat16()
        elif operation == "dequantize_mxfp8_vector":
            codes = torch.tensor([0x38] * 31 + [0x01, 0x81], dtype=torch.uint8)
            scales = torch.tensor([127, 119], dtype=torch.uint8)
            args = (codes.cuda(), scales.cuda())
            reference = torch.tensor(
                [1.0] * 31 + [2**-9, -(2**-17)], dtype=torch.bfloat16
            )
        elif operation == "dequantize_mxfp8":
            codes = torch.tensor([[0x38] * 33, [0x3C] * 33], dtype=torch.uint8)
            scales = torch.tensor([[127, 128], [126, 127]], dtype=torch.uint8)
            args = (codes.cuda(), scales.cuda())
            reference = torch.tensor(
                [[1.0] * 32 + [2.0], [0.75] * 32 + [1.5]], dtype=torch.bfloat16
            )
        elif operation == "expand_fp8":
            codes = torch.arange(96, dtype=torch.uint8).reshape(3, 32)
            args = (codes.cuda(),)
            reference = codes.view(torch.float8_e4m3fn).float().bfloat16()
        elif operation == "repack_fp8":
            codes = torch.arange(12 * 192).byte().reshape(12, 192)
            args = (codes.cuda(),)
            reference = codes.view(3, 4, 3, 64).transpose(1, 2)
        elif operation == "matmul_fp8":
            # Distinct channels catch swapped tensor and per-channel scales.
            a = torch.ones((17, 64), dtype=torch.bfloat16, device="cuda")
            b = torch.full((64, 64), 0x3C, dtype=torch.uint8, device="cuda")
            scales = torch.arange(1, 65, device="cuda", dtype=torch.float32) / 64
            args = (a, b, scales)
            reference = (96 * scales.cpu()).bfloat16().repeat(17, 1)
        elif operation == "matmul_mxfp8":
            shape = module["TRACE_SHAPE"]
            m, n, k = shape
            kwargs["config"] = module["CONFIGS_BY_SHAPE"][shape]
            a_cpu = ((torch.arange(m * k).reshape(m, k) % 5) - 2).bfloat16()
            b_cpu = ((torch.arange(k * n).reshape(k, n) % 7) - 3).bfloat16()
            encode = module["quantize_mxfp8"]
            a, a_scales, dense_a = encode(a_cpu.T)
            b, b_scales, dense_b = encode(b_cpu)
            args = (
                a.T.contiguous().cuda(),
                b.cuda(),
                a_scales.T.contiguous().cuda(),
                b_scales.cuda(),
            )
            reference = (dense_a.T.float() @ dense_b.float()).bfloat16()
        elif path.parent.name in source_cases:
            count, dtype = source_cases[path.parent.name]
            source = torch.arange(count, dtype=dtype, device="cuda")
            if operation in ("add_fragments", "vector_add"):
                args = (source, source * 2)
            else:
                args = (source,)
            reference = None
        else:
            args, reference = (), None
        result = launch(*args, **kwargs)
        c = torch.full_like(result, -99)
        assert launch(*args, out=c, **kwargs) is c, path
        torch.cuda.synchronize()
        torch.testing.assert_close(result, c, rtol=0, atol=0)
        if reference is not None:
            atol = 0 if reference.dtype == torch.float8_e4m3fn else 0.001
            torch.testing.assert_close(result.cpu(), reference, rtol=0, atol=atol)
        wrong = torch.empty_like(c, dtype=torch.float64)
        try:
            launch(*args, out=wrong, **kwargs)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(f"Invalid output dtype accepted: {path}")
        rows.append(
            {
                "file": str(path.relative_to(ROOT)),
                "operation": operation,
                "shape": list(result.shape),
            }
        )
        print("API passed:", path.parent.relative_to(LESSONS), flush=True)
    return rows


def practice_checks(output, skipped=()):
    rows = []
    paths = {*LESSONS.rglob("practice*.py"), *LESSONS.rglob("layout_practice.py")}
    for path in sorted(paths):
        if "results" in path.parts or not supported_on_device(path):
            continue
        if path in skipped:
            print(
                "Skipping in-progress practice:", path.relative_to(LESSONS), flush=True
            )
            continue
        source = path.read_text()
        holes = unfinished(source)
        runs = [("practice", source, bool(holes))]
        if holes:
            solution_name = (
                "layout_solution.py"
                if path.name == "layout_practice.py"
                else "solution.py"
            )
            solution = path.with_name(solution_name).read_text()
            runs.append(("completed", complete_practice(source, solution), False))
        for kind, text, expects_unfinished in runs:
            relative = path.relative_to(ROOT)
            label = "-".join(relative.parts[1:]).replace(".py", "") + "-" + kind
            log = output / (label + ".log")
            run_dir = path.parent
            with tempfile.NamedTemporaryFile(
                "w", prefix="_style_check_", suffix=".py", dir=path.parent
            ) as temp:
                temp.write(text)
                temp.flush()
                if expects_unfinished:
                    command = [sys.executable, temp.name]
                    if "13-matmul" in path.parts:
                        command.append("--check-only")
                else:
                    command = [
                        sys.executable,
                        "-c",
                        f'import runpy;runpy.run_path({temp.name!r},run_name="__main__",init_globals={{"_COURSE_CHECK_ONLY":True}})',
                    ]
                    # Check the two-part repack exercise with a temporary completed
                    # prerequisite. The learner's files stay in their original state.
                    prerequisite = path.with_name("practice-repack.py")
                    if path.name == "practice.py" and prerequisite.is_file():
                        run_dir = output / label
                        run_dir.mkdir(exist_ok=True)
                        (run_dir / prerequisite.name).write_text(
                            complete_practice(
                                prerequisite.read_text(),
                                path.with_name("solution.py").read_text(),
                            )
                        )
                with log.open("w") as stream:
                    result = subprocess.run(
                        command,
                        cwd=run_dir,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        timeout=180,
                        check=False,
                    )
            passed = (
                (result.returncode != 0 and "Practice not finished:" in log.read_text())
                if expects_unfinished
                else result.returncode == 0
            )
            rows.append(
                {
                    "file": str(relative),
                    "mode": kind,
                    "unfinished_expected": expects_unfinished,
                    "passed": passed,
                    "exit_code": result.returncode,
                    "log": log.name,
                }
            )
            print(
                "Practice passed:" if passed else "Practice FAILED:",
                relative,
                kind,
                flush=True,
            )
    assert all(row["passed"] for row in rows), "Inspect the practice logs"
    return rows


def main():
    from sync_matmul_configs import sync_configs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", action="store_true", help="Check each public solution API on GPU"
    )
    parser.add_argument(
        "--practices",
        action="store_true",
        help="Check starters and temporary completions",
    )
    parser.add_argument(
        "--skip-practice",
        action="append",
        type=Path,
        default=[],
        help="skip an in-progress practice script (repeatable)",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    sync_configs(check=True)
    with contextlib.ExitStack() as stack:
        output = args.output or Path(
            stack.enter_context(tempfile.TemporaryDirectory(prefix="lesson-style-"))
        )
        output.mkdir(parents=True, exist_ok=True)
        report = {"structure": structure()}
        if args.gpu:
            report["public_api"] = public_api_checks()
        if args.practices:
            report["practices"] = practice_checks(
                output, {path.resolve() for path in args.skip_practice}
            )
        (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
        print("Lesson style checks passed.", flush=True)


if __name__ == "__main__":
    main()
