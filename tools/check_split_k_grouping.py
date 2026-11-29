"""Check actual split-K launch order, GEMM results, and workspace reuse on GPU.

Run: pixi run python tools/check_split_k_grouping.py
Temporary copies record each kernel's own block mapping after its final tile-ID
assignment. The production mapping is exercised without duplicating its layout.
"""

import ast
import runpy
import tempfile
from dataclasses import fields
from operator import floordiv
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
LESSONS = (
    "09-split-k",
    "10-wave-local-tiles",
    "10a-synchronization-scope",
    "10b-cache-policy",
    "10c-k-unrolling",
    "12-operand-paths",
)


def instrument(source, independent_waves):
    tree = ast.parse(source)
    kernel = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_matmul_bf16"
    )
    tile_id = "flat_group_id" if independent_waves else "flat_block_id"
    assignment = next(
        node
        for node in kernel.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == tile_id
            for target in node.targets
        )
    )
    if independent_waves:
        logical_id = "(fx.block_idx.x * WAVE_GROUPS + wave_group)"
        local_thread = "thread_id_in_wave_group"
        workspace_size = "fx.size(output_group_layout).to_py_value() * SPLIT_K * GROUP_TILE_M * GROUP_TILE_N"
        output_row, output_col = "output_group_row", "output_group_col"
    else:
        logical_id = "fx.block_idx.x"
        local_thread = "fx.thread_idx.x"
        workspace_size = "tiles_m * tiles_n * SPLIT_K * BLOCK_M * BLOCK_N"
        output_row, output_col = "block_row", "block_col"
    recording = f"""
    # Extra test-only storage follows the production partial workspace.
    record_base = {workspace_size} + {logical_id} * 4
    if {local_thread} == 0:
        partials[record_base] = fx.Float32({output_row})
        partials[record_base + 1] = fx.Float32({output_col})
        partials[record_base + 2] = fx.Float32(split_id)
        partials[record_base + 3] = fx.Float32({tile_id})
"""
    lines = source.splitlines(keepends=True)
    lines.insert(assignment.end_lineno, recording)
    return "".join(lines)


def check(module, config):
    m, n, k = 4 * config.group_tile_m, 2 * config.group_tile_n, 384
    shape = (m, n, k)
    module["validate_config"](config, shape)
    # Test-only recording storage is passed to the private JIT bridge so even
    # unsplit probes can record IDs without adding production workspace.
    run = module["_launch_matmul_bf16"]
    fields_by_parameter = {
        "BLOCK_M": "group_tile_m",
        "BLOCK_N": "group_tile_n",
        "BLOCK_K": "stage_k",
        "GROUP_TILE_M": "group_tile_m",
        "GROUP_TILE_N": "group_tile_n",
        "STAGE_K": "stage_k",
        "WAVES_M": "waves_per_group_m",
        "WAVES_N": "waves_per_group_n",
        "GROUP_M": "traversal_group_m",
        "SPLIT_K": "split_k",
        "WAVE_GROUPS": "wave_groups",
        "WAVE_GROUPS_M": "wave_groups_m",
        "WAVE_GROUPS_N": "wave_groups_n",
        "SYNC_MODE": "sync_mode",
        "K_UNROLL": "k_unroll",
        "RIGHT_CACHE_MODIFIER": "right_cache_modifier",
        "LEFT_CACHE_MODIFIER": "left_cache_modifier",
        "LEFT_IN_REGISTERS": "left_in_registers",
    }
    tuning = {
        name: getattr(config, field)
        for name, field in fields_by_parameter.items()
        if name in run.func.__annotations__
    }
    tiles_m, tiles_n = floordiv(m, config.group_tile_m), floordiv(n, config.group_tile_n)
    logical_blocks = tiles_m * tiles_n * config.split_k
    partial_count = logical_blocks * config.group_tile_m * config.group_tile_n
    counter_count = (
        tiles_m * tiles_n * getattr(config, "compute_threads", config.threads)
    )
    storage = torch.full(
        (partial_count + logical_blocks * 4 + 16,),
        -777,
        dtype=torch.float32,
        device="cuda",
    )
    partials = storage[:-16]
    counters = torch.zeros(counter_count + 16, dtype=torch.int32, device="cuda")
    counters[-16:] = -123
    output = torch.full((m * n + 16,), -99, dtype=torch.bfloat16, device="cuda")
    c = output[:-16].view(m, n)
    generator = torch.Generator().manual_seed(20261112)
    a_cpu = torch.randn(m, k, generator=generator).to(torch.bfloat16)
    b_cpu = torch.randn(k, n, generator=generator).to(torch.bfloat16)
    a, b = a_cpu.cuda(), b_cpu.cuda()
    reference = (a_cpu.float() @ b_cpu.float()).to(torch.bfloat16)
    gm, gn = getattr(config, "wave_groups_m", 1), getattr(config, "wave_groups_n", 1)
    physical_m, physical_n = floordiv(tiles_m, gm), floordiv(tiles_n, gn)
    width = min(config.traversal_group_m, physical_m)
    # Independent specification: grouped physical blocks, then wave rows/columns.
    expected = torch.tensor(
        [
            (row, col, split, row * tiles_n + col)
            for first_row in range(0, physical_m, width)
            for physical_col in range(physical_n)
            for split in range(config.split_k)
            for physical_row in range(first_row, first_row + width)
            for wave_row in range(gm)
            for wave_col in range(gn)
            for row, col in [
                (physical_row * gm + wave_row, physical_col * gn + wave_col)
            ]
        ],
        dtype=torch.float32,
    )
    assert len(set(map(tuple, expected[:, :3].tolist()))) == logical_blocks
    for sign in (1, -1, 1):
        a.copy_(a_cpu * sign)
        c.fill_(float("nan"))
        run(a, b, c, partials, counters[:-16], *shape, **tuning)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            c.cpu(), reference * sign, rtol=0.016, atol=0.03125
        )
        actual = partials[partial_count:].view(logical_blocks, 4).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.all(output[-16:] == -99).item(), "Output sentinel changed"
        assert torch.all(storage[-16:] == -777).item(), "Partial sentinel changed"
        assert torch.all(counters[:-16] == 0).item(), "Counters not reset"
        assert torch.all(counters[-16:] == -123).item(), "Counter sentinel changed"


def main():
    torch.set_num_threads(1)
    total = 0
    for name in LESSONS:
        folder = ROOT / "lessons/01-gpu-programming/13-matmul" / name
        with tempfile.NamedTemporaryFile(
            mode="w", prefix="_grouping_probe_", suffix=".py", dir=folder
        ) as temp:
            temp.write(
                instrument((folder / "solution.py").read_text(), name != "09-split-k")
            )
            temp.flush()
            module = runpy.run_path(temp.name)
            supported = {field.name for field in fields(module["Config"])}
            for traversal_group_m, split_k, wave_groups_m, wave_groups_n in (
                (1, 2, 1, 1),
                (2, 1, 1, 1),
                (2, 2, 1, 2),
                (2, 4, 2, 1),
                (8, 2, 2, 2),
            ):
                kwargs = {
                    "group_tile_m": 16,
                    "group_tile_n": 64,
                    "stage_k": 32,
                    "waves_per_group_m": 1,
                    "waves_per_group_n": 1,
                    "traversal_group_m": traversal_group_m,
                    "split_k": split_k,
                }
                if "wave_groups_m" in supported:
                    kwargs["wave_groups_m"] = wave_groups_m
                    kwargs["wave_groups_n"] = wave_groups_n
                if "k_unroll" in supported:
                    kwargs["k_unroll"] = 2
                modes = (False, True) if "left_in_registers" in supported else (None,)
                for mode in modes:
                    if mode is not None:
                        kwargs["left_in_registers"] = mode
                    config = module["Config"](**kwargs)
                    check(module, config)
                    total += 1
            print(
                "Grouped launch order, GEMM, and workspace checks passed:",
                name,
                flush=True,
            )
    print(f"All {total} grouped split-K cases passed.")


if __name__ == "__main__":
    main()
