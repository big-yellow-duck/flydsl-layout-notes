"""Load the pinned AITER pruned planner without importing its GPU runtime."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
from dataclasses import asdict, fields, replace
from itertools import islice, product
from pathlib import Path
from types import SimpleNamespace

PR_COMMIT = "fefed2a4dc1e533cdea5e3cc7ad6e1fc2c4c7c33"


def _tuner(aiter: Path):
    """Load the tuner source from *aiter*, without invoking its CLI or GPU."""
    path = aiter / "op_tests/tuners/tune_mxfp4_w4a16.py"
    # Import only the planner definitions: top-level tuner imports include GPU
    # runtimes and are intentionally not needed for this CPU-only adapter.
    config_spec = importlib.util.spec_from_file_location(
        "aiter_mxfp4_config", aiter / "aiter/ops/flydsl/gemm_mxfp4_w4a16_config.py"
    )
    assert config_spec and config_spec.loader
    config = importlib.util.module_from_spec(config_spec)
    config_spec.loader.exec_module(config)
    source = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {
        "_GEOMETRY",
        "_SCHEDULE",
        "_TRAVERSAL",
        "_MAX_TRAVERSAL",
        "_WAVE_PAIRS",
        "_LEFT_CACHE",
        "_RIGHT_CACHE",
        "_GATE_UP_NK",
        "_GATE_UP_PROFILES",
        "_MLP_DOWN_NK",
        "_MLP_DOWN_SMALL_M",
        "_MLP_DOWN_COMMON",
        "_MLP_DOWN_PROFILES",
        "_ceildiv",
        "_traversal_widths",
        "_legal_geometries",
        "_pruned_strategies",
        "_cache_candidates",
        "_phase_summary",
        "_pruned_phases",
    }

    def node_name(node):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            return node.name
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            return target.id if isinstance(target, ast.Name) else None
        return None

    nodes = [node for node in source.body if node_name(node) in wanted]
    env = {
        "product": product,
        "islice": islice,
        "replace": replace,
        "MXFP4W4A16Config": config.MXFP4W4A16Config,
        "validate_config": config.validate_config,
        "_CONFIG_FIELDS": [field.name for field in fields(config.MXFP4W4A16Config)],
        "gemm": SimpleNamespace(
            select_mxfp4_w4a16_config=config.select_mxfp4_w4a16_config
        ),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)  # noqa: S102 -- planner definitions from the verified PR checkout
    return SimpleNamespace(**{name: env[name] for name in wanted if name in env})


def _assert_commit(aiter: Path) -> str:
    commit = subprocess.check_output(
        ["git", "-C", str(aiter), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != PR_COMMIT:
        raise RuntimeError(f"AITER checkout is {commit}, expected {PR_COMMIT}")
    return commit


def phases(
    aiter_path, shape, lesson_id, pack_channels, history, lesson, *, cache_finalists=32
):
    """Yield compatible candidates; the caller fills the PR history between phases."""
    aiter = Path(aiter_path).resolve()
    _assert_commit(aiter)
    tuner = _tuner(aiter)
    args = SimpleNamespace(axes={}, cache_finalists=cache_finalists)
    identity = {"gfx": "gfx1151", "cu_count": 40}
    for phase, _, configs, _ in tuner._pruned_phases(shape, history, args, identity):
        compatible = []
        for pr_config in configs:
            values = asdict(pr_config)
            if lesson_id == 5:
                if values.pop("right_in_registers"):
                    continue
                values["midpoint_boundary"] = True
            cfg = lesson["Config"](**values)
            try:
                if lesson_id == 5:
                    lesson["validate_config"](cfg, shape, pack_channels)
                else:
                    lesson["validate_config"](cfg, shape)
            except ValueError:
                continue
            compatible.append((pr_config, asdict(cfg)))
        yield phase, compatible
