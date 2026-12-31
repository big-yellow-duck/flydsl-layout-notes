"""Build and verify an RDNA BF16 extension ZIP. Omit --output for a dry run."""

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
ARCHES = ("1100", "1151", "1201")
TABLES = (
    "routes.json",
    "eager_routes.json",
    "functional_routes.json",
    "functional_eager_routes.json",
    "mm_routes.json",
    "mm_eager_routes.json",
    "logits_routes.json",
    "logits_eager_routes.json",
    "capped_routes.json",
    "capped_eager_routes.json",
    "gdn_pair_routes.json",
    "qsa_pair_routes.json",
    "hc_routes.json",
    "hc_eager_routes.json",
    "shared_routes.json",
    "shared_wmma_routes.json",
    "shared_ordered_routes.json",
    "shared_gate4_routes.json",
)
SHARED = ("__init__.py", "kernels.py", "packed.py", "wide.py", "ordered.py", "gate4.py")
HC = (
    "__init__.py",
    "plans.py",
    "dot.py",
    "wmma.py",
    "split.py",
    "validated.py",
    "subwave.py",
    "hc_e114ba7582b9.patch",
)
INTEGRATION = (
    "backend.py",
    "test_backend.py",
    "__init__.py",
    "bench_heads.py",
    "cache_check.py",
    "smoke.py",
    "test_selector.py",
    "README.md",
    "inkling.patch",
    "inkling2.patch",
    "dspark.patch",
    "inkling_logits.py",
    "inkling_logits.patch",
    "gdn.patch",
    "qsa.patch",
    "gdn.py",
    "gdn_smoke.py",
    "test_gdn.py",
    "hc.py",
    "hc.patch",
    "test_hc.py",
    "hc_smoke.py",
    "shared.py",
    "shared.patch",
    "test_shared.py",
    "shared_smoke.py",
)
USAGE = """# RDNA BF16 worker extension

Use the extracted directory as the working directory. Keep the Python files
on disk so FlyDSL can read the kernel source. Use a compatible ROCm environment
with PyTorch, FlyDSL and vLLM installed. The development setup used PyTorch
2.13 or 2.14, FlyDSL 0.5.5 and vLLM with the worker initialization hook.

```bash
sha256sum -c SHA256SUMS
python -I -B verify_routes.py
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m integration.backend gfx1201
python -m integration.backend gfx1201 --operation shared_mlp --shape 4 512 2048 2048
```

The verification script checks the CPU-side launch geometry and cache reuse,
resolves the configurations and runs the dispatcher tests without GPU access.
In a separate process on an idle target GPU, run
`python -m integration.smoke --compile`. Add the argument
`--worker-extension-cls integration.RDNAWorker` to your vLLM command.
Keep the extracted directory on every worker's Python path.

Read [the public API and epilogue guards](integration/README.md#public-api-and-epilogue-guards)
before selecting an operation. The graph and eager tables are independent.
Read [the worker guide](integration/README.md) for call sites, graph warmup,
separate eager tables, optional Inkling patches and the LM-head benchmark.
The [shape list](sweep_shapes.csv) is per rank. No model files are included.
See [source notices](NOTICE.md).
"""
NOTICE = """# Source notices

The optional integration/inkling.patch, integration/inkling2.patch,
integration/dspark.patch, integration/gdn.patch, integration/qsa.patch, integration/hc.patch,
integration/shared.patch and integration/inkling_logits.patch
contain context from vLLM and show modifications to direct matrix calls.
Copyright contributors to the vLLM project. SPDX-License-Identifier: Apache-2.0.
The license text is included in [LICENSE-vllm](LICENSE-vllm).

Kernel modules in lab1100, lab1151 and lab1201 include adaptations of
flydsl-layout-notes/experiments/rdna4-bf16-skinny at c9e4585. The source
checkout did not include a separate license for those notes. The vLLM
license above applies to the vLLM material. This archive supplies no
additional license grant. FlyDSL, PyTorch and vLLM are separate dependencies.
"""


def read_file(path):
    if path.resolve() != path.absolute() or not path.is_file():
        raise ValueError(f"Expected regular file at {path}")
    return path.read_bytes()


def modules(package, *extra):
    """Follow relative imports from the explicitly selected runtime modules."""
    pending = {"__init__", "ops", *extra}
    files = {}
    while pending:
        name = pending.pop()
        if name in files:
            continue
        path = package / (name + ".py")
        files[name] = read_file(path)
        for node in ast.walk(ast.parse(files[name], filename=str(path))):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            local = [node.module] if node.module else [n.name for n in node.names]
            if node.level != 1 or any(not m.isidentifier() for m in local):
                raise ValueError(f"Review new relative dependency in {path}")
            pending.update(local)
    return {name + ".py": data for name, data in files.items()}


def unique(pairs):
    values = dict(pairs)
    if len(pairs) != len(values):
        raise ValueError("Duplicate route key or configuration field")
    return values


def active_table(path, arch):
    table = json.loads(read_file(path), object_pairs_hook=unique)
    if not isinstance(table, dict):
        raise TypeError(f"Invalid route table at {path}")
    active = {}
    for key, spec in table.items():
        length = (
            6 if path.name in ("gdn_pair_routes.json", "qsa_pair_routes.json") else 4
        )
        match = re.fullmatch(rf"gfx(\d+)(?:/[1-9]\d*){{{length}}}", key)
        if not match or match[1] not in ARCHES:
            raise ValueError(f"Invalid route in {path}: {key!r}")
        if match[1] == arch:
            active[key] = spec
    if len(active) != len(table):
        print(
            f"{path.parent.parent.name}/{path.name} omitted {len(table) - len(active)} inactive keys"
        )
    return (
        json.dumps(active, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def collect(root=ROOT):
    files = {
        "README.md": USAGE.encode(),
        "NOTICE.md": NOTICE.encode(),
        "LICENSE-vllm": read_file(root.parent / "worker" / "LICENSE-vllm"),
        "sweep_shapes.csv": read_file(root / "tuning_shapes.csv"),
        "verify_routes.py": read_file(root / "verify_routes.py"),
        "preflight.py": read_file(root / "preflight.py"),
    }
    for name in INTEGRATION:
        member = "integration/" + name
        data = read_file(root / member)
        if name == "README.md":
            # Point at the user's own checkout, without broken workspace links.
            data = re.sub(
                rb"\[([^\]]+)\]\(\.\./fp32_head/([^)]+)\)",
                rb"\1 (`fp32_head/\2`)",
                data,
            )
            data = re.sub(
                rb"\[([^\]]+)\]\(\.\./\.\./vllm-rdna3-nvfp4/([^)]+)\)",
                rb"\1 (`\2`)",
                data,
            )
            data = data.replace(
                b"python -m integration.bench_heads runs/heads-1",
                b"mkdir -p runs\npython -m integration.bench_heads runs/heads-1",
            )
        files[member] = data
    for name in SHARED:
        files["shared_mlp/" + name] = read_file(root / "shared_mlp" / name)
    for name in HC:
        files["hc_gated/" + name] = read_file(root / "hc_gated" / name)
    for name, data in modules(root / "fp32_head", "softcap").items():
        files["fp32_head/" + name] = data
    for arch in ARCHES:
        prefix = f"lab{arch}/rdna_linear/"
        package = root / prefix
        extras = ("paired",) if arch in ("1100", "1201") else ()
        for name, data in modules(package, *extras).items():
            files[prefix + name] = data
        unexpected = {p.name for p in package.glob("*routes.json")} - set(TABLES)
        if unexpected:
            raise ValueError(
                f"Unreviewed route tables in {prefix}: {sorted(unexpected)}"
            )
        for name in TABLES:
            path = package / name
            if name == "routes.json" or path.exists():
                files[prefix + name] = active_table(path, arch)
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(files[path]).hexdigest()}  {path}\n" for path in sorted(files)
    ).encode()
    return files


def pack(path, files):
    with ZipFile(path, "x") as archive:
        for name, data in sorted(files.items()):
            member = ZipInfo("rdna-bf16/" + name)
            member.external_attr = 0o100644 << 16
            archive.writestr(member, data, compress_type=ZIP_DEFLATED)


def build(output=None):
    with tempfile.TemporaryDirectory() as staging:
        path = Path(staging) / "candidate.zip"
        pack(path, collect())
        with ZipFile(path) as archive:
            archive.extractall(staging)
        cwd = Path(staging) / "rdna-bf16"
        env = dict(
            os.environ,
            HOME=staging,
            XDG_CACHE_HOME=staging,
            TMPDIR=staging,
            TORCHINDUCTOR_CACHE_DIR=staging,
        )
        subprocess.run(
            [sys.executable, "-I", "-B", "verify_routes.py"],
            cwd=cwd,
            env=env,
            check=True,
        )
        data = path.read_bytes()
        print(f"Verified {len(data)} bytes, SHA256 {hashlib.sha256(data).hexdigest()}")
        if output is not None:
            with output.open("xb") as destination:
                destination.write(data)
            print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o", "--output", type=Path, help="Write a verified ZIP to a new file"
    )
    build(parser.parse_args().output)
