"""Build an isolated APU worker tree while preserving all other target selectors.

Run from the shape study using its Pixi Python. Files named in --tables
override the corresponding graph-only routes for this candidate.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bundle

BASE = HERE / "runs/dec31/rdna-bf16.zip"
PREFIX = "lab1151/rdna_linear/"
BASE_SHA = "234e1d2f183483de6b7b82ed989b774e6760e2159e906f242efd2582e5a265cb"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect(tables):
    assert digest(BASE.read_bytes()) == BASE_SHA
    with ZipFile(BASE) as archive:
        previous = {
            k.removeprefix("rdna-bf16/"): archive.read(k) for k in archive.namelist()
        }
    files = bundle.collect()
    assert len(tables) == len({t.name for t in tables})
    for path in tables:
        assert path.name in bundle.TABLES and "eager" not in path.name
        files[PREFIX + path.name] = bundle.active_table(path, "1151")
    for path in files.keys() | previous.keys():
        if path.startswith(("lab1100/", "lab1201/")) or path.endswith(
            "eager_routes.json"
        ):
            assert files.get(path) == previous.get(path), path
    delta = {
        name: digest(data)
        for name, data in files.items()
        if name != "SHA256SUMS" and data != previous.get(name)
    }
    files["SHA256SUMS"] = "".join(
        f"{digest(data)}  {name}\n"
        for name, data in sorted(files.items())
        if name != "SHA256SUMS"
    ).encode()
    return files, delta


def build(output, tables):
    assert not output.exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    files, delta = collect(tables)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "candidate"
        for name, data in files.items():
            target = path / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        subprocess.run(
            ["sha256sum", "--quiet", "--check", "SHA256SUMS"], cwd=path, check=True
        )
        env = {
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "ROCR_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "CUDA_VISIBLE_DEVICES": "",
        }
        subprocess.run(
            [sys.executable, "-I", "-B", "verify_routes.py"],
            cwd=path,
            env=env,
            check=True,
        )
        path.rename(output)
    with output.with_name(output.name + ".manifest.json").open("x") as f:
        json.dump(
            {
                "control": BASE_SHA,
                "changes": delta,
                "package": digest(files["SHA256SUMS"]),
            },
            f,
            sort_keys=True,
            indent=2,
        )
        f.write("\n")
    print(output, len(delta), "members changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tables", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    build(args.output.resolve(), args.tables)
