"""Build isolated copies of the recorded kernels and replay the comparisons."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BASE = "8d57d39621bccca6283f978c4d7c0a815c0547c2"
SOURCE = (
    "lessons/01-gpu-programming/14-quantized-matmul/nvfp4/rdna4/w4a8/01-fused-matmul"
)
TRIALS = {
    "arithmetic": ("screen", "column", "pairs", "early"),
    "staging": ("screen", "double", "offset", "cache2", "cache4"),
    "retune": ("retune",),
    "confirm": ("confirm",),
    "final": ("screen", "narrow", "single"),
}


def original_wmma(step=7):
    """Rebuild a measured WMMA lesson before copy width became automatic."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "solution.py"
        target.write_bytes(
            subprocess.check_output(
                ["git", "show", f"{BASE}:{SOURCE}/solution.py"], cwd=REPO
            )
        )
        for i in (1, 4, 5, 6, 7):
            subprocess.run(
                [
                    "git",
                    "apply",
                    "--unidiff-zero",
                    "--no-index",
                    "-p0",
                    str(ROOT / "auto-width/course" / f"v{i}.patch"),
                ],
                cwd=tmp,
                check=True,
            )
            if i == step:
                return target.read_text()
    raise ValueError(step)


def build(folder):
    for name in ("solution.py", "tune.py"):
        source = subprocess.check_output(
            ["git", "show", f"{BASE}:{SOURCE}/{name}"], cwd=REPO
        )
        (folder / name).write_bytes(source)
    for patch in sorted((ROOT / "patches").glob("*.patch")):
        name = patch.stem
        target = folder / f"{name}.py"
        shutil.copy(folder / "solution.py", target)
        delta = patch.read_text().replace("--- solution.py", f"--- {name}.py", 1)
        subprocess.run(
            ["git", "apply", "--unidiff-zero", "-p0"],
            input=delta,
            text=True,
            cwd=folder,
            check=True,
        )
        # Keep code objects distinct when two equivalent kernels share a process.
        target.write_text(
            target.read_text().replace("_rdna4_nvfp4_wmma", f"_rdna4_nvfp4_wmma_{name}")
        )
    for script in ("screen", "retune", "confirm"):
        shutil.copy(ROOT / f"{script}.py", folder)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        build(folder)
        for key in sys.argv[1:] or TRIALS:
            script, *variants = TRIALS[key]
            env = os.environ.copy()
            if key == "final":
                env["ROWS"] = "128 512 4096 8192"
            subprocess.run(
                [
                    sys.executable,
                    folder / f"{script}.py",
                    ROOT / "results" / f"{key}.csv",
                    *variants,
                ],
                check=True,
                cwd=folder,
                env=env,
            )


if __name__ == "__main__":
    main()
