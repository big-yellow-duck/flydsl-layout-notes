"""Load the previous vLLM backend side by side, checking every file digest."""

import atexit
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

from measure import launch
from sweep import HERE, backend


@cache
def baseline():
    with (HERE / "samples.jsonl").open() as f:
        expected = json.loads(next(f))["files"]
    if backend(launch) == expected:
        return launch
    # The worktree is never patched. Keep the temporary module available
    # for FlyDSL's source inspection throughout capture and replay.
    root = Path(tempfile.mkdtemp(prefix="moe-selector-"))
    atexit.register(shutil.rmtree, root)
    folder = root / "previous_rdna3"
    folder.mkdir()
    origin = Path(os.environ.get("NVFP4_BASE", Path(launch.__file__).parent))
    for filename in expected:
        shutil.copyfile(origin / filename, folder / filename)
    if "NVFP4_BASE" not in os.environ:
        subprocess.run(
            ["git", "apply", "--no-index", str(HERE / "previous.patch")],
            cwd=folder,
            check=True,
        )
    sys.path.insert(0, str(root))
    try:
        old = importlib.import_module("previous_rdna3.launch")
    finally:
        sys.path.pop(0)
    assert backend(old) == expected
    return old
