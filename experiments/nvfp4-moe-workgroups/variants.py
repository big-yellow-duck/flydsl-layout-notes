"""Read retained lessons, or recover an exact experiment from its source delta."""

import gzip
import hashlib
import json
import subprocess
import tempfile
from functools import cache
from pathlib import Path

from grid import HERE

LESSONS = (
    HERE.parents[1] / "lessons/01-gpu-programming/17-quantized-moe/nvfp4/rdna3/w4a16"
)
# The archived patches and timing hashes refer to the six-schedule baseline.
BASE = HERE / "results/lesson11.py"
FINAL = LESSONS / "12-tuned-dispatch/solution.py"
MEASURED = HERE / "results/lesson12.py"


def sha(data):
    return hashlib.sha256(data).hexdigest()


@cache
def history():
    with gzip.open(HERE / "results/history.json.gz", "rt") as file:
        return json.load(file)


@cache
def source(label):
    if label == "11":
        return BASE.read_text()
    if label == "12":
        return MEASURED.read_text()
    book = history()
    hashes = {
        run["sources"][label]
        for run in book["runs"].values()
        if label in run["sources"]
    }
    patch = book["patches"][label].replace("+++ trial.py\n", "+++ lesson11.py\n", 1)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "lesson11.py"
        path.write_bytes(BASE.read_bytes())
        subprocess.run(
            ["git", "apply", "--no-index", "--whitespace=nowarn", "-p0", "-"],
            input=patch,
            text=True,
            cwd=folder,
            check=True,
        )
        code = path.read_text()
    assert {sha(code.encode())} == hashes, label
    return code
