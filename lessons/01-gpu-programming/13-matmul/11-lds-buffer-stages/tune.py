"""Compare BF16 LDS buffer depths at matched geometry."""

import runpy
from pathlib import Path

import solution

HERE = Path(__file__).resolve().parent
HELPER = runpy.run_path(str(HERE.parent / "10-wave-local-tiles/measure.py"))


if __name__ == "__main__":
    HELPER["main"](vars(solution), HERE, "11")
