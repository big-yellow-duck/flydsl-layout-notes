"""Compare the single feature taught in lesson 10."""

from pathlib import Path

import measure
import solution

HERE = Path(__file__).resolve().parent
MODULE = vars(solution)


def compare(config, shape, timing="graph-host", *, matmul=None):
    return measure.compare(MODULE, config, shape, "10", timing, matmul=matmul)


if __name__ == "__main__":
    measure.main(MODULE, HERE, "10")
