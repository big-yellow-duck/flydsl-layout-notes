"""Run the existing ISA or GPU screen with only the private kernel added."""

from importlib import import_module
from pathlib import Path
import runpy
import sys


def main():
    target = sys.argv.pop(1)
    if target not in ("isa", "explore", "evaluate"):
        raise ValueError(target)
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    package = ("lab1151." if target == "isa" else "") + "rdna_linear"
    module = import_module(package + ".ops")
    kernels = import_module(package + ".wave_k")
    module.KERNELS["wave_k"] = (kernels.WaveK, kernels.matmul_wave_k)
    runpy.run_path(str(root / (target + ".py")), run_name="__main__")


if __name__ == "__main__":
    main()
