"""Compile and run all worked lessons and focused divide tutorials on the GPU.

Run: pixi run python examples/layout_walkthrough.py
"""

import runpy
import sys
from pathlib import Path


def supports_lesson(path, arch):
    if "rdna4" in path.parts or path.parent.name in {
        "17-native-transposed-b",
        "18-wave-dot",
    }:
        return arch == "gfx1201"
    if "rdna3" in path.parts:
        if "fp8" in path.parts:
            return arch.startswith("gfx11")
        return arch in ("gfx1151", "gfx1152")
    if "16-attention" in path.parts and (
        "04-wmma-paged-decode" in path.parts or "05-inkling-relative-bias" in path.parts
    ):
        return arch.startswith("gfx11")
    return True


def main():
    import torch

    lessons = Path(__file__).resolve().parents[1] / "lessons"
    arch = torch.cuda.get_device_properties().gcnArchName.split(":")[0]
    solutions = sorted(
        path for path in lessons.rglob("*solution.py") if supports_lesson(path, arch)
    )
    for solution in solutions:
        print(f"{solution.parent.relative_to(lessons)}:", flush=True)
        # Match direct script execution for lesson-local imports.
        sys.path.insert(0, str(solution.parent))
        try:
            runpy.run_path(
                str(solution),
                run_name="__main__",
                init_globals={"_COURSE_CHECK_ONLY": True},
            )
        finally:
            sys.path.pop(0)
    print(
        f"All {len(solutions)} compatible native FlyDSL solutions passed on {torch.cuda.get_device_name()}."
    )


if __name__ == "__main__":
    main()
