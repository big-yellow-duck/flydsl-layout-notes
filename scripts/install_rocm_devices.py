"""Install the device extras for the ROCm and PyTorch versions locked by Pixi."""

import subprocess
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, requires
from pathlib import Path

from packaging.requirements import Requirement


def detect_targets(topology):
    targets = set()
    for properties in topology.glob("*/properties"):
        for line in properties.read_text().splitlines():
            key, _, value = line.partition(" ")
            if key == "gfx_target_version" and int(value):
                major, remainder = divmod(int(value), 10000)
                minor, stepping = divmod(remainder, 100)
                targets.add(f"gfx{major}{minor:x}{stepping:x}")
    return sorted(targets)


def main():
    targets = detect_targets(Path("/sys/class/kfd/kfd/topology/nodes"))
    if not targets:
        print("Pixi: no AMD GPU found in KFD topology. Skipping ROCm device wheels.", file=sys.stderr)
        return

    packages = set()
    for package in ("rocm", "torch"):
        try:
            requirements = [Requirement(entry) for entry in requires(package)]
        except PackageNotFoundError:
            # Pixi runs activation scripts before installing PyPI dependencies,
            # so a fresh environment has no ROCm/PyTorch metadata yet. The next
            # activation installs the device wheels.
            print(
                "Pixi: ROCm and PyTorch are not installed yet. "
                "Skipping ROCm device wheels.",
                file=sys.stderr,
            )
            return
        # These AMD extras declare the exact wheel versions, including shared
        # architecture-family wheels. Leave all other dependencies to Pixi.
        device_requirements = [
            req for req in requirements
            if req.marker and not req.marker.evaluate({"extra": ""})
        ]
        for target in targets:
            selected = [
                req for req in device_requirements
                if req.marker.evaluate({"extra": f"device-{target}"})
            ]
            if not selected:
                sys.exit(f"Pixi: the pinned {package} release has no device wheel for {target}.")
            packages.update(f"{req.name}{req.specifier}" for req in selected)

    manifest = Path(__file__).resolve().parents[1] / "pixi.toml"
    amd_index, = tomllib.loads(manifest.read_text())["pypi-options"]["extra-index-urls"]
    result = subprocess.run(
        [
            "uv", "--no-config", "pip", "install",
            "--python", sys.executable,
            "--no-deps",
            "--only-binary", ":all:",
            "--default-index", amd_index,
            *sorted(packages),
        ],
        check=False,
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
