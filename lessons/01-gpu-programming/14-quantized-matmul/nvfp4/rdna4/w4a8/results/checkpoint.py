"""Extract only the archived Qwen projection tensors from the pinned safetensors."""

import argparse
import json
import subprocess
from pathlib import Path

from catalog import PARTS, QWEN


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{QWEN['checkpoint']}/resolve/{QWEN['revision']}"
    prefix = "model.language_model.layers."
    needed = {
        f"{part}.{name}"
        for parts in PARTS.values()
        for part in parts
        for name in ("weight_packed", "weight_scale", "weight_global_scale")
    }
    for shard in (2, 3):
        url = f"{base}/model-{shard:05d}-of-00005.safetensors"

        def get(first, last, query, dest, url=url):
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--max-time",
                    "120",
                    "--range",
                    f"{first}-{last}",
                    url + query,
                    "-o",
                    str(dest),
                ],
                check=True,
            )
            if dest.stat().st_size != last - first + 1:
                raise ValueError(f"Invalid range response for {dest}")

        header = folder / f"h{shard}"
        get(0, 500000, "?download=true", header)
        h = header.read_bytes()
        start = 8 + int.from_bytes(h[:8], "little")
        for key, meta in json.loads(h[8:start]).items():
            name = key.removeprefix(prefix)
            if name not in needed:
                continue
            needed.remove(name)
            lo, hi = meta["data_offsets"]
            path = folder / name
            if start + hi <= len(h):
                path.write_bytes(h[start + lo : start + hi])
            elif not path.exists() or path.stat().st_size != hi - lo:
                get(start + lo, start + hi - 1, f"?r={start + lo}", path)
    if needed:
        raise ValueError(f"Missing tensors {needed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    fetch(parser.parse_args().folder)
