"""Fetch the pinned BF16 safetensors, metadata, and compatibility tokenizer."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def get(f):
    for i in range(5):
        try:
            path = Path(hf_hub_download(REPO, f, revision=REV, token=False))
            print(time.strftime("%T"), f, path.stat().st_size, flush=True)
            return str(path)
        except Exception as e:
            print(time.strftime("%T"), f, type(e).__name__, str(e)[:160], flush=True)
            if i == 4:
                raise
            time.sleep(3 + 4 * i)


if __name__ == "__main__":
    info = HfApi().model_info(REPO, revision=REV, files_metadata=True, token=False)
    assert info.sha == REV
    files = [
        f.rfilename
        for f in info.siblings
        if f.rfilename.endswith(
            (
                ".json",
                ".safetensors",
                ".jinja",
                ".txt",
                ".model",
                "README.md",
                "LICENSE",
            )
        )
    ]
    meta = {
        f.rfilename: {"bytes": f.size, "sha256": f.lfs.sha256 if f.lfs else None}
        for f in info.siblings
        if f.rfilename in files
    }
    Path("inputs/file-info.json").write_text(json.dumps(meta, indent=2) + "\n")
    files.sort(
        key=lambda f: (
            f.endswith(".safetensors"),
            -int(f[6:11]) if f.endswith(".safetensors") else 0,
        )
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(get, files))
    for f, p in zip(files, paths):
        assert Path(p).stat().st_size == meta[f]["bytes"]
    print("downloaded", len(paths), Path(paths[files.index("config.json")]).parent)
