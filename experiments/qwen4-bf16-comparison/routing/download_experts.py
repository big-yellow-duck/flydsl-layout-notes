"""Only the W4A16 tensors for 40 routed layers are used from this repo."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import download as dl

dl.REPO = "intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound"
dl.REV = "98de0d6ff9b8407189f1f2c6d505c1c3243fdb3d"
if __name__ == "__main__":
    path = Path("inputs/intel-ai/info.json")
    if not path.exists():
        info = dl.HfApi().model_info(
            dl.REPO, revision=dl.REV, files_metadata=True, token=False
        )
        assert info.sha == dl.REV
        path.parent.mkdir(parents=True, exist_ok=True)
        files = [
            {"rfilename": f.rfilename, "size": f.size, "lfs": {"sha256": f.lfs.sha256}}
            for f in info.siblings
            if f.rfilename.endswith(".safetensors") and f.lfs
        ]
        path.write_text(
            json.dumps({"sha": info.sha, "siblings": files}, indent=2) + "\n"
        )
    assert json.loads(path.read_text())["sha"] == dl.REV
    ix = dl.get("model.safetensors.index.json")
    files = sorted(
        {
            f
            for k, f in json.loads(Path(ix).read_text())["weight_map"].items()
            if k.startswith("model.language_model.layers.") and ".mlp.experts." in k
        },
        reverse=True,
    )
    print(files, flush=True)
    with ThreadPoolExecutor(max_workers=2) as p:
        paths = list(p.map(dl.get, ["README.md", "config.json"] + files))
    print("downloaded", len(paths), Path(ix).parent)
