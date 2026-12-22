"""Acquire immutable snapshots of public prompts, separate from route outputs."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

DATA = {
    "coding": ("openai/openai_humaneval", "test-"),
    "gsm8k": ("openai/gsm8k", "main/test-"),
    "worked": ("openai/gsm8k", "main/train-"),
    "general": ("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl"),
}


def download(item):
    task, (repo, match) = item
    root = Path("inputs")
    manifest = root / f"{task}-meta.json"
    bits = {}
    if manifest.exists():
        bits = json.loads(manifest.read_text())
    base = f"https://huggingface.co/datasets/{repo}"
    if not bits:
        r = requests.get(f"https://huggingface.co/api/datasets/{repo}", timeout=60)
        r.raise_for_status()
        info = r.json()
        files = [f["rfilename"] for f in info["siblings"]]
        print(task, files[:12], flush=True)
        [name] = [f for f in files if match in f and f.endswith((".parquet", ".jsonl"))]
        bits = {"repo": repo, "revision": info["sha"], "file": name}
    path = root / (task + Path(bits["file"]).suffix)
    if not path.exists():
        r = requests.get(
            f"{base}/resolve/{bits['revision']}/{bits['file']}", timeout=160
        )
        r.raise_for_status()
        path.write_bytes(r.content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == bits.setdefault("sha256", digest)
    manifest.write_text(json.dumps(bits, indent=2) + "\n")
    print(task, path.stat().st_size, bits["revision"], flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as p:
        list(p.map(download, DATA.items()))
