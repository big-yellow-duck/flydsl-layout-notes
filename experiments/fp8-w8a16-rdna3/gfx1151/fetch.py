"""Download just the listed tensor ranges into a private local cache."""

import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text())
CACHE = Path.home() / ".cache" / "flydsl-w8a16"


def get(url, start=None, end=None):
    req = Request(url)
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end - 1}")
    for attempt in range(5):
        try:
            with urlopen(req, timeout=90) as response:
                if start is None:
                    return response.read()
                prefix = f"bytes {start}-{end - 1}/"
                if response.status != 206 or not response.headers.get(
                    "Content-Range", ""
                ).startswith(prefix):
                    raise ValueError(f"missing requested range for {url}: {prefix}")
                data = response.read()
                if len(data) != end - start:
                    raise ValueError("incomplete tensor")
                return data
        except HTTPError as exc:
            if exc.code == 404 or attempt == 4:
                raise
        except OSError:
            if attempt == 4:
                raise
        time.sleep(2**attempt)


def fetch(key):
    meta = MODELS[key]
    base = "https://huggingface.co/{model}/resolve/{rev}/".format(**meta)
    root = CACHE / meta["rev"]
    root.mkdir(exist_ok=True, parents=True)
    try:
        index = json.loads(get(base + "model.safetensors.index.json"))["weight_map"]
    except HTTPError as e:
        if e.code != 404:
            raise
        index = None
    headers = {}
    hashes = {}
    for name, case in meta["cases"].items():
        for tensor in case["weights"]:
            for field in (tensor, tensor + "_scale"):
                if field in hashes:
                    continue
                url = base + (
                    index.get(field, index[tensor]) if index else "model.safetensors"
                )
                if url not in headers:
                    offset = 8 + int.from_bytes(get(url, 0, 8), "little")
                    if not 8 < offset < 100_000_000:
                        raise ValueError("invalid header length")
                    headers[url] = (offset, json.loads(get(url, 8, offset)))
                offset, header = headers[url]
                h = header[field]
                if field == tensor:
                    assert h["dtype"] == "F8_E4M3" and h["shape"][1] == case["k"]
                    rows = h["shape"][0]
                else:
                    assert h["dtype"] == case["scale"] and h["shape"] == (
                        [] if case["scalar"] else [rows, 1]
                    )
                lo, hi = h["data_offsets"]
                path = root / field
                if not path.exists() or path.stat().st_size != hi - lo:
                    path.write_bytes(get(url, offset + lo, offset + hi))
                hashes[field] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(key, name, flush=True)
    return key, hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=list(MODELS))
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        results = dict(pool.map(fetch, args.models))
    path = HERE / "hashes.json"
    if path.exists():
        expected = json.loads(path.read_text())
        for key, hashes in results.items():
            assert hashes == expected[key], key
    elif set(results) == set(MODELS):
        path.write_text(json.dumps(results, indent=2) + "\n")
