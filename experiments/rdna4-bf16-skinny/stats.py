import glob
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def rows(tag):
    return [
        json.loads(s)
        for p in sorted(glob.glob(tag + "-*.jsonl"))
        for s in Path(p).read_text().splitlines()
    ]


def stats(r, key="current"):
    v = r["times"]["vllm"]
    f = r["times"][key]
    a, b = st.median(v), st.median(f)
    wins = sum(x > y for x, y in zip(v, f, strict=True))
    return (
        a,
        b,
        100 * (1 - b / a),
        wins,
        st.median([100 * (1 - y / x) for x, y in zip(v, f)]),
    )


def passed(r, key="current", threshold=1.0):
    _a, _b, g, w, p = stats(r, key)
    return min(g, p) >= threshold and w * 4 >= 3 * len(r["times"][key])


if __name__ == "__main__":
    d = defaultdict(list)
    for r in rows("base"):
        d[r["id"]].append(r)
    for i in sorted(d):
        print(i, " ".join(f"{round(stats(r)[2]):4d}" for r in d[i]))
