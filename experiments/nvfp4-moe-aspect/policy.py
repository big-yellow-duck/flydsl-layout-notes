"""Choose one panel per projection for both token regimes."""

from statistics import geometric_mean, median

# Use only complete panels. The learned policies can always fall back to
# the corresponding K64 reader. Extreme heights only exist at width 128.
CANDIDATES = (
    ["native"]
    + [f"{n}x{k}" for n in (16, 32, 64) for k in (64, 128, 256)]
    + ["8x128", "128x128"]
)


def legal(label, n, k):
    if label == "native" or n % 64 or k % 64:
        return "native"
    tn, tk = map(int, label.split("x"))
    if n % tn or (tn in (8, 128) and k % tk):
        tn = min(64, max(16, tn))
    while k % tk:
        tk //= 2
    return f"{tn}x{tk}"


def bucket(name, n, k):
    if name == "constant":
        return 0
    if name == "aspect":
        return sum(4 * n > r * k for r in (3, 5, 9))
    if name == "alignment":
        return sum(k % stride == 0 for stride in (256, 512, 1024))
    raise ValueError(name)


def projections(cases):
    for case in cases:
        for row in case["projections"]:
            cost = {p: median(v) for p, v in row["us"].items()}
            yield row["n"], row["k"], {p: v / cost["64x64"] for p, v in cost.items()}


def fit(cases):
    groups = {}
    for n, k, cost in projections(cases):
        for name in ("constant", "aspect", "alignment"):
            key = name, bucket(name, n, k)
            groups.setdefault(key, []).append((n, k, cost))

    def score(label, rows):
        return geometric_mean(cost[legal(label, n, k)] for n, k, cost in rows)

    return {
        key: min(CANDIDATES, key=lambda label: score(label, rows))
        for key, rows in groups.items()
    }


def calibrate(cases):
    """Offline tuning comparator, including samples on the target shape."""
    groups = {}
    for n, k, cost in projections(cases):
        groups.setdefault((n, k), []).append(cost)
    return {
        key: min(rows[0], key=lambda p: geometric_mean(c[p] for c in rows))
        for key, rows in groups.items()
    }


def choose(h, i, rules, tuned):
    dims = ((2 * i, h), (h, i))
    choices = {
        "native": ("native", "native"),
        "square": ("64x64", "64x64"),
        "prior": tuple(legal("16x128", n, k) for n, k in dims),
    }
    for name in ("constant", "aspect", "alignment"):
        choices[name] = tuple(
            legal(rules[name, bucket(name, n, k)], n, k) for n, k in dims
        )
    choices["tuned"] = tuple(tuned[d] for d in dims)
    return choices
