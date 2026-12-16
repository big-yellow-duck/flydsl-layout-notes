"""Coverage for fused 32-column projections that reduce BF16 pairs."""

MODELS = [
    (5120, 6144),
    (7168, 5120),
    (2048, 8192),
    (576, 7168),
    (5120, 2048),
    (14336, 5120),
    (16384, 5120),
]
EDGES = {
    2048: [
        1024,
        1088,
        1536,
        2048,
        2112,
        3072,
        3136,
        3840,
        4096,
        4160,
        4608,
        5056,
        5184,
    ],
    5120: [
        1024,
        1792,
        2048,
        2816,
        3072,
        3840,
        4096,
        4160,
        4864,
        5120,
        5152,
        5888,
        6144,
        6912,
        7200,
        7936,
        8192,
        8960,
        10240,
        12032,
        24576,
    ],
    6144: [
        1024,
        1920,
        2048,
        2944,
        3072,
        3968,
        4096,
        4160,
        4992,
        5088,
        5152,
        6016,
        6144,
        7040,
        7168,
        8064,
        8192,
        9088,
        10240,
        14336,
        24576,
    ],
    7168: [
        480,
        512,
        544,
        608,
        640,
        672,
        768,
        800,
        1024,
        1504,
        1536,
        1792,
        2016,
        2048,
        2080,
    ],
    8192: [1024, 1056, 1504, 1536, 1760, 1792, 1984, 2016, 2080],
}
SHAPES = MODELS + [
    (n, k) for k, ns in EDGES.items() for n in ns if (n, k) not in MODELS
]


def batches(n, k):
    if (n, k) in MODELS:
        if k == 8192:
            return [5, 9, 8, 16, 4, 6, 7, 10, 11, 12, 13, 14, 15, 17]
        if k in (7168, 2048):
            return [5, 8, 4, 6, 7, 9]
        return [9, 16, 8, 10, 11, 12, 13, 14, 15, 17]
    if k == 2048 or k == 7168 and n <= 800:
        return [5, 8]
    if k == 8192 and 1024 <= n <= 2080:
        return [5, 9, 8, 16]
    return [9, 16]


def eligible():
    cases = set()
    for k, ns in (
        (2048, [*range(1024, 3073, 64), *range(3840, 5121, 64)]),
        (7168, range(544, 769, 32)),
        (8192, range(1024, 2049, 32)),
    ):
        cases.update((m, n, k) for n in ns for m in range(5, 9))
    for k in (5120, 6144):
        for end in range(1024, 24577, 1024):
            start = max(1024, end - (256 if k == 5120 else 128))
            cases.update(
                (m, n, k) for n in range(start, end + 1, 32) for m in range(9, 17)
            )
    cases.update(
        (m, n, k)
        for k in (7168, 8192)
        for n in range(1536, 2049, 32)
        for m in range(9, 17)
    )
    cases.update((m, 1024, 8192) for m in range(9, 17))
    return cases


def threshold_table(runs, devices):
    """Show the independent graph captures separately from the catalog."""
    from collections import defaultdict
    from itertools import product
    from statistics import median

    from hints import paired, roofs

    lines = [
        "",
        "## Repeated captures near 85%",
        "",
        "Each shape has six extra trials on each GPU with opposite graph capture orders. These measurements use fresh activations and do not enter the catalog above. Each column is the median over twelve trials, except the two counts.",
        "",
        "| FlyDSL | N | K | M | Change | Faster | Fused before | Fused after | ≥85% after |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for version, run in runs.items():
        groups = defaultdict(list)
        for row in run["threshold"]:
            m, n, k = row["m"], row["n"], row["k"]
            assert row["rotation"] * n * k * 9 // 16 >= 128 * 1024**2
            assert max(*row["relative_l2"], row["delta"]) < 0.005
            assert len(row["previous_layer"]) == len(row["after_layer"]) == 13
            _, fused = roofs(m, n, k, devices[str(row["gpu"])])
            before, after = [
                100 * fused / median(row[label + "_layer"])
                for label in ("previous", "after")
            ]
            groups[n, k, m].append(
                (paired(row), before, after, row["gpu"], row["trial"], row["reverse"])
            )
        assert set(groups) == {
            (n, k, m) for n, k in ((5120, 6144), (7168, 5120)) for m in (9, 12, 13, 16)
        }
        for (n, k, m), values in sorted(groups.items()):
            ratio, before, after, gpu, trial, reverse = zip(*values, strict=True)
            assert len(values) == 12 and set(zip(gpu, trial)) == set(
                product(range(2), range(6))
            )
            assert all(
                sum(g == card and rev for g, rev in zip(gpu, reverse)) == 3
                for card in (0, 1)
            )
            lines.append(
                f"| {version} | {n} | {k} | {m} | {100 * (median(ratio) - 1):+.2f}% | {sum(r < 1 for r in ratio)}/12 | {median(before):.2f}% | {median(after):.2f}% | {sum(x >= 85 for x in after)}/12 |"
            )
    return lines
