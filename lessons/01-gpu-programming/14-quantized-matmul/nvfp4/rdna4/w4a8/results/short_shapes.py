MODELS = [(576, 7168), (2048, 8192)]
SHAPES = MODELS + [
    (n, k)
    for k in (7168, 8192)
    for n in (
        368,
        384,
        448,
        512,
        528,
        544,
        576,
        592,
        640,
        672,
        704,
        720,
        752,
        768,
        896,
        1024,
        1040,
        1088,
        1280,
        1536,
        1792,
        1984,
        2048,
        2064,
    )
    if (n, k) not in MODELS
]


def batches(n, k):
    return [2, 5, 3, 4, 8, 1, 9] if (n, k) in MODELS else [2, 3, 4]
