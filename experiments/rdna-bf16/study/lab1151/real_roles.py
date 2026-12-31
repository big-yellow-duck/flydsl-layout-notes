"""TP1 post-load Qwen4 BF16 projection families, (N, K, pitch, number of weights)."""

# Each (N,K,stride) corresponds to one post-load operator. Identical QSA/GDN
# output shapes share a single selection in the worker.
roles = {
    109: (12288, 2048, 2112, 30),
    110: (9216, 2048, 2112, 10),
    115: (64, 2048, 2112, 30),
    116: (640, 2048, 2112, 10),
    24: (2048, 4096, 4160, 40),
    117: (1024, 2048, 2112, 40),
    112: (2048, 512, 512, 40),
    111: (8192, 256, 256, 81),
    155: (272, 8192, 8256, 80),
}
