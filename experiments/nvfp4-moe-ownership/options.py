"""Legal storage and WMMA ownership combinations for the controlled grid."""


def alignment(k):
    if k % 512 == 0:
        return "32x128"
    if k % 256 == 0:
        return "32x64"
    return "64x64"


def panels(k):
    assert k % 64 == 0
    return ("native", "64x64", "32x128" if k % 512 == 0 else "32x64")


def default(k):
    if k % 256 == 0:
        return "128s"
    if k % 128 == 0:
        return "64s"
    return "64d"


def modes(k, t):
    if t == 8:
        return ["dot"]
    assert t == 632
    # s = split adjacent windows between halves, d = duplicate loads.
    windows = ["64d"]
    if k % 128 == 0:
        windows += ["64s", "128d"]
    if k % 256 == 0:
        windows.append("128s")
    return [f"m{m}_{win}" for m in (32, 16) for win in windows]


def stock(k, t):
    return "dot" if t == 8 else "m32_" + default(k)
