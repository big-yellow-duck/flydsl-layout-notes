import bench
from configs import challenger, current


def screen(sid, m, n, k):
    original = current(m, n, k)
    result = {"current": original} if m in (5, 6, 7) or m * n >= 2**30 else {}
    if m <= 512 or (m <= 2048 and k * n < 200000000):
        result["other"] = challenger(m, n, k)
        if m in (5, 6, 7) or m <= 128:
            result["current"] = original
    return result


if __name__ == "__main__":
    bench.grid = sorted(bench.grid + [5, 6, 7])
    bench.execute("screen", bench.shapes[bench.gpu :: 2], screen, 12)
