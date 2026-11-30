"""Inspect this lesson's generated instructions and resource use."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    import solution
    from kernel_inspection import main

    main(HERE, solution)
