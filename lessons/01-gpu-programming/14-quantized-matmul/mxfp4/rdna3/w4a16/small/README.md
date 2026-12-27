# Small M · Dot2

A 16-row WMMA tile has only one useful row here. Give each of 32 lanes a
column and let four waves work on different parts of its reduction. There are
160 workgroups across N. Each produces 32 BF16 values.

[08 · Four waves for one row](08-packed-dots/README.md) · [Compare the three branches](../README.md) · [Timings](../results/dense-branches.md)
