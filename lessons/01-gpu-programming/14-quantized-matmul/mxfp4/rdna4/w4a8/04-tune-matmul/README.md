# 04 · Tune the projection across M

Lesson 04 copies lesson 03’s fused kernel and adds shape-selected configs. Its checkpoint layout, exact K32 scaling, prefetch pipeline, register flags and explicit config overrides work the same way.

The projection table covers down `(N,K)=(5120,17408)` and gate/up `(34816,5120)`. For each measured M, the selector picks the faster of two fused schedules, with 16 or 64 rows per tile. A larger tile lets more activation rows share each decoded B tile. At M=1, only one activation row does useful work. Other projections use lesson 03’s starting configs. [Measurements and methodology](../results/README.md)

In TODO 1, set `m_bucket` to the smallest measured row count at least as large as M. Cap it at the largest measured count. For M=2, use the M=16 measurements. The checker runs both projections and checks every output and the sentinel after the supplied BF16 output buffer.

[Practice](practice.py) · [Worked solution](solution.py)

```bash
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/04-tune-matmul/practice.py
pixi run python lessons/01-gpu-programming/14-quantized-matmul/mxfp4/rdna4/w4a8/04-tune-matmul/solution.py
```

Which bucket serves M=65?

<details><summary>Answer</summary>

M=256 in the supplied sweep.

</details>

[Previous](../03-fused-dequant-matmul/README.md) · [RDNA 4 W4A8](../README.md) · [Next](../05-lds-bank-conflicts/README.md)
