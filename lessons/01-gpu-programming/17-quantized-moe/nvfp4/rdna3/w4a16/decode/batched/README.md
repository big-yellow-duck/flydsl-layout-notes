# Batched decode · choose work by projection and count

A routed layer multiplies by a pair of matrices on the way up and one matrix on the way down. The gate/up projection reads the full hidden width. The down projection reads a shorter, compact activation. These two workloads can favor different instructions even for the same expert.

| Lesson | Change | Recorded test |
| --- | --- | --- |
| [06 · Projection tiles](06-projection-tiles/README.md) | Keep the four-row dots for gate/up. Group 16 compact rows for down. | Four calls with 32–97 tokens |
| [07 · Buffer down](07-buffer-down/README.md) | Read down operands through buffer resources. | Five calls with 16–97 tokens |
| [08 · Counted experts](08-counted-experts/README.md) | Classify experts from each replay's token counts. | Six mixed and prefill calls with 167–316 tokens |
| [09 · Common down](09-common-down/README.md) | Run one down grid over the two lists after both gate paths finish. | The same six calls |

In 08 and 09 a short expert has one to four valid routes. Five or more routes go to 16-row WMMA tiles. The graph grid is fixed. Its active tile counts, expert IDs, row spans and instruction paths can change on every replay. Each workgroup is still a wave of 32 lanes. The larger [shared stage](../../prefil/06-shared-stage/README.md) uses four waves.

[Previous · Packed dots](../05-packed-dots/README.md) · [Decode](../README.md) · [Next · Projection tiles](06-projection-tiles/README.md) · [Measurements](../../results/README.md)
