# Small decode · one work item per route

Start with the sorted [four-row dot kernel](../05-packed-dots/README.md). The two-token example has three experts. At Qwen4 size a single token selects eight of 256.

| Lesson | Change | Recorded test |
| --- | --- | --- |
| [06 · Live palettes](06-live-palettes/README.md) | Build a palette only for an expert's first live tile. | Five calls with 1–8 tokens |
| [07 · Direct routes](07-direct-routes/README.md) | Index the original routes directly. Each dot has one row. | Six calls with 1–4 tokens |
| [08 · Column strips](08-column-strips/README.md) | Interleave short strips of column panels across the routes. | Seven calls with 4–8 tokens |

At four tokens the order of work matters. In an answer-heavy trace only 24 experts received the 32 routes. The direct order lost to sorting. Column strips recovered the loss. For more tokens, [batched decode](../batched/README.md) can reuse the decoded weights inside a wave.

[Decode](../README.md) · [Next · Live palettes](06-live-palettes/README.md) · [Measurements](../../results/README.md)
