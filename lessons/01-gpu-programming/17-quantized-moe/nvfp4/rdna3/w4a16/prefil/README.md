# Prefill · reuse decoded weights

If 130 rows reach an expert, a 16-row implementation reads its packed weights nine times per column panel. A 32-row tile needs five visits. A 64-row tile needs three. Each larger tile also increases the amount of work done for a final short group.

Start with [05 · Row reuse](05-row-reuse/README.md). Both branches begin with this 32-row wave. Follow [medium prefill](medium/README.md) to keep the operands in private registers, or continue with the cooperative four-wave path below.

| Long prompt lesson | Change |
| --- | --- |
| [06 · Shared stage](06-shared-stage/README.md) | Stage the inputs and decoded weights in LDS for a 64 × 64 output tile. |
| [07 · Buffer stage](07-buffer-stage/README.md) | Use buffer reads for activations and 16-byte lookup records. |
| [08 · Gate rows](08-gate-rows/README.md) | Increase gate/up to 96 rows while keeping down at 64 rows. |
| [09 · Active waves](09-active-waves/README.md) | Skip the private matrix work of empty gate wave rows. |
| [10 · Down tails](10-down-tails/README.md) | Schedule the final 1–32 rows on a smaller cooperative down tile. |

All five steps were compared on the same five long prompts of 4,323 to 8,027 tokens. Separate checks around 2,300 tokens guide the [dispatch choice](../results/README.md). The directory spelling `prefil/` follows the other routed lessons.

[Previous · Half-wave loads](../04-half-wave-loads/README.md) · [W4A16](../README.md) · [Next · Row reuse](05-row-reuse/README.md)
