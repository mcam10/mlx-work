# Notes

One chain, five notes. Each note starts with a big takeaway, then a ladder of points to dig into. Read the takeaway for the summary. Climb the ladder when I need the reason.

Format of every note:

- **Big takeaway**: one or two sentences I can say out loud.
- **Dig deeper**: numbered points. Each has a question, a blank for my own words, and a pointer to the evidence (an experiment in this repo, or a course chapter).
- **Recite check**: what I must say cold, notebook closed.
- **Open questions**: what I have not answered yet.

Labels for numbers: measured (this machine), modeled (by hand), spec (data sheet). See `LEARNING_PLAN.md`.

## The chain

| # | Note | One line | Status |
| --- | --- | --- | --- |
| 01 | [Scaled dot-product attention](01-sdpa.md) | Softmax of scaled query-key scores, then a weighted average of values. | draft |
| 02 | Attention mechanisms | Self-attention, multi-head, causal masking. What each one adds. | not started |
| 03 | Bottlenecks | The `L x L` score matrix in prefill, memory bandwidth in decode. | not started |
| 04 | KV cache | Why we store K and V, what it saves, what it costs. | not started |
| 05 | MQA and GQA | Share K/V heads to shrink the cache. What it trades away. | not started |

Each note ends where the next begins. SDPA has a cost, the cost is a bottleneck, the cache fixes one bottleneck and makes another, and MQA/GQA attack that one.

Course chapters: `tiny-llm` `week1-01-attention`, `week1-03-gqa`, `week2-01-kv-cache`, `week2-04-flash-attention`.
