# Research protocol

## Objective

Preserve useful capability of pretrained dense models while lowering peak active system memory and GPU memory, latency and energy. Prioritize the GTX 1070 (8 GB Pascal), AVX2 and 16 GB system memory. Keep original weights immutable. Avoid full retraining initially.

## Hypotheses

- Gate magnitude provides a useful first approximation of the contribution of a feed forward group, but may fail if up or down weights compensate for small gates.
- Group aligned skipping can reduce the logical weight traffic of up and down projections. For equal sized gate, up and down matrices the ideal payload ratio is (1+2f)/3, where f is the actual retained group fraction.
- Reducing logical traffic does not guarantee better wall time, less resident memory, or lower energy. GPU residency, cache reuse, quantization, scheduling and transfer cost must be measured independently.
- Predictive routing may skip some gate work as well, but requires calibration and a robust fallback to avoid routing errors.

## Experimental controls

Compare dense reference and candidate at identical weights and activation inputs. A full retention experiment must reproduce the reference. Add independent GGML decoder golden fixtures for every supported type before interpreting absolute numerical results. Report isolated layer relative L2 error and cosine similarity, then full model perplexity, task quality and behavior on held out prompts. Include multiple seeds and layers. Do not use synthetic inputs as a proxy for real language accuracy. Compare warm and cold runs separately, alternate order and report medians and variability.

Measure prompt throughput, decode throughput, time to first token, peak working set/RSS, GPU allocated memory and actual GPU board power. Report joules per token and per correct task, with whole system energy separately when measured. Keep context, batch, power limits, sampling and output lengths matched. Report software and driver revisions. Use the same MTP settings in both arms.

## Proposed memory hierarchy

The future runtime should keep critical weights and frequently selected groups resident, asynchronously prefetch predicted groups and enforce explicit RAM and VRAM budgets. Track logical access separately from actual transfers. A packed group format may improve locality, but its disk footprint is not a primary metric. Implement dense fallback, eviction telemetry and per request state isolation. No disk streaming speed claims without measurement.

## Milestones

Reference decoder validation; real activation collection; quality controlled routing; budgeted cache; hardware kernels; full Qwen inference; energy evaluation. Each milestone requires evidence before moving on. Never describe a theoretical target as a result.
