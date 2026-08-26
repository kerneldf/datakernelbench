# Speedup / plan analysis (rebuttal)

We compared the **GPT-5.5 CUDA-full implementations** with their compiled **TorchPlan baselines** across all 22 TPC-H queries on H100 at SF10 (geo **2.28×** vs torch.compile).
Regenerate: `python scripts/speedup_plan_analysis.py`

**1.** **Kernel fusion.** A recurring source of speedup is combining filtering, projection, and aggregation into one or a few coalesced GPU passes, avoiding the TorchPlan’s intermediate masks, gathers, and temporary tensors.

**2.** **Query execution strategy.** The largest gains involve changes beyond individual kernels. On **Q14**, instead of joining `lineitem` with `part`, GPT-5.5 precomputes the small part-side promo flags and probes them while scanning `lineitem`, avoiding a materialized join; this reaches **11.2×**. Other CUDA-full implementations that retain the cuDF merge remain near **1.07×**.

**3.** **Hybrid cuDF/CUDA execution.** In **21/22** implementations, cuDF handles string or DataFrame operations, while generated CUDA kernels optimize the numeric hot path. This suggests that the strongest plans specialize suitable operations rather than replacing the entire data-processing stack.

**4.** **Aggregation strategy.** In **14/22** queries, the generated implementation replaces the TorchPlan’s `torch.unique` / `scatter_add` group-by path with a fused CUDA aggregation, providing another recurring source of improvement.

**5.** **Query complexity.** GPT-5.5 is faster than Sirius on **8/13** queries referencing at most three tables, but only **2/9** queries referencing more than three tables, although GPT-5.5 remains faster overall (**32** vs **50** vs Torch compile **69** ms). Appendix C shows a consistent pattern: all **10 LLMs** have a **negative** Spearman correlation between choke-point coverage and speedup, while Sirius has a **positive** correlation. Thus, generated kernels are strongest on narrower query structures, whereas Sirius becomes relatively more competitive as relational complexity increases.

## Supporting counts
- Geo speedup vs torch.compile: 2.28×
- Hybrid cuDF/CUDA: 21/22
- Drop unique/scatter: 14/22
- Q14 peers keeping merge: mean 1.07×
- Fig. 3: ≤3 tables 8/13; >3 tables 2/9
- Choke-point: 10/10 LLMs negative; Sirius positive
