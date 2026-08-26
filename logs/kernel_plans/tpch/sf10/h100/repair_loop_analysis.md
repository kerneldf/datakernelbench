# Repair loop summary (rebuttal)

880 runs — 10 models × 4 settings × 22 TPC-H queries (H100).
Regenerate: `python scripts/repair_loop_analysis.py`

**1.** **77.5%** pass overall; **40%** on round 1, **57%** by round 2, **65%** by round 3 (all out of 880). **17%** never produce a correct kernel; **5.3%** correct but below 1.05× speedup.

**2.** Round-1 failures: **91%** never complete a successful run, **9%** wrong output. Of those that never complete a run: **~58%** compile but crash or time out on execution; **~42%** fail to compile or import. Across all rounds, wrong output is **21%** (mostly wrong values or row count; column mismatches <1%).

**3.** **CUDA:** ~**74%** of round-1 failures are compile/import errors (the generated extension never builds). **Triton:** ~**79%** are execution errors (the kernel builds but crashes, times out, or hits a GPU error when run).

**4.** **q13** is hardest: only **13/40 runs pass (32.5%)** — a correlated subquery (EXISTS) where models struggle with query logic. Other difficult queries (q20, q03, q01) involve multi-table joins or large aggregations; simple queries (q06, q19) reach **100%**.

**5.** After observing many package-version-specific failures, we added pinned runtime versions to the prompt (Section 3.5) and explicit guidance for recurring errors — kernels in separate source strings (not inline), dates as epoch days, float64 for money columns, H100 arch (`sm_90`). This reduced repair rounds without changing overall speedup.

## Supporting counts
- Pass: 682/880 | Correct: 729/880
- Round-1 failures: 403 | All failing rounds: 1572
- All rounds: execution 52.0%, compile/import 26.5%, wrong output 21.4%
- Imputed (no results.json): 2 worker_crash runs
