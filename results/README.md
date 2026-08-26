# Results CSV guide

These files are produced by `kernel_plans/prepare_results.py`. They summarize query runtimes, correctness, and speedups vs the **torch.compile** baseline.

## Files

| File | What it is |
|------|------------|
| `query_timing_<benchmark>.csv` | One row per query and run (model, baseline, or DuckDB). |
| `leaderboards/<benchmark>_sf<scale>_<gpu>.csv` | One row per model × framework × level, ranked by `sort_metric`. |
| `leaderboards-compact/<benchmark>_sf<scale>_<gpu>.csv` | One row per model — best framework/level only (same columns, re-ranked). |

Examples: `query_timing_tpch.csv`, `leaderboards/tpch_sf10_h100.csv`, `leaderboards-compact/tpch_sf10_h100.csv`.

**Abbreviation:** `tc` = torch.compile.

---

## `query_timing_*.csv` columns

### Run metadata

| Column | Meaning |
|--------|---------|
| `benchmark` | Benchmark name (e.g. `tpch`, `tpcds`). |
| `scale_factor` | Data scale (e.g. `1`, `10`). |
| `gpu` | Hardware slug (GPU name or CPU slug for DuckDB runs). |
| `model` | LLM or baseline name. |
| `framework` | Kernel framework (`triton`, `cuda`, `torch`, `duckdb`, …). |
| `level` | Optimization level (`core`, `full`, …). |
| `run_kind` | `model` (generated kernel), `baseline` (reference run), or similar. |
| `min_speedup_requested` | Minimum speedup target used during generation (model runs only). |
| `query_id` | Query id (e.g. `q01`). |

### Correctness and timing

| Column | Meaning |
|--------|---------|
| `functional_correctness_pass` | `true` if output matches the reference. |
| `speedup_pass` | `true` if the run met the minimum speedup target (model runs only). |
| `time_median_ms` | Median query runtime in milliseconds. |
| `time_range_ms` | Spread of timed runs (max − min), in ms. |

### vs torch baselines

| Column | Meaning |
|--------|---------|
| `speedup_vs_torch_eager` | `torch.eager time ÷ this run's time`. Higher is faster. |
| `speedup_vs_torch_compile` | `torch.compile time ÷ this run's time`. Main speedup metric. |
| `time_saved_vs_torch_compile_ms` | Milliseconds saved per run: `torch.compile time − this run's time`. |
| `calls_to_save_1h` | How many times you would run **this query** to save **1 hour** total: `3,600,000 ÷ time_saved_vs_torch_compile_ms`. Empty if there is no positive savings. |

### Generation cost (model runs only)

| Column | Meaning |
|--------|---------|
| `num_rounds` | LLM refinement rounds for this query. |
| `total_input_tokens` | Input tokens used across rounds. |
| `total_output_tokens` | Output tokens used across rounds. |
| `time_to_generate` | Wall time to generate and benchmark the kernel (seconds). |

---

## `leaderboards-compact/*.csv`

Same columns as the full leaderboard, but **one row per model**. For each model, keeps the single best `(framework, level)` row by `sort_metric` (default: highest `overall_speedup_vs_torch_compile`), then re-ranks models 1…N. Model runs only — baselines are omitted.

---

## `leaderboards/*.csv` columns

Leaderboards group results by **benchmark + scale factor + GPU**. Rows are ranked by **`sort_metric`** (rank 1 = best). By default `sort_metric` copies **`overall_speedup_vs_torch_compile`** (higher is better).

### Identity and rank

| Column | Meaning |
|--------|---------|
| `rank` | Position in the leaderboard (1 = best on `sort_metric`). |
| `model` | LLM or baseline name. |
| `model_type` | `proprietary` (LiteLLM sweep models) or `openweight` (RITS sweep models); blank for baselines and other models. |
| `framework`, `level`, `run_kind`, `min_speedup_requested` | Same as in query timing. |
| `sort_metric` | Value used to rank this row (copy of the configured sort column; default = `overall_speedup_vs_torch_compile`). |

### Aggregate quality and speed

| Column | Meaning |
|--------|---------|
| `query_count` | Number of queries included in the aggregate. |
| `functional_correctness_pass_rate` | % of queries that passed correctness. |
| `speedup_pass_rate_5pct` | % of queries at least **5% faster** than torch.compile (speedup ≥ 1.05). |
| `speedup_pass_rate_10pct` | Same for **10%** faster (≥ 1.10). |
| `speedup_pass_rate_20pct` | Same for **20% faster** (≥ 1.20). |
| `mean_query_speedup_vs_torch_compile` | Average per-query speedup vs torch.compile. Failed speedup runs count as 1.0×. |
| `overall_speedup_vs_torch_compile` | Speedup on the **whole suite**: `sum(torch.compile times) ÷ sum(effective run times)`. |
| `mean_time_saved_vs_torch_compile_ms` | Average ms saved per query vs torch.compile. |
| `suite_runs_to_save_1h` | How many **full benchmark runs** (all queries once) to save **1 hour** total. Integer. Empty if no net savings. |
| `mean_time_ms` | Average effective query time (ms). Failed speedup runs count as torch.compile time. |

### Best single queries

Two query highlights use the same column pattern: `{prefix}_id`, `{prefix}_speedup_vs_tc`, `{prefix}_timesaved_vs_tc`, `{prefix}_runs_to_save_1h`.

| Prefix | Query picked by |
|--------|-----------------|
| `max_speedup_query` | Highest speedup vs torch.compile. |
| `max_timesaved_query` | Largest absolute ms saved vs torch.compile. |

| Column suffix | Meaning |
|---------------|---------|
| `_id` | Query id (e.g. `q14`). |
| `_speedup_vs_tc` | Speedup vs torch.compile on that query. |
| `_timesaved_vs_tc` | Ms saved vs torch.compile on that query. |
| `_runs_to_save_1h` | Runs of **that query** needed to save 1 hour. Integer. |

These two queries are often different: one query may have the best ratio; another may save the most wall-clock time because it is heavier.

### Generation cost (model runs only)

| Column | Meaning |
|--------|---------|
| `mean_num_rounds` | Average refinement rounds per query. |
| `mean_total_input_tokens` | Average input tokens per query. |
| `mean_total_output_tokens` | Average output tokens per query. |
| `mean_cost_to_generate_usd` | Estimated LLM cost per query (USD), from model pricing config. |
| `mean_time_to_generate_s` | Average generation wall time per query (seconds). |

---

## Quick formulas

```
speedup_vs_torch_compile = torch.compile_time_ms / run_time_ms
time_saved_vs_torch_compile_ms = torch.compile_time_ms − run_time_ms
runs_to_save_1h (one query) = 3_600_000 / time_saved_vs_torch_compile_ms
suite_runs_to_save_1h = 3_600_000 / sum(time_saved per query in one suite run)
```

Regenerate these files from the repo root:

```bash
poetry run python kernel_plans/prepare_results.py
```
