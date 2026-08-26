"""
Summarize query-timing rows with num_rounds < 1 (missing or zero LLM rounds).

Reads ``results/query_timing_<benchmark>.csv`` produced by ``kernel_plans/prepare_results.py``.

Run from repo root::

    poetry run python utils/summarize_zero_round_queries.py tpch
    poetry run python utils/summarize_zero_round_queries.py tpcds --results-dir results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = _ROOT / "results"
GROUP_COLS = ["scale_factor", "gpu", "model", "framework", "level"]


def load_query_timing(benchmark: str, results_dir: Path) -> pd.DataFrame:
    path = results_dir / f"query_timing_{benchmark}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path} (run prepare_results for {benchmark} first)")
    df = pd.read_csv(path)
    if "benchmark" in df.columns:
        df = df[df["benchmark"].astype(str) == benchmark]
    return df


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Count query-timing rows with num_rounds < 1 by experiment dimensions.",
    )
    parser.add_argument(
        "benchmark",
        help="Benchmark id (e.g. tpch, tpcds). Loads results/query_timing_<benchmark>.csv",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help=f"Directory with query_timing_*.csv (default: {DEFAULT_RESULTS_DIR})",
    )
    parser.add_argument(
        "--run-kind",
        default="model",
        help="Only include this run_kind (default: model). Use 'all' for every run_kind.",
    )
    args = parser.parse_args()

    df = load_query_timing(args.benchmark, args.results_dir.resolve())
    if args.run_kind != "all":
        if "run_kind" not in df.columns:
            print("warning: no run_kind column; using all rows", file=sys.stderr)
        else:
            df = df[df["run_kind"].astype(str) == args.run_kind]

    df = df.copy()
    df["num_rounds"] = pd.to_numeric(df["num_rounds"], errors="coerce").fillna(0)
    zero_rounds = df[df["num_rounds"] < 1]

    print(f"benchmark: {args.benchmark}")
    print(f"source: {args.results_dir / f'query_timing_{args.benchmark}.csv'}")
    if args.run_kind != "all":
        print(f"run_kind filter: {args.run_kind}")
    print(f"rows total: {len(df)}")
    print(f"rows with num_rounds < 1: {len(zero_rounds)}")
    print()

    if zero_rounds.empty:
        print("No rows with num_rounds < 1.")
        return 0

    counts = (
        zero_rounds.groupby(GROUP_COLS, dropna=False)
        .size()
        .reset_index(name="query_rows")
    )
    counts = counts.sort_values(GROUP_COLS).reset_index(drop=True)
    print("Counts by scale_factor, gpu, model, framework, level:")
    print(counts.to_string(index=False))
    print()
    print(f"dimension groups: {len(counts)}")
    print(f"sum query_rows: {int(counts['query_rows'].sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
