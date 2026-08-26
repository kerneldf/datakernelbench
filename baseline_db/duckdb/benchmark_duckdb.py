"""
Benchmark TPC-H / TPC-DS queries in DuckDB (in-memory dbgen/dsdgen).

One Hydra run = one benchmark + scale factor on the current CPU host.

Writes a single JSON artifact:

  logs/baseline_db/<benchmark>/<sf>/<cpu_slug>/benchmark_duckdb.json

Run from repo root::

    poetry run python baseline_db/duckdb/benchmark_duckdb.py
    poetry run python baseline_db/duckdb/benchmark_duckdb.py benchmark=tpcds scale_factor=1
    poetry run python baseline_db/duckdb/benchmark_duckdb.py benchmark=tpch scale_factor=0.01 limit=3
"""

from __future__ import annotations

import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline_db.duckdb.utils import (  # noqa: E402
    DUCKDB_BASELINE_MODEL,
    SUPPORTED_BENCHMARKS,
    bench_query_times,
    connect_benchmark,
    detect_cpu_info,
    detect_memory_info,
    duckdb_baseline_json_path,
    iter_benchmark_queries,
    mean_query_median_ms,
    query_timing_payload,
    sf_tag,
    write_benchmark_json,
)


def _build_run_payload(
    *,
    cfg: DictConfig,
    cpu: dict,
    memory: dict,
    queries: dict[str, dict],
    failures: list[str],
) -> dict:
    payload: dict = {
        "benchmark": str(cfg.benchmark),
        "scale_factor": float(cfg.scale_factor),
        "cpu_model": cpu["model_name"],
        "cpu_slug": cpu["slug"],
        "cpu": cpu,
        "memory": memory,
        "gpu": "",
        "model": DUCKDB_BASELINE_MODEL,
        "framework": "duckdb",
        "level": "full",
        "run_kind": "baseline",
        "warmup": int(cfg.warmup),
        "runs": int(cfg.runs),
        "limit": cfg.limit,
        "duckdb_version": duckdb.__version__,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "failures": failures,
        "mean_time_ms": mean_query_median_ms(queries),
        "queries": queries,
    }
    return payload


def benchmark_duckdb(
    *,
    benchmark: str,
    scale_factor: float,
    warmup: int,
    runs: int,
    limit: int | None = None,
    run_config: DictConfig | None = None,
) -> int:
    if benchmark not in SUPPORTED_BENCHMARKS:
        raise ValueError(f"benchmark must be one of {SUPPORTED_BENCHMARKS}, got {benchmark!r}")

    cpu = detect_cpu_info()
    memory = detect_memory_info()
    out_path = duckdb_baseline_json_path(benchmark, scale_factor, cpu["slug"])
    if out_path.is_file():
        out_path.unlink()

    tqdm.write(
        f"loading {benchmark.upper()} SF={scale_factor} in DuckDB "
        f"(cpu={cpu['model_name']}, ram={memory['total_ram']} total / "
        f"{memory['available_ram']} available, warmup={warmup}, runs={runs})"
    )
    con = connect_benchmark(benchmark, scale_factor)

    query_items = list(iter_benchmark_queries(con, benchmark))
    if limit is not None:
        query_items = query_items[: int(limit)]
    if not query_items:
        tqdm.write(f"No queries found for benchmark={benchmark!r}")
        return 1

    queries: dict[str, dict] = {}
    failures: list[str] = []

    desc = f"duckdb {benchmark}/{sf_tag(scale_factor)}/{cpu['slug']}"
    for query_id, sql in tqdm(query_items, desc=desc):
        try:
            warmup_times, run_times = bench_query_times(
                con, sql, warmup=warmup, runs=runs
            )
            queries[query_id] = query_timing_payload(
                query_id=query_id,
                warmup_times=warmup_times,
                run_times=run_times,
            )
        except Exception as exc:
            msg = f"{query_id}: {exc}"
            failures.append(msg)
            tqdm.write(f"  fail {msg}")
            tqdm.write(traceback.format_exc())

    cfg = run_config or OmegaConf.create(
        {
            "benchmark": benchmark,
            "scale_factor": scale_factor,
            "warmup": warmup,
            "runs": runs,
            "limit": limit,
        }
    )
    payload = _build_run_payload(
        cfg=cfg, cpu=cpu, memory=memory, queries=queries, failures=failures
    )
    write_benchmark_json(out_path, payload)

    mean_ms = payload.get("mean_time_ms")
    tqdm.write(f"wrote {len(queries)} queries → {out_path}")
    if mean_ms is not None:
        tqdm.write(f"mean_time_ms (mean of query medians): {mean_ms}")
    if failures:
        tqdm.write(f"{len(failures)} query failure(s)")
    return 0 if not failures else 1


@hydra.main(version_base=None, config_path="conf", config_name="benchmark_duckdb")
def main(cfg: DictConfig) -> None:
    benchmark = str(cfg.benchmark).lower()
    if benchmark not in SUPPORTED_BENCHMARKS:
        raise ValueError(f"benchmark must be one of {SUPPORTED_BENCHMARKS}, got {benchmark!r}")

    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    raise SystemExit(
        benchmark_duckdb(
            benchmark=benchmark,
            scale_factor=float(cfg.scale_factor),
            warmup=int(cfg.warmup),
            runs=int(cfg.runs),
            limit=cfg.limit,
            run_config=cfg,
        )
    )


if __name__ == "__main__":
    main()
