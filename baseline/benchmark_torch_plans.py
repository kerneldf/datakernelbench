"""
Record baseline torch plan runtimes for stable speedup denominators.

One Hydra run = one model (``torch_eager`` or ``torch_compile``).

- ``benchmark`` + ``scale_factor`` — table CSVs from ``benchmarks/<benchmark>/data/sf<N>/``;
  results under ``results/<benchmark>/sf<N>/<gpu>/``.
- Torch plans (no SF in path): ``outputs/baseline/<benchmark>/qNN.py``.

Writes:

  results/<benchmark>/<sf>/<gpu>/baseline_<model>/timing.csv
  results/<benchmark>/<sf>/<gpu>/baseline_<model>/metadata.json

No log files.

Run from repo root:

    poetry run python baseline/benchmark_torch_plans.py model=torch_eager
    poetry run python baseline/benchmark_torch_plans.py model=torch_compile benchmark=tpch scale_factor=10
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.utils import load_baseline_torch_plan  # noqa: E402
from kernel_plans.utils import (  # noqa: E402
    baseline_plan_path,
    data_path,
    load_tables,
    resolve_gpu,
    tables_snapshot,
)
from results.paths import (  # noqa: E402
    baseline_model_name,
    normalize_baseline_torch_model,
    timing_csv,
    timing_metadata_json,
    timing_run_dir,
)


def _safe_cuda_sync() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def bench_run_query_times(
    mod,
    tables: dict,
    *,
    warmup: int,
    runs: int,
) -> tuple[list[float], list[float]]:
    """Return (warmup_ms[], timed_run_ms[]) using the same protocol as kernel_plans bench."""
    torch._dynamo.reset()
    warmup_times: list[float] = []
    for _ in range(warmup):
        snap = tables_snapshot(tables)
        _safe_cuda_sync()
        t0 = time.perf_counter()
        mod.run_query(snap)
        _safe_cuda_sync()
        warmup_times.append((time.perf_counter() - t0) * 1000.0)

    run_times: list[float] = []
    for _ in range(runs):
        snap = tables_snapshot(tables)
        _safe_cuda_sync()
        t0 = time.perf_counter()
        mod.run_query(snap)
        _safe_cuda_sync()
        run_times.append((time.perf_counter() - t0) * 1000.0)
    return warmup_times, run_times


def _timing_stats_ms(run_times: list[float]) -> dict[str, float]:
    arr = np.asarray(run_times, dtype=np.float64)
    median = float(np.median(arr))
    min_v = float(arr.min())
    max_v = float(arr.max())
    range_v = max_v - min_v
    range_pct = (100.0 * range_v / median) if median > 0 else 0.0
    return {
        "median_ms": round(median, 3),
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std(ddof=0)), 3),
        "min_ms": round(min_v, 3),
        "max_ms": round(max_v, 3),
        "range_ms": round(range_v, 3),
        "range_pct": round(range_pct, 3),
    }


def _csv_fieldnames(*, warmup: int, runs: int) -> list[str]:
    cols = [
        "id",
        "median_ms",
        "mean_ms",
        "std_ms",
        "min_ms",
        "max_ms",
        "range_ms",
        "range_pct",
    ]
    cols.extend(f"warmup_{i}_ms" for i in range(1, warmup + 1))
    cols.extend(f"repeat_{i}_ms" for i in range(1, runs + 1))
    cols.append("source_path")
    return cols


def _row_from_times(
    *,
    query: str,
    source_path: Path,
    warmup_times: list[float],
    run_times: list[float],
) -> dict[str, str | float]:
    row: dict[str, str | float] = {"id": query, **_timing_stats_ms(run_times)}
    for i, t in enumerate(warmup_times, start=1):
        row[f"warmup_{i}_ms"] = round(t, 3)
    for i, t in enumerate(run_times, start=1):
        row[f"repeat_{i}_ms"] = round(t, 3)
    row["source_path"] = str(source_path.resolve())
    return row


def _row_failed(
    *,
    query: str,
    source_path: Path,
    warmup: int,
    runs: int,
) -> dict[str, str | float]:
    """Placeholder row when a query cannot be timed (timing columns left empty for NA)."""
    nan = math.nan
    row: dict[str, str | float] = {
        "id": query,
        "median_ms": nan,
        "mean_ms": nan,
        "std_ms": nan,
        "min_ms": nan,
        "max_ms": nan,
        "range_ms": nan,
        "range_pct": nan,
        "source_path": str(source_path),
    }
    for i in range(1, warmup + 1):
        row[f"warmup_{i}_ms"] = nan
    for i in range(1, runs + 1):
        row[f"repeat_{i}_ms"] = nan
    return row


def _format_csv_row(row: dict[str, str | float]) -> dict[str, str | float]:
    """Write NaN timing cells as empty fields (read as NA in pandas)."""
    out: dict[str, str | float] = {}
    for key, val in row.items():
        if isinstance(val, float) and math.isnan(val):
            out[key] = ""
        else:
            out[key] = val
    return out


def purge_project_pycache(root: Path | None = None) -> int:
    """Remove every ``__pycache__`` under the repo root so timed imports are fresh."""
    root = (root or _ROOT).resolve()
    removed = 0
    for cache_dir in root.rglob("__pycache__"):
        if not cache_dir.is_dir():
            continue
        try:
            cache_dir.resolve().relative_to(root)
        except ValueError:
            continue
        shutil.rmtree(cache_dir)
        removed += 1
    return removed


def _write_metadata(meta_path: Path, cfg: DictConfig, *, resolved_gpu: str) -> None:
    """Write metadata keys in config order, then resolved_gpu."""
    payload: dict = {}
    for key in cfg:
        if key == "hydra":
            continue
        val = cfg[key]
        if isinstance(val, DictConfig):
            val = OmegaConf.to_container(val, resolve=True)
        if key == "model":
            val = baseline_model_name(str(val))
        payload[key] = val
    payload["resolved_gpu"] = resolved_gpu
    meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def benchmark_torch_plans(
    *,
    gpu: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    warmup: int,
    runs: int,
    limit: int | None = None,
    run_config: DictConfig | None = None,
) -> int:
    n_cache = purge_project_pycache()
    if n_cache:
        tqdm.write(f"removed {n_cache} __pycache__ dir(s) under {_ROOT}")

    sql_dir = _ROOT / "benchmarks" / benchmark / "sql_queries"
    sql_files = sorted(sql_dir.glob("q*.sql"))
    if limit is not None:
        sql_files = sql_files[:limit]
    if not sql_files:
        tqdm.write(f"No SQL files in {sql_dir}")
        return 1

    out_dir = timing_run_dir(benchmark, scale_factor, gpu, model)
    csv_path = timing_csv(benchmark, scale_factor, gpu, model)
    meta_path = timing_metadata_json(benchmark, scale_factor, gpu, model)
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in (csv_path, meta_path):
        if p.is_file():
            p.unlink()

    if run_config is not None:
        _write_metadata(meta_path, run_config, resolved_gpu=gpu)

    fieldnames = _csv_fieldnames(warmup=warmup, runs=runs)
    tables = load_tables(data_path(benchmark, scale_factor))
    failures = 0

    tqdm.write(
        f"timing → {out_dir}  "
        f"(model={baseline_model_name(model)} gpu={gpu} benchmark={benchmark} sf={scale_factor} "
        f"warmup={warmup} runs={runs})"
    )

    def _append_row(row: dict[str, str | float]) -> None:
        new_file = not csv_path.is_file() or csv_path.stat().st_size == 0
        with csv_path.open("w" if new_file else "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(_format_csv_row(row))

    for sql_file in tqdm(
        sql_files,
        desc=f"{baseline_model_name(model)} {benchmark}/sf{scale_factor}/{gpu}",
    ):
        query = sql_file.stem
        plan_path = baseline_plan_path(benchmark, query)
        if not plan_path.is_file():
            tqdm.write(f"  fail {query}: missing {plan_path}")
            failures += 1
            _append_row(_row_failed(query=query, source_path=plan_path, warmup=warmup, runs=runs))
            continue

        try:
            mod = load_baseline_torch_plan(plan_path, model)
            warmup_times, run_times = bench_run_query_times(
                mod, tables, warmup=warmup, runs=runs
            )
            _append_row(
                _row_from_times(
                    query=query,
                    source_path=plan_path,
                    warmup_times=warmup_times,
                    run_times=run_times,
                )
            )
        except Exception as exc:
            tqdm.write(f"  fail {query}: {exc}")
            tqdm.write(traceback.format_exc())
            failures += 1
            _append_row(_row_failed(query=query, source_path=plan_path, warmup=warmup, runs=runs))

    if csv_path.is_file():
        df = pd.read_csv(csv_path)
        tqdm.write(f"wrote {len(df)} rows → {csv_path}")
    if meta_path.is_file():
        tqdm.write(f"metadata → {meta_path}")
    return 0 if failures == 0 else 1


@hydra.main(version_base=None, config_path="conf", config_name="benchmark_torch_plans")
def main(cfg: DictConfig) -> None:
    gpu = resolve_gpu(cfg.gpu)
    model = normalize_baseline_torch_model(cfg.model)
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    scale_factor = float(cfg.scale_factor)
    OmegaConf.update(cfg, "gpu", gpu, merge=True)
    OmegaConf.update(cfg, "model", model, merge=True)
    raise SystemExit(
        benchmark_torch_plans(
            gpu=gpu,
            benchmark=cfg.benchmark,
            scale_factor=scale_factor,
            model=model,
            warmup=int(cfg.warmup),
            runs=int(cfg.runs),
            limit=cfg.limit,
            run_config=cfg,
        )
    )


if __name__ == "__main__":
    main()
