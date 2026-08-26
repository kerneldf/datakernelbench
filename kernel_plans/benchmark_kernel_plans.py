"""
Correctness (vs baseline torch plan) and speedup (vs baseline torch.compile run_query).

Writes:

  logs/kernel_plans/<benchmark>/<sf>/<gpu>/<model>/<framework>/<level>/benchmark_kernel_plans.[log|json]
  results/<benchmark>/<sf>/<gpu>/<model>/<framework>/<level>/{validation.csv,timing.csv,metadata.json}

Run from repo root::

    poetry run python kernel_plans/benchmark_kernel_plans.py
    poetry run python kernel_plans/benchmark_kernel_plans.py benchmark=tpch scale_factor=1

Defaults: ``kernel_plans/conf/benchmark_kernel_plans.yaml``
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import csv
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from tqdm.auto import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.validate_torch_plans import VALIDATION_FIELDNAMES  # noqa: E402
from baseline.benchmark_torch_plans import (  # noqa: E402
    _csv_fieldnames,
    _format_csv_row,
    _row_failed,
    _row_from_times,
)
from kernel_plans.utils import (  # noqa: E402
    RUNS,
    WARMUP,
    baseline_plan_path,
    data_path,
    describe_stats,
    load_module_from_path,
    load_module_from_source,
    load_tables,
    try_reset_cuda_device,
    log_df,
    log_dir,
    output_dir,
    recover_after_gpu_query,
    result_had_cuda_error,
    resolve_gpu,
    setup_logging,
    tables_snapshot,
)
from results.paths import kernel_plan_run_dir, timing_csv, validation_csv  # noqa: E402

FAIL_CATEGORIES = {
    "error_not_found": "candidate kernel plan missing",
    "error_find_baseline": "baseline torch plan missing",
    "error_load_baseline": "baseline torch plan load error",
    "error_baseline_invalid": "baseline torch plan failed DuckDB validation",
    "error_load_candidate": "candidate plan load error",
    "error_run_baseline": "baseline run_query error",
    "error_run_candidate": "candidate run_query error",
    "mismatch_columns": "column names/order differ",
    "mismatch_rows": "row count differs",
    "mismatch_values": "cell values differ",
}


def _to_pandas(output, ref_columns: list[str]) -> pd.DataFrame:
    if isinstance(output, pd.DataFrame):
        return output
    if hasattr(output, "to_pandas"):
        return output.to_pandas()
    if isinstance(output, torch.Tensor):
        arr = output.detach().cpu().numpy().reshape(-1)
        col = ref_columns[0] if len(ref_columns) == 1 else "value"
        return pd.DataFrame({col: arr})
    if isinstance(output, tuple):
        def _as_numpy(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().numpy().reshape(-1)
            if hasattr(x, "to_pandas"):
                return x.to_pandas().to_numpy().reshape(-1)
            return np.asarray(x).reshape(-1)

        arrs = [_as_numpy(v) for v in output]
        names = ref_columns if len(arrs) == len(ref_columns) else [f"col_{i}" for i in range(len(arrs))]
        return pd.DataFrame({names[i]: arrs[i] for i in range(len(arrs))})
    col = ref_columns[0] if len(ref_columns) == 1 else "value"
    return pd.DataFrame({col: [output]})


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_object_dtype(out[c].dtype):
            sample = out[c].dropna().head(5).astype(str).tolist()
            if any(re.match(r"^\d{4}-\d{2}-\d{2}", s) for s in sample):
                out[c] = pd.to_datetime(out[c], errors="ignore")
    return out.sort_values(by=list(out.columns), kind="mergesort").reset_index(drop=True)


def compare_outputs(
    baseline_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    *,
    max_diffs: int = 5,
) -> tuple[str, list[str]]:
    sn, tn = _normalize(baseline_df), _normalize(candidate_df)
    col_list = list(sn.columns)
    tn_cols = list(tn.columns)
    header = f"table: {len(sn)} rows x {len(col_list)} columns: {col_list}"

    if col_list != tn_cols:
        msgs = [
            header,
            "column names/order differ",
            f"  baseline cols ({len(col_list)}): {col_list}",
            f"  candidate cols ({len(tn_cols)}): {tn_cols}",
        ]
        return "mismatch_columns", msgs

    if len(sn) != len(tn):
        return "mismatch_rows", [header, f"row count differs: baseline={len(sn)} candidate={len(tn)}"]

    col_diffs: list[tuple[str, str, float, float, np.ndarray, np.ndarray, np.ndarray]] = []
    total_bad = 0
    nrows, ncols = len(sn), len(col_list)

    for col in sn.columns:
        s, t = sn[col].to_numpy(), tn[col].to_numpy()
        if np.issubdtype(s.dtype, np.floating) or np.issubdtype(t.dtype, np.floating):
            sv, tv = s.astype(np.float64), t.astype(np.float64)
            atol = 1e-4 if (s.dtype == np.float32 or t.dtype == np.float32) else 1e-6
            bad = np.where(~np.isclose(sv, tv, atol=atol, rtol=atol, equal_nan=True))[0]
            if bad.size:
                col_diffs.append((col, "float", atol, atol, bad, sv, tv))
                total_bad += bad.size
        else:
            bad = np.where(s != t)[0]
            if bad.size:
                col_diffs.append((col, "exact", 0.0, 0.0, bad, s, t))
                total_bad += bad.size

    if not col_diffs:
        return "pass", []

    total_cells = nrows * ncols
    pct = 100.0 * total_bad / total_cells if total_cells else 0.0
    msgs = [
        header,
        f"mismatched: {total_bad}/{total_cells} cells ({pct:.1f}%) "
        f"across {len(col_diffs)}/{ncols} columns",
    ]
    for col, kind, atol, rtol, bad, sv, tv in sorted(col_diffs, key=lambda x: x[4].size, reverse=True):
        msgs.append(f"  {col}: {bad.size}/{nrows} rows")
        for i in bad[:max_diffs]:
            if kind == "float":
                msgs.append(f"    row {i}: baseline={sv[i]!r}  candidate={tv[i]!r}")
            else:
                msgs.append(f"    row {i}: baseline={sv[i]!r}  candidate={tv[i]!r}")
        if bad.size > max_diffs:
            msgs.append(f"    ... showing {max_diffs}/{bad.size} rows")
    return "mismatch_values", msgs


def _safe_cuda_sync() -> None:
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def _run_limit_ms(baseline_compile_ms: float, coef: float, *, floor_ms: float = 0) -> float | None:
    """``max(floor, coef × baseline_compile_ms)``; ``coef < 0`` disables the limit."""
    if coef < 0:
        return None
    return max(floor_ms, coef * baseline_compile_ms)


def _warmup_floor_ms(floor_min: float) -> float:
    """Convert a minimum wall-time floor from minutes to milliseconds."""
    return max(0.0, floor_min) * 60_000.0


class RunQueryTimeout(Exception):
    def __init__(self, phase: str, elapsed_ms: float, limit_ms: float):
        self.phase = phase
        self.elapsed_ms = elapsed_ms
        self.limit_ms = limit_ms
        super().__init__(f"{phase} {elapsed_ms:.1f}ms > limit {limit_ms:.1f}ms")


def _timeout_limit_expr(
    baseline_compile_ms: float,
    coef: float,
    limit_ms: float,
    *,
    floor_ms: float = 0,
    floor_min: float | None = None,
) -> str:
    if coef < 0:
        return f"{limit_ms:.1f}ms"
    if floor_min is not None and floor_min > 0:
        return (
            f"max({floor_min:g}min, {coef:g}×{baseline_compile_ms:.1f}ms)={limit_ms:.1f}ms"
        )
    if floor_ms > 0:
        return f"max({floor_ms:.0f}ms, {coef:g}×{baseline_compile_ms:.1f}ms)={limit_ms:.1f}ms"
    return f"{coef:g}×{baseline_compile_ms:.1f}ms={limit_ms:.1f}ms"


def _timeout_message(
    phase: str,
    exc: RunQueryTimeout,
    *,
    baseline_compile_ms: float,
    coef: float,
    floor_ms: float = 0,
    floor_min: float | None = None,
) -> str:
    limit_expr = _timeout_limit_expr(
        baseline_compile_ms,
        coef,
        exc.limit_ms,
        floor_ms=floor_ms,
        floor_min=floor_min,
    )
    return (
        f"run_query exceeded {phase} timeout: {exc.elapsed_ms:.1f}ms > {limit_expr} "
        f"(baseline_compile={baseline_compile_ms:.1f}ms)"
    )


_HARD_TIMEOUT_SLACK_S = 5.0
_RESET_CUDA_TIMEOUT_S = 10.0


def _reset_cuda_timed(timeout_s: float = _RESET_CUDA_TIMEOUT_S) -> None:
    """Best-effort device reset; never block longer than ``timeout_s``."""

    def _do() -> None:
        try_reset_cuda_device()

    t = threading.Thread(target=_do, daemon=True)
    t.start()
    t.join(timeout=timeout_s)


def _run_query_call(
    mod,
    tables: dict,
    *,
    limit_ms: float | None = None,
    phase: str = "run",
):
    """Run ``run_query``. When ``limit_ms`` is set, enforce a wall clock (thread join + CUDA
    reset) so hung kernels fail; also reject if elapsed time exceeds the limit after return.

    ``tables_snapshot`` runs outside the timed region; timing covers ``run_query`` + CUDA sync.
    """
    if limit_ms is not None:
        return _run_query_call_hard(
            mod,
            tables,
            limit_ms=limit_ms,
            phase=phase,
            slack_s=_HARD_TIMEOUT_SLACK_S,
        )
    snap = tables_snapshot(tables)
    _safe_cuda_sync()
    t0 = time.perf_counter()
    out = mod.run_query(snap)
    _safe_cuda_sync()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return out, elapsed_ms


def _run_query_call_hard(
    mod,
    tables: dict,
    *,
    limit_ms: float,
    phase: str,
    slack_s: float,
) -> tuple[object, float]:
    """Run ``run_query`` on a daemon thread; abort if wall limit exceeded (do not block on CUDA sync after)."""
    result: dict = {}

    def _runner() -> None:
        try:
            snap = tables_snapshot(tables)
            t0 = time.perf_counter()
            out = mod.run_query(snap)
            result["out"] = out
            result["elapsed_ms"] = (time.perf_counter() - t0) * 1000
        except Exception as exc:
            result["exc"] = exc

    t0 = time.perf_counter()
    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join(timeout=limit_ms / 1000.0 + slack_s)
    wall_ms = (time.perf_counter() - t0) * 1000
    if thread.is_alive():
        # Do not call cudaDeviceSynchronize here — it can hang 20+ min on a wedged GPU.
        _reset_cuda_timed()
        raise RunQueryTimeout(phase, wall_ms, limit_ms)
    if "exc" in result:
        raise result["exc"]
    elapsed_ms = result.get("elapsed_ms", wall_ms)
    if elapsed_ms > limit_ms:
        raise RunQueryTimeout(phase, elapsed_ms, limit_ms)
    return result["out"], elapsed_ms


def _run_query_df(
    mod,
    tables: dict,
    *,
    ref_columns: list[str] | None = None,
    limit_ms: float | None = None,
    phase: str = "run",
) -> pd.DataFrame:
    out, _ = _run_query_call(mod, tables, limit_ms=limit_ms, phase=phase)
    if ref_columns is None:
        ref_df = _to_pandas(out, [])
        ref_columns = list(ref_df.columns) if len(ref_df.columns) else ["value"]
    return _to_pandas(out, ref_columns)


def validate_vs_baseline(
    baseline_mod,
    candidate_mod,
    tables: dict,
    *,
    max_diffs: int = 5,
) -> tuple[str, str, str]:
    try:
        baseline_df = _run_query_df(baseline_mod, tables)
        ref_cols = list(baseline_df.columns)
    except Exception as exc:
        return "error_run_baseline", str(exc), traceback.format_exc()
    return validate_candidate_vs_ref(
        candidate_mod,
        tables,
        baseline_df=baseline_df,
        ref_columns=ref_cols,
        max_diffs=max_diffs,
    )


def validate_candidate_vs_ref(
    candidate_mod,
    tables: dict,
    *,
    baseline_df: pd.DataFrame,
    ref_columns: list[str],
    max_diffs: int = 5,
    limit_ms: float | None = None,
    phase: str = "correctness",
    baseline_compile_ms: float | None = None,
    timeout_coef: float = -1,
    timeout_floor_min: float = 0,
) -> tuple[str, str, str]:
    try:
        candidate_df = _run_query_df(
            candidate_mod,
            tables,
            ref_columns=ref_columns,
            limit_ms=limit_ms,
            phase=phase,
        )
    except RunQueryTimeout as exc:
        compile_ms = baseline_compile_ms if baseline_compile_ms is not None else 0.0
        return (
            "error_run_candidate",
            _timeout_message(
                phase,
                exc,
                baseline_compile_ms=compile_ms,
                coef=timeout_coef,
                floor_min=timeout_floor_min,
            ),
            "",
        )
    except Exception as exc:
        return "error_run_candidate", str(exc), traceback.format_exc()
    category, msgs = compare_outputs(baseline_df, candidate_df, max_diffs=max_diffs)
    return category, "\n".join(msgs), ""


def _timed_run_query(
    mod,
    tables: dict,
    *,
    limit_ms: float | None,
    phase: str,
) -> float:
    _, elapsed_ms = _run_query_call(mod, tables, limit_ms=limit_ms, phase=phase)
    return elapsed_ms


def _bench_run_query(
    mod,
    tables: dict,
    *,
    warmup: int = WARMUP,
    runs: int = RUNS,
    baseline_compile_ms: float | None = None,
    warmup_timeout_coef: float = -1,
    run_timeout_coef: float = -1,
    warmup_timeout_floor_min: float = 0,
) -> tuple[float, float, list[float], list[float]]:
    torch._dynamo.reset()
    warmup_limit = (
        _run_limit_ms(
            baseline_compile_ms,
            warmup_timeout_coef,
            floor_ms=_warmup_floor_ms(warmup_timeout_floor_min),
        )
        if baseline_compile_ms is not None
        else None
    )
    run_limit = (
        _run_limit_ms(baseline_compile_ms, run_timeout_coef)
        if baseline_compile_ms is not None
        else None
    )
    warmup_times: list[float] = []
    for _ in range(warmup):
        warmup_times.append(
            _timed_run_query(mod, tables, limit_ms=warmup_limit, phase="warmup")
        )
    times: list[float] = []
    for _ in range(runs):
        times.append(_timed_run_query(mod, tables, limit_ms=run_limit, phase="timed"))
    times_sorted = sorted(times)
    return (
        times_sorted[len(times_sorted) // 2],
        times_sorted[-1] - times_sorted[0],
        warmup_times,
        times,
    )


def _baseline_with_compile(baseline_path: Path):
    mod = load_module_from_path(baseline_path)
    if hasattr(mod, "_query_core"):
        mod._query_core = torch.compile(mod._query_core)
    return mod


def _baseline_timing_dict(
    baseline_ref: dict,
    *,
    candidate_ms: float | None = None,
    candidate_spread: float | None = None,
    min_speedup: float | None = None,
) -> dict:
    baseline_eager_ms = baseline_ref["baseline_eager_ms"]
    baseline_compile_ms = baseline_ref["baseline_compile_ms"]
    timing = {
        "baseline_eager_ms": round(baseline_eager_ms, 3),
        "baseline_eager_spread_ms": round(baseline_ref["baseline_eager_spread_ms"], 3),
        "baseline_compile_ms": round(baseline_compile_ms, 3),
        "baseline_compile_spread_ms": round(baseline_ref["baseline_compile_spread_ms"], 3),
    }
    if candidate_ms is not None:
        speedup_vs_eager = baseline_eager_ms / candidate_ms if candidate_ms > 0 else 0.0
        speedup_vs_compile = baseline_compile_ms / candidate_ms if candidate_ms > 0 else 0.0
        timing.update(
            {
                "candidate_ms": round(candidate_ms, 3),
                "candidate_spread_ms": round(candidate_spread or 0.0, 3),
                "speedup_vs_eager": round(speedup_vs_eager, 3),
                "speedup_vs_compile": round(speedup_vs_compile, 3),
                "min_speedup": min_speedup,
            }
        )
    return timing


def load_baseline_timing_index(
    benchmark: str,
    scale_factor: float,
    gpu: str,
) -> dict[str, dict[str, float]] | None:
    """Per-query eager/compile median_ms + range_ms from ``results/`` baseline timing CSVs."""
    eager_path = timing_csv(benchmark, scale_factor, gpu, "torch_eager")
    compile_path = timing_csv(benchmark, scale_factor, gpu, "torch_compile")
    if not eager_path.is_file() or not compile_path.is_file():
        return None

    eager_df = pd.read_csv(eager_path).set_index("id")
    compile_df = pd.read_csv(compile_path).set_index("id")
    common = eager_df.index.intersection(compile_df.index)
    if common.empty:
        return None

    out: dict[str, dict[str, float]] = {}
    for qid in common:
        q = str(qid)
        out[q] = {
            "baseline_eager_ms": float(eager_df.loc[qid, "median_ms"]),
            "baseline_eager_spread_ms": float(eager_df.loc[qid, "range_ms"]),
            "baseline_compile_ms": float(compile_df.loc[qid, "median_ms"]),
            "baseline_compile_spread_ms": float(compile_df.loc[qid, "range_ms"]),
        }
    return out


def load_baseline_validation_index(
    benchmark: str,
    scale_factor: float,
    gpu: str,
) -> dict[str, dict[str, str | bool]] | None:
    """Per-query pass/fail from ``results/.../baseline_torch_eager/validation.csv``."""
    vpath = validation_csv(benchmark, scale_factor, gpu, "torch_eager")
    if not vpath.is_file():
        return None

    df = pd.read_csv(vpath, dtype={"id": str, "failure": str}).fillna({"failure": ""})
    if df.empty:
        return None

    df = df.set_index("id")
    df["pass"] = df["pass"].astype(str).str.strip().str.lower().eq("true")
    return df.to_dict(orient="index")


def baseline_timing_results_paths(benchmark: str, scale_factor: float, gpu: str) -> tuple[Path, Path]:
    """Paths to eager and compile baseline ``timing.csv`` under ``results/``."""
    return (
        timing_csv(benchmark, scale_factor, gpu, "torch_eager"),
        timing_csv(benchmark, scale_factor, gpu, "torch_compile"),
    )


def prepare_baseline(
    query: str,
    tables: dict,
    *,
    benchmark: str,
    scale_factor: float,
    gpu: str,
    warmup: int = WARMUP,
    runs: int = RUNS,
    load_baseline_timing: bool = True,
    on_phase: Callable[[str], None] | None = None,
) -> dict:
    """Run baseline once: reference output + eager/compile timings for all later rounds."""
    def _phase(name: str) -> None:
        if on_phase is not None:
            on_phase(name)

    bpath = baseline_plan_path(benchmark, query)
    result: dict = {"query": query, "status": "fail", "correctness": None}

    if not bpath.is_file():
        result["correctness"] = "error_find_baseline"
        result["message"] = f"missing {bpath}"
        return result

    if load_baseline_timing:
        validation_index = load_baseline_validation_index(benchmark, scale_factor, gpu)
        if validation_index is not None:
            v = validation_index.get(query)
            if v is not None and not v["pass"]:
                vpath = validation_csv(benchmark, scale_factor, gpu, "torch_eager")
                failure = str(v["failure"] or "unknown")
                result["correctness"] = "error_baseline_invalid"
                result["message"] = (
                    f"baseline torch plan failed DuckDB validation ({failure}); "
                    f"reference output is incorrect — see {vpath}"
                )
                result["baseline_validation_failure"] = failure
                return result

    try:
        baseline_mod = load_module_from_path(bpath)
    except Exception as exc:
        result["correctness"] = "error_load_baseline"
        result["message"] = str(exc)
        result["traceback"] = traceback.format_exc()
        return result

    _phase("baseline")
    try:
        baseline_df = _run_query_df(baseline_mod, tables)
        ref_columns = list(baseline_df.columns)
    except Exception as exc:
        result["correctness"] = "error_run_baseline"
        result["message"] = str(exc)
        result["traceback"] = traceback.format_exc()
        return result

    timing_fallback: str | None = None
    if load_baseline_timing:
        timing_index = load_baseline_timing_index(benchmark, scale_factor, gpu)
        cached = timing_index.get(query) if timing_index else None
        if cached is not None:
            _phase("baseline_timing_cached")
            return {
                "query": query,
                "status": "ok",
                "baseline_df": baseline_df,
                "ref_columns": ref_columns,
                "baseline_timing_source": "results",
                **cached,
            }
        eager_path, compile_path = baseline_timing_results_paths(benchmark, scale_factor, gpu)
        if timing_index is None:
            timing_fallback = (
                f"missing baseline timing CSVs: {eager_path} and/or {compile_path}"
            )
        else:
            timing_fallback = f"{query} not in baseline timing CSVs ({eager_path.parent})"

    _phase("bench_baseline")
    baseline_eager_ms, baseline_eager_spread, _, _ = _bench_run_query(
        load_module_from_path(bpath), tables, warmup=warmup, runs=runs
    )
    baseline_compile_ms, baseline_compile_spread, _, _ = _bench_run_query(
        _baseline_with_compile(bpath), tables, warmup=warmup, runs=runs
    )

    out = {
        "query": query,
        "status": "ok",
        "baseline_df": baseline_df,
        "ref_columns": ref_columns,
        "baseline_eager_ms": baseline_eager_ms,
        "baseline_eager_spread_ms": baseline_eager_spread,
        "baseline_compile_ms": baseline_compile_ms,
        "baseline_compile_spread_ms": baseline_compile_spread,
        "baseline_timing_source": "bench",
    }
    if timing_fallback is not None:
        out["baseline_timing_fallback"] = timing_fallback
    return out


def benchmark_candidate(
    query: str,
    tables: dict,
    baseline_ref: dict,
    *,
    candidate_path: Path | None = None,
    candidate_source: str | None = None,
    min_speedup: float = 1.05,
    warmup: int = WARMUP,
    runs: int = RUNS,
    max_diffs: int = 5,
    warmup_timeout_coef: float = -1,
    run_timeout_coef: float = -1,
    warmup_timeout_floor_min: float = 0,
    on_phase: Callable[[str], None] | None = None,
) -> dict:
    """Validate and bench a candidate against a precomputed baseline reference."""
    def _phase(name: str) -> None:
        if on_phase is not None:
            on_phase(name)

    if (candidate_path is None) == (candidate_source is None):
        raise ValueError("pass exactly one of candidate_path or candidate_source")

    result: dict = {"query": query, "status": "fail", "correctness": None, "speedup": None}

    _phase("load_candidate")
    try:
        if candidate_source is not None:
            candidate_mod = load_module_from_source(candidate_source, filename=f"{query}.py")
        else:
            candidate_mod = load_module_from_path(candidate_path)  # type: ignore[arg-type]
    except Exception as exc:
        result["correctness"] = "error_load_candidate"
        result["message"] = str(exc)
        result["traceback"] = traceback.format_exc()
        return result

    _phase("correctness")
    compile_ms = baseline_ref["baseline_compile_ms"]
    warmup_limit = _run_limit_ms(
        compile_ms,
        warmup_timeout_coef,
        floor_ms=_warmup_floor_ms(warmup_timeout_floor_min),
    )
    category, message, tb = validate_candidate_vs_ref(
        candidate_mod,
        tables,
        baseline_df=baseline_ref["baseline_df"],
        ref_columns=baseline_ref["ref_columns"],
        max_diffs=max_diffs,
        limit_ms=warmup_limit,
        phase="correctness",
        baseline_compile_ms=compile_ms,
        timeout_coef=warmup_timeout_coef,
        timeout_floor_min=warmup_timeout_floor_min,
    )
    result["correctness"] = category
    result["message"] = message
    if tb:
        result["traceback"] = tb
    if category != "pass":
        return result

    _phase("bench_candidate")
    source_path = candidate_path if candidate_path is not None else Path(f"{query}.py")
    try:
        candidate_ms, candidate_spread, warmup_times, run_times = _bench_run_query(
            candidate_mod,
            tables,
            warmup=warmup,
            runs=runs,
            baseline_compile_ms=baseline_ref["baseline_compile_ms"],
            warmup_timeout_coef=warmup_timeout_coef,
            run_timeout_coef=run_timeout_coef,
            warmup_timeout_floor_min=warmup_timeout_floor_min,
        )
    except RunQueryTimeout as exc:
        coef = run_timeout_coef if exc.phase == "timed" else warmup_timeout_coef
        floor_min = None if exc.phase == "timed" else warmup_timeout_floor_min
        result["correctness"] = "error_run_candidate"
        result["message"] = _timeout_message(
            exc.phase,
            exc,
            baseline_compile_ms=compile_ms,
            coef=coef,
            floor_min=floor_min,
        )
        return result
    timing = _baseline_timing_dict(
        baseline_ref,
        candidate_ms=candidate_ms,
        candidate_spread=candidate_spread,
        min_speedup=min_speedup,
    )
    result["timing"] = timing
    result["speedup"] = timing["speedup_vs_compile"]
    result["warmup_times_ms"] = warmup_times
    result["run_times_ms"] = run_times
    result["source_path"] = str(source_path.resolve() if source_path.is_file() else source_path)

    if timing["speedup_vs_compile"] >= min_speedup:
        result["status"] = "pass"
    else:
        result["status"] = "no_speedup"
    return result


def benchmark_query(
    query: str,
    tables: dict,
    *,
    benchmark: str,
    scale_factor: float,
    gpu: str,
    candidate_path: Path | None = None,
    candidate_source: str | None = None,
    min_speedup: float = 1.05,
    warmup: int = WARMUP,
    runs: int = RUNS,
    max_diffs: int = 5,
    load_baseline_timing: bool = True,
    warmup_timeout_coef: float = -1,
    run_timeout_coef: float = -1,
    warmup_timeout_floor_min: float = 0,
    on_phase: Callable[[str], None] | None = None,
) -> dict:
    def _phase(name: str) -> None:
        if on_phase is not None:
            on_phase(name)

    if (candidate_path is None) == (candidate_source is None):
        raise ValueError("pass exactly one of candidate_path or candidate_source")

    baseline_ref = prepare_baseline(
        query,
        tables,
        benchmark=benchmark,
        scale_factor=scale_factor,
        gpu=gpu,
        warmup=warmup,
        runs=runs,
        load_baseline_timing=load_baseline_timing,
        on_phase=_phase,
    )
    if baseline_ref.get("status") != "ok":
        return {
            "query": query,
            "status": "fail",
            "correctness": baseline_ref.get("correctness"),
            "message": baseline_ref.get("message", ""),
            "traceback": baseline_ref.get("traceback"),
            "speedup": None,
        }

    return benchmark_candidate(
        query,
        tables,
        baseline_ref,
        candidate_path=candidate_path,
        candidate_source=candidate_source,
        min_speedup=min_speedup,
        warmup=warmup,
        runs=runs,
        max_diffs=max_diffs,
        warmup_timeout_coef=warmup_timeout_coef,
        run_timeout_coef=run_timeout_coef,
        warmup_timeout_floor_min=warmup_timeout_floor_min,
        on_phase=_phase,
    )


def _missing_candidate_result(
    query: str,
    candidate_path: Path,
    *,
    tables: dict | None = None,
    benchmark: str | None = None,
    scale_factor: float | None = None,
    gpu: str | None = None,
    warmup: int = WARMUP,
    runs: int = RUNS,
    load_baseline_timing: bool = True,
) -> dict:
    result: dict = {
        "query": query,
        "status": "fail",
        "correctness": "error_not_found",
        "message": f"missing {candidate_path}",
        "speedup": None,
    }
    if tables is None or benchmark is None or scale_factor is None or gpu is None:
        return result
    baseline_ref = prepare_baseline(
        query,
        tables,
        benchmark=benchmark,
        scale_factor=scale_factor,
        gpu=gpu,
        warmup=warmup,
        runs=runs,
        load_baseline_timing=load_baseline_timing,
    )
    if baseline_ref.get("status") == "ok":
        result["timing"] = _baseline_timing_dict(baseline_ref)
    return result


def _log_query_result(log, r: dict, *, debug: bool = False) -> None:
    q = r["query"]
    log.info("---- {} ----", q)
    log.info("status={} correctness={}", r["status"], r["correctness"])
    if r.get("timing"):
        t = r["timing"]
        if t.get("candidate_ms") is not None:
            log.info(
                "baseline_eager={}ms baseline_compile={}ms candidate={}ms speedup={}x",
                t["baseline_eager_ms"],
                t["baseline_compile_ms"],
                t["candidate_ms"],
                t.get("speedup_vs_compile"),
            )
        else:
            log.info(
                "baseline_eager={}ms baseline_compile={}ms (no candidate)",
                t["baseline_eager_ms"],
                t["baseline_compile_ms"],
            )
    elif r.get("message"):
        log.info("{}", r["message"])
    if debug and r.get("traceback"):
        log.debug("traceback:\n{}", r["traceback"])
    log.info("")


def _capped_speedup(speedup: float | None, *, min_speedup: float) -> float:
    """Use actual speedup when >= min; otherwise treat as baseline (1.0x)."""
    if speedup is not None and speedup >= min_speedup:
        return speedup
    return 1.0


_COHORTS = (
    ("all queries", "all_queries_capped", "all_queries_capped_eager", "all_queries"),
    ("correctness pass", "correctness_pass_capped", "correctness_pass_capped_eager", "correctness_pass"),
    ("speedup pass", "speedup_observed", "speedup_observed_eager", "speedup_pass"),
)


def _performance_summary(micro: dict, macro: dict) -> dict:
    overview: list[dict] = []
    distribution: list[dict] = []
    for label, compile_key, eager_key, macro_key in _COHORTS:
        cs, es, m = micro.get(compile_key), micro.get(eager_key), macro.get(macro_key)
        if not cs and not m:
            continue
        n = int(cs["count"]) if cs else int(m["n"])
        row: dict = {"cohort": label, "n": n}
        if cs:
            row["micro_speedup_vs_compile"] = cs["mean"]
            if m:
                row["macro_speedup_vs_compile"] = m["speedup_vs_compile"]
        if es:
            row["micro_speedup_vs_eager"] = es["mean"]
            if m:
                row["macro_speedup_vs_eager"] = m["speedup_vs_eager"]
        if m:
            row["mean_eager_ms"] = round(m["baseline_eager_sum_ms"] / n, 3)
            row["mean_compile_ms"] = round(m["baseline_compile_sum_ms"] / n, 3)
            row["mean_candidate_ms"] = round(m["candidate_effective_sum_ms"] / n, 3)
        overview.append(row)
        if cs:
            distribution.append({"cohort": label, **cs})
    return {"overview": overview, "distribution": distribution}


def _log_performance_summary(log, summary: dict, *, min_speedup: float) -> None:
    def _x(key: str, r: dict) -> str:
        return f"{r[key]:.2f}x" if key in r else "—"

    log.info("")
    log.info("---- performance summary ----")
    log.info("")
    log.info(
        "overview (< {:.2f}x -> 1.0x micro for all/correct; fail/no_speedup -> compile ms for candidate):",
        min_speedup,
    )
    overview_log = [
        {
            "cohort": r["cohort"],
            "n": r["n"],
            "micro compile": _x("micro_speedup_vs_compile", r),
            "macro compile": (
                f"*{r['macro_speedup_vs_compile']:.2f}x*"
                if "macro_speedup_vs_compile" in r
                else "—"
            ),
            "micro eager": _x("micro_speedup_vs_eager", r),
            "macro eager": _x("macro_speedup_vs_eager", r),
            "eager ms": f"{r['mean_eager_ms']:.0f}ms" if "mean_eager_ms" in r else "—",
            "compile ms": f"{r['mean_compile_ms']:.0f}ms" if "mean_compile_ms" in r else "—",
            "candidate ms": f"{r['mean_candidate_ms']:.0f}ms" if "mean_candidate_ms" in r else "—",
        }
        for r in summary["overview"]
    ]
    log_df(log, pd.DataFrame(overview_log))
    log.info("")
    log.info("speedup vs compile — per-query distribution:")
    dist_df = pd.DataFrame(summary["distribution"])
    log_df(log, dist_df[["cohort", *[c for c in dist_df.columns if c != "cohort"]]])


def _effective_candidate_ms(r: dict) -> float | None:
    """For macro sums: use measured candidate when speedup pass, else baseline compile."""
    t = r.get("timing")
    if not t:
        return None
    if r.get("status") == "pass":
        return t["candidate_ms"]
    return t["baseline_compile_ms"]


def _macro_timing_ms(
    results: dict[str, dict],
    *,
    pred,
    use_effective_candidate: bool,
) -> dict | None:
    eager_sum = compile_sum = candidate_sum = 0.0
    n = 0
    for r in results.values():
        if not pred(r):
            continue
        t = r.get("timing")
        if not t:
            continue
        cand = _effective_candidate_ms(r) if use_effective_candidate else t.get("candidate_ms")
        if cand is None:
            continue
        n += 1
        eager_sum += t["baseline_eager_ms"]
        compile_sum += t["baseline_compile_ms"]
        candidate_sum += cand
    if n == 0:
        return None
    return {
        "n": n,
        "baseline_eager_sum_ms": round(eager_sum, 3),
        "baseline_compile_sum_ms": round(compile_sum, 3),
        "candidate_effective_sum_ms": round(candidate_sum, 3),
        "speedup_vs_compile": round(compile_sum / candidate_sum, 3) if candidate_sum > 0 else 0.0,
        "speedup_vs_eager": round(eager_sum / candidate_sum, 3) if candidate_sum > 0 else 0.0,
    }


def _is_speedup_pass(r: dict) -> bool:
    return r.get("status") == "pass"


def _is_correct(r: dict) -> bool:
    return r.get("correctness") == "pass"


def _compute_aggregate(
    results: dict[str, dict],
    *,
    total: int,
    min_speedup: float,
) -> dict:
    speedup_pass = [q for q, r in results.items() if r["status"] == "pass"]
    no_speedup = [q for q, r in results.items() if r["status"] == "no_speedup"]
    correctness_pass = [q for q, r in results.items() if r.get("correctness") == "pass"]
    failed = [q for q, r in results.items() if r["status"] == "fail"]

    by_category: dict[str, list[str]] = {}
    for q, r in results.items():
        cat = r.get("correctness")
        if cat and cat != "pass":
            by_category.setdefault(cat, []).append(q)

    def _eager_speedup(r: dict) -> float | None:
        timing = r.get("timing") or {}
        return timing.get("speedup_vs_eager")

    all_capped = [
        _capped_speedup(r.get("speedup"), min_speedup=min_speedup) for r in results.values()
    ]
    all_capped_eager = [
        _capped_speedup(_eager_speedup(r), min_speedup=min_speedup) for r in results.values()
    ]
    correct_capped = [
        _capped_speedup(r.get("speedup"), min_speedup=min_speedup)
        for r in results.values()
        if r.get("correctness") == "pass"
    ]
    correct_capped_eager = [
        _capped_speedup(_eager_speedup(r), min_speedup=min_speedup)
        for r in results.values()
        if r.get("correctness") == "pass"
    ]
    speedup_observed = [r["speedup"] for r in results.values() if r["status"] == "pass"]
    speedup_observed_eager = [_eager_speedup(r) for r in results.values() if r["status"] == "pass"]

    speedup_micro = {
        "note": f"per-query speedup; values < {min_speedup:.2f}x capped at 1.0x for all/correct",
        "all_queries_capped": describe_stats(all_capped),
        "all_queries_capped_eager": describe_stats(all_capped_eager),
        "correctness_pass_capped": describe_stats(correct_capped),
        "correctness_pass_capped_eager": describe_stats(correct_capped_eager),
        "speedup_observed": describe_stats(speedup_observed),
        "speedup_observed_eager": describe_stats(speedup_observed_eager),
    }
    timing_macro_ms = {
        "note": "sum of per-query median times; non-pass candidate uses baseline_compile_ms",
        "all_queries": _macro_timing_ms(results, pred=lambda r: r.get("timing") is not None, use_effective_candidate=True),
        "correctness_pass": _macro_timing_ms(results, pred=_is_correct, use_effective_candidate=True),
        "speedup_pass": _macro_timing_ms(results, pred=_is_speedup_pass, use_effective_candidate=False),
    }
    return {
        "queries_total": total,
        "correctness_pass": len(correctness_pass),
        "speedup_pass": len(speedup_pass),
        "no_speedup": len(no_speedup),
        "failed": len(failed),
        "correctness_pass_queries": sorted(correctness_pass),
        "speedup_pass_queries": sorted(speedup_pass),
        "no_speedup_queries": sorted(no_speedup),
        "failed_by_category": {
            FAIL_CATEGORIES[k]: sorted(v) for k, v in by_category.items()
        },
        "speedup_micro": speedup_micro,
        "timing_macro_ms": timing_macro_ms,
        "summary": _performance_summary(speedup_micro, timing_macro_ms),
    }


def _log_summary(
    log,
    results: dict[str, dict],
    aggregate: dict,
    *,
    total: int,
    min_speedup: float,
    log_path: Path,
    json_path: Path,
) -> None:
    speedup_pass = aggregate["speedup_pass_queries"]
    no_speedup = aggregate["no_speedup_queries"]
    correctness_pass = aggregate["correctness_pass_queries"]
    failed = aggregate["failed"]
    by_category = {
        k: v for k, v in aggregate.get("failed_by_category", {}).items() if v
    }

    log.info("---- summary ----")
    log.info("")
    log.info("queries total: {}", total)
    log.info(
        "correctness pass: {}/{} ({:.1f}%) — {}",
        len(correctness_pass),
        total,
        100.0 * len(correctness_pass) / total if total else 0.0,
        ", ".join(correctness_pass) or "(none)",
    )
    log.info(
        "speedup >= {:.2f}x: {}/{} ({:.1f}%) — {}",
        min_speedup,
        len(speedup_pass),
        total,
        100.0 * len(speedup_pass) / total if total else 0.0,
        ", ".join(speedup_pass) or "(none)",
    )
    if no_speedup:
        log.info(
            "correct but below min speedup: {}/{} — {}",
            len(no_speedup),
            total,
            ", ".join(no_speedup),
        )
    if failed:
        log.info("failed: {}/{}", failed, total)
        log.info("failures by category:")
        for label, queries in by_category.items():
            log.info("  {}: {} — {}", label, len(queries), ", ".join(queries))
    else:
        log.info("failed: 0/{}", total)

    log.info("")
    log.info("log: {}", log_path)
    log.info("json: {}", json_path)

    _log_performance_summary(log, aggregate["summary"], min_speedup=min_speedup)


def _bench_worker_cmd(
    query: str,
    *,
    gpu: str,
    framework: str,
    level: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    min_speedup: float,
    max_diffs: int,
    warmup: int,
    runs: int,
    load_baseline_timing: bool,
    warmup_timeout_coef: float,
    run_timeout_coef: float,
    warmup_timeout_floor_min: float,
    debug: bool,
) -> list[str]:
    script = str(_ROOT / "kernel_plans" / "benchmark_kernel_plans.py")
    return [
        sys.executable,
        script,
        f"query={query}",
        f"gpu={gpu}",
        f"framework={framework}",
        f"level={level}",
        f"benchmark={benchmark}",
        f"scale_factor={scale_factor}",
        f"model={model}",
        f"min_speedup={min_speedup}",
        f"max_diffs={max_diffs}",
        f"warmup={warmup}",
        f"runs={runs}",
        f"load_baseline_timing={str(load_baseline_timing).lower()}",
        f"warmup_timeout_coef={warmup_timeout_coef}",
        f"run_timeout_coef={run_timeout_coef}",
        f"warmup_timeout_floor_min={warmup_timeout_floor_min}",
        f"debug={str(debug).lower()}",
        "isolate_queries=false",
    ]


def _validation_row_from_result(r: dict) -> dict[str, str]:
    q = r["query"]
    if r.get("correctness") == "pass":
        return {"id": q, "pass": "true", "failure": ""}
    failure = str(r.get("correctness") or r.get("status") or "fail")
    return {"id": q, "pass": "false", "failure": failure}


def _write_kernel_plan_results(
    *,
    sql_files: list[Path],
    results: dict[str, dict],
    results_dir: Path,
    plan_out_dir: Path,
    warmup: int,
    runs: int,
    metadata: dict,
    log,
) -> None:
    """Write validation.csv, timing.csv, and metadata.json under ``results/``."""
    validation_path = results_dir / "validation.csv"
    timing_path = results_dir / "timing.csv"
    meta_path = results_dir / "metadata.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    for path in (validation_path, timing_path, meta_path):
        if path.is_file():
            path.unlink()

    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    timing_fieldnames = _csv_fieldnames(warmup=warmup, runs=runs)
    with validation_path.open("w", newline="", encoding="utf-8") as vf, timing_path.open(
        "w", newline="", encoding="utf-8"
    ) as tf:
        vwriter = csv.DictWriter(vf, fieldnames=VALIDATION_FIELDNAMES)
        twriter = csv.DictWriter(tf, fieldnames=timing_fieldnames, extrasaction="ignore")
        vwriter.writeheader()
        twriter.writeheader()
        for sql_file in sql_files:
            q = sql_file.stem
            py_path = plan_out_dir / f"{q}.py"
            r = results.get(q)
            if r is None:
                vwriter.writerow({"id": q, "pass": "false", "failure": "error_not_run"})
                twriter.writerow(
                    _format_csv_row(
                        _row_failed(query=q, source_path=py_path, warmup=warmup, runs=runs)
                    )
                )
                continue

            vwriter.writerow(_validation_row_from_result(r))
            warmup_times = r.get("warmup_times_ms")
            run_times = r.get("run_times_ms")
            source = Path(r.get("source_path", py_path))
            if warmup_times and run_times:
                twriter.writerow(
                    _format_csv_row(
                        _row_from_times(
                            query=q,
                            source_path=source,
                            warmup_times=warmup_times,
                            run_times=run_times,
                        )
                    )
                )
            else:
                twriter.writerow(
                    _format_csv_row(
                        _row_failed(query=q, source_path=source, warmup=warmup, runs=runs)
                    )
                )

    log.info("")
    log.info("---- results ----")
    log.info("results dir: {}", results_dir)
    log.info("validation: {}", validation_path)
    log.info("timing: {}", timing_path)
    log.info("metadata: {}", meta_path)


def benchmark_single_query(
    query: str,
    *,
    gpu: str,
    framework: str,
    level: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    min_speedup: float = 1.05,
    warmup: int = WARMUP,
    runs: int = RUNS,
    max_diffs: int = 5,
    load_baseline_timing: bool = True,
    warmup_timeout_coef: float = -1,
    run_timeout_coef: float = -1,
    warmup_timeout_floor_min: float = 0,
    debug: bool = False,
) -> int:
    """Benchmark one query in a worker subprocess; result JSON on stdout for the parent."""
    out_dir = output_dir(benchmark, scale_factor, gpu, model, framework, level)
    tables = load_tables(data_path(benchmark, scale_factor))
    py_path = out_dir / f"{query}.py"

    if not py_path.is_file():
        r = _missing_candidate_result(
            query,
            py_path,
            tables=tables,
            benchmark=benchmark,
            scale_factor=scale_factor,
            gpu=gpu,
            warmup=warmup,
            runs=runs,
            load_baseline_timing=load_baseline_timing,
        )
    else:
        r = benchmark_query(
            query,
            tables,
            benchmark=benchmark,
            scale_factor=scale_factor,
            gpu=gpu,
            candidate_path=py_path,
            min_speedup=min_speedup,
            warmup=warmup,
            runs=runs,
            max_diffs=max_diffs,
            load_baseline_timing=load_baseline_timing,
            warmup_timeout_coef=warmup_timeout_coef,
            run_timeout_coef=run_timeout_coef,
            warmup_timeout_floor_min=warmup_timeout_floor_min,
        )
    print(json.dumps(r), flush=True)
    return 0 if r.get("status") == "pass" else 1


def benchmark_all(
    *,
    gpu: str,
    framework: str,
    level: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    limit: int | None = None,
    min_speedup: float = 1.05,
    warmup: int = WARMUP,
    runs: int = RUNS,
    max_diffs: int = 5,
    load_baseline_timing: bool = True,
    warmup_timeout_coef: float = -1,
    run_timeout_coef: float = -1,
    warmup_timeout_floor_min: float = 0,
    debug: bool = False,
    isolate_queries: bool = True,
) -> int:
    out_dir = output_dir(benchmark, scale_factor, gpu, model, framework, level)
    ldir = log_dir(benchmark, scale_factor, gpu, model, framework, level)
    ldir.mkdir(parents=True, exist_ok=True)

    sql_dir = _ROOT / "benchmarks" / benchmark / "sql_queries"
    sql_files = sorted(sql_dir.glob("q*.sql"))
    if limit is not None:
        sql_files = sql_files[:limit]

    log_path = ldir / "benchmark_kernel_plans.log"
    json_path = log_path.with_suffix(".json")
    log = setup_logging(log_path, debug=debug)

    if not sql_files:
        log.error("No SQL files in {}", sql_dir)
        return 1

    tables = load_tables(data_path(benchmark, scale_factor)) if not isolate_queries else None
    results: dict[str, dict] = {}
    gpu_usable = True

    log.info("gpu={} framework={} level={}", gpu, framework, level)
    log.info("benchmark={} scale_factor={} model={}", benchmark, scale_factor, model)
    log.info("min_speedup={} warmup={} runs={} load_baseline_timing={}", min_speedup, warmup, runs, load_baseline_timing)
    if run_timeout_coef >= 0 or warmup_timeout_coef >= 0:
        log.info(
            "candidate timeouts: warmup={}× compile (floor {}ms), timed={}× compile (-1=off)",
            warmup_timeout_coef,
            warmup_timeout_floor_min,
            run_timeout_coef,
        )
    if load_baseline_timing:
        timing_index = load_baseline_timing_index(benchmark, scale_factor, gpu)
        validation_index = load_baseline_validation_index(benchmark, scale_factor, gpu)
        if timing_index:
            eager_path, _ = baseline_timing_results_paths(benchmark, scale_factor, gpu)
            log.info("baseline timing: using results/ ({} queries under {})", len(timing_index), eager_path.parent)
        else:
            eager_path, compile_path = baseline_timing_results_paths(benchmark, scale_factor, gpu)
            log.warning(
                "baseline timing: results/ CSVs not found ({} / {}) — benching baseline on demand",
                eager_path,
                compile_path,
            )
        if validation_index:
            vpath = validation_csv(benchmark, scale_factor, gpu, "torch_eager")
            n_fail = sum(1 for v in validation_index.values() if not v["pass"])
            log.info(
                "baseline validation: using results/ ({} queries, {} failed — skip those) from {}",
                len(validation_index),
                n_fail,
                vpath,
            )
    else:
        log.info("baseline timing: load_baseline_timing=false — benching baseline each query")
    log.info(
        "timing: baseline_eager, baseline_compile, and candidate each get "
        "separate {} warmup + {} timed runs when benched on demand",
        warmup,
        runs,
    )
    log.info("isolate_queries={} (fresh CUDA subprocess per query)", isolate_queries)
    log.info("")
    log.info("---- per-query ----")
    log.info("")

    pbar = tqdm(sql_files, desc=f"bench {gpu}/{framework}/{level}/{benchmark}")
    for sql_file in pbar:
        if not gpu_usable:
            log.error(
                "Stopping benchmark: GPU context unrecoverable after CUDA error "
                "(restart the process to continue remaining queries)"
            )
            break
        q = sql_file.stem
        pbar.set_postfix(query=q)

        if isolate_queries:
            completed = subprocess.run(
                _bench_worker_cmd(
                    q,
                    gpu=gpu,
                    framework=framework,
                    level=level,
                    benchmark=benchmark,
                    scale_factor=scale_factor,
                    model=model,
                    min_speedup=min_speedup,
                    max_diffs=max_diffs,
                    warmup=warmup,
                    runs=runs,
                    load_baseline_timing=load_baseline_timing,
                    warmup_timeout_coef=warmup_timeout_coef,
                    run_timeout_coef=run_timeout_coef,
                    warmup_timeout_floor_min=warmup_timeout_floor_min,
                    debug=debug,
                ),
                cwd=str(_ROOT),
                capture_output=True,
                text=True,
            )
            stdout = (completed.stdout or "").strip()
            if stdout:
                try:
                    r = json.loads(stdout)
                except json.JSONDecodeError:
                    r = {
                        "query": q,
                        "status": "fail",
                        "correctness": None,
                        "message": f"worker returned invalid JSON: {stdout[:200]}",
                        "speedup": None,
                    }
            else:
                r = {
                    "query": q,
                    "status": "fail",
                    "correctness": None,
                    "message": (completed.stderr or "worker produced no output").strip(),
                    "speedup": None,
                }
            if completed.returncode != 0:
                log.warning("{} worker exited with code {}", q, completed.returncode)
            results[q] = r
            _log_query_result(log, r, debug=debug)
            continue

        py_path = out_dir / f"{q}.py"
        if not py_path.is_file():
            r = _missing_candidate_result(
                q,
                py_path,
                tables=tables,
                benchmark=benchmark,
                scale_factor=scale_factor,
                gpu=gpu,
                warmup=warmup,
                runs=runs,
                load_baseline_timing=load_baseline_timing,
            )
            results[q] = r
            _log_query_result(log, r, debug=debug)
            continue

        r = benchmark_query(
            q,
            tables,
            benchmark=benchmark,
            scale_factor=scale_factor,
            gpu=gpu,
            candidate_path=py_path,
            min_speedup=min_speedup,
            warmup=warmup,
            runs=runs,
            max_diffs=max_diffs,
            load_baseline_timing=load_baseline_timing,
            warmup_timeout_coef=warmup_timeout_coef,
            run_timeout_coef=run_timeout_coef,
            warmup_timeout_floor_min=warmup_timeout_floor_min,
        )
        results[q] = r
        _log_query_result(log, r, debug=debug)
        if not recover_after_gpu_query(
            tables,
            query=q,
            had_cuda_error=result_had_cuda_error(r),
            benchmark=benchmark,
            scale_factor=scale_factor,
            log=log,
        ):
            gpu_usable = False

    aggregate = _compute_aggregate(results, total=len(sql_files), min_speedup=min_speedup)

    json_path.write_text(
        json.dumps(
            {
                "gpu": gpu,
                "framework": framework,
                "level": level,
                "benchmark": benchmark,
                "scale_factor": scale_factor,
                "min_speedup": min_speedup,
                "aggregate": aggregate,
                "queries": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    _log_summary(
        log,
        results,
        aggregate,
        total=len(sql_files),
        min_speedup=min_speedup,
        log_path=log_path,
        json_path=json_path,
    )

    _write_kernel_plan_results(
        sql_files=sql_files,
        results=results,
        results_dir=kernel_plan_run_dir(benchmark, scale_factor, gpu, model, framework, level),
        plan_out_dir=out_dir,
        warmup=warmup,
        runs=runs,
        metadata={
            "benchmark": benchmark,
            "scale_factor": scale_factor,
            "gpu": gpu,
            "model": model,
            "framework": framework,
            "level": level,
            "min_speedup": min_speedup,
            "warmup": warmup,
            "runs": runs,
            "max_diffs": max_diffs,
            "load_baseline_timing": load_baseline_timing,
            "warmup_timeout_coef": warmup_timeout_coef,
            "run_timeout_coef": run_timeout_coef,
            "warmup_timeout_floor_min": warmup_timeout_floor_min,
            "limit": limit,
            "isolate_queries": isolate_queries,
            "resolved_gpu": gpu,
        },
        log=log,
    )

    speedup_pass = sum(1 for r in results.values() if r["status"] == "pass")
    return 0 if speedup_pass == len(sql_files) else 1


@hydra.main(version_base=None, config_path="conf", config_name="benchmark_kernel_plans")
def main(cfg: DictConfig) -> None:
    gpu = resolve_gpu(cfg.gpu)

    if cfg.query is not None:
        raise SystemExit(
            benchmark_single_query(
                cfg.query,
                gpu=gpu,
                framework=cfg.framework,
                level=cfg.level,
                benchmark=cfg.benchmark,
                scale_factor=cfg.scale_factor,
                model=cfg.model,
                min_speedup=cfg.min_speedup,
                warmup=cfg.warmup,
                runs=cfg.runs,
                max_diffs=cfg.max_diffs,
                load_baseline_timing=cfg.load_baseline_timing,
                warmup_timeout_coef=cfg.warmup_timeout_coef,
                run_timeout_coef=cfg.run_timeout_coef,
                warmup_timeout_floor_min=cfg.warmup_timeout_floor_min,
                debug=cfg.debug,
            )
        )

    raise SystemExit(
        benchmark_all(
            gpu=gpu,
            framework=cfg.framework,
            level=cfg.level,
            benchmark=cfg.benchmark,
            scale_factor=cfg.scale_factor,
            model=cfg.model,
            limit=cfg.limit,
            min_speedup=cfg.min_speedup,
            warmup=cfg.warmup,
            runs=cfg.runs,
            max_diffs=cfg.max_diffs,
            load_baseline_timing=cfg.load_baseline_timing,
            warmup_timeout_coef=cfg.warmup_timeout_coef,
            run_timeout_coef=cfg.run_timeout_coef,
            warmup_timeout_floor_min=cfg.warmup_timeout_floor_min,
            debug=cfg.debug,
            isolate_queries=cfg.isolate_queries,
        )
    )


if __name__ == "__main__":
    main()
