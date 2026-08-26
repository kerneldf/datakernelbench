"""Shared helpers for baseline torch plan scripts."""

from __future__ import annotations

import importlib.util
import re
import traceback
import types
from pathlib import Path

import cudf
import duckdb
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = ROOT / "benchmarks"
BASELINE_OUTPUTS_DIR = ROOT / "outputs" / "baseline"
BASELINE_LOGS_DIR = ROOT / "logs" / "baseline"


def sf_tag(scale_factor: float) -> str:
    """Directory tag: sf1, sf10, sf0_01 (underscore only when scale_factor < 1)."""
    sf = float(scale_factor)
    if sf < 1:
        return f"sf{str(sf).replace('.', '_')}"
    if sf == int(sf):
        return f"sf{int(sf)}"
    return f"sf{str(sf).replace('.', '_')}"


def data_dir(
    benchmark: str,
    scale_factor: float,
    benchmark_root: str | Path = "benchmarks",
) -> Path:
    return Path(benchmark_root) / benchmark / "data" / sf_tag(scale_factor)


def json_plans_dir(
    benchmark: str,
    scale_factor: float,
    benchmark_root: str | Path = "benchmarks",
) -> Path:
    return Path(benchmark_root) / benchmark / "json_plans" / sf_tag(scale_factor)


def torch_plans_dir(benchmark: str, baseline_root: str | Path = "outputs/baseline") -> Path:
    """Baseline torch plans are per-benchmark only (no scale-factor subdir)."""
    return Path(baseline_root) / benchmark


def torch_plan_path(benchmark: str, query: str, baseline_root: str | Path = "outputs/baseline") -> Path:
    return torch_plans_dir(benchmark, baseline_root) / f"{query}.py"


def baseline_log_path(
    benchmark: str,
    log_name: str,
    *,
    logs_root: str | Path = "logs/baseline",
) -> Path:
    """``logs/baseline/<benchmark>/<log_name>`` (no scale-factor subdir)."""
    return Path(logs_root) / benchmark / log_name


def tables_snapshot(tables: dict[str, cudf.DataFrame]) -> dict[str, cudf.DataFrame]:
    return {name: df.copy(deep=True) for name, df in tables.items()}


def load_tables(dir_path: Path) -> dict[str, cudf.DataFrame]:
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {dir_path}")
    tables: dict[str, cudf.DataFrame] = {}
    for p in sorted(dir_path.glob("*.csv")):
        df = cudf.read_csv(p)
        for col in df.columns:
            if col.endswith("date"):
                df[col] = df[col].astype("datetime64[s]")
        tables[p.stem] = df
    if not tables:
        raise RuntimeError(f"No CSV tables found under {dir_path}")
    return tables


def load_module(plan_path: Path):
    if not plan_path.is_file():
        raise FileNotFoundError(f"Plan file not found: {plan_path}")
    spec = importlib.util.spec_from_file_location(plan_path.stem, plan_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {plan_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "run_query"):
        raise AttributeError(f"{plan_path} has no run_query function")
    return mod


def load_baseline_torch_plan(plan_path: Path, model: str) -> types.ModuleType:
    """Load a baseline plan for eager execution or ``torch.compile`` on ``_query_core``."""
    from kernel_plans.utils import load_module_from_path
    from results.paths import normalize_baseline_torch_model

    model = normalize_baseline_torch_model(model)
    mod = load_module_from_path(plan_path)
    if model == "torch_compile" and hasattr(mod, "_query_core"):
        mod._query_core = torch.compile(mod._query_core)
    return mod


FAIL_CATEGORIES: dict[str, str] = {
    "error_find_torch_plan": "torch plan file missing error",
    "error_load_sql": "SQL file read error",
    "error_run_sql": "SQL DuckDB run error",
    "error_load_torch_plan": "torch plan file load error",
    "error_run_torch_plan": "torch plan execution error",
    "mismatch_columns": "mismatch in column names/order",
    "mismatch_rows": "mismatch in row count",
    "mismatch_values": "mismatch in cell values/types",
}


def _run_duckdb(sql: str, tables: dict[str, cudf.DataFrame]) -> pd.DataFrame:
    con = duckdb.connect()
    try:
        for name, cdf in tables.items():
            con.register(name, cdf.to_pandas())
        return con.execute(sql).fetchdf()
    finally:
        con.close()


def _load_torch_module_from_source(source: str, *, filename: str = "<torch_plan>") -> types.ModuleType:
    mod = types.ModuleType("_dkb_torch_plan_dynamic")
    mod.__file__ = filename
    exec(compile(source, filename, "exec"), mod.__dict__)
    if not hasattr(mod, "run_query"):
        raise AttributeError(f"{filename} has no run_query(tables)")
    return mod


def _to_pandas_df(output, sql_columns: list[str]) -> pd.DataFrame:
    if isinstance(output, pd.DataFrame):
        return output
    if isinstance(output, cudf.DataFrame):
        return output.to_pandas()
    if isinstance(output, torch.Tensor):
        arr = output.detach().cpu().numpy().reshape(-1)
        col = sql_columns[0] if len(sql_columns) == 1 else "value"
        return pd.DataFrame({col: arr})
    if isinstance(output, tuple):
        def _as_numpy(x):
            if isinstance(x, torch.Tensor):
                return x.detach().cpu().numpy().reshape(-1)
            if isinstance(x, cudf.Series):
                return x.to_pandas().to_numpy().reshape(-1)
            return np.asarray(x).reshape(-1)

        arrs = [_as_numpy(v) for v in output]
        names = sql_columns if len(arrs) == len(sql_columns) else [f"col_{i}" for i in range(len(arrs))]
        return pd.DataFrame({names[i]: arrs[i] for i in range(len(arrs))})
    col = sql_columns[0] if len(sql_columns) == 1 else "value"
    return pd.DataFrame({col: [output]})


def _compare_dataframes(
    sql_df: pd.DataFrame, torch_df: pd.DataFrame, max_diffs: int = 5
) -> tuple[str, list[str]]:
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

    sn, tn = _normalize(sql_df), _normalize(torch_df)
    nrows = len(sn)
    ncols = len(sn.columns)
    col_list = list(sn.columns)
    tn_cols = list(tn.columns)
    header = f"table: {nrows} rows x {ncols} columns: {col_list}"

    if col_list != tn_cols:
        msgs = [
            header,
            "column names/order differ",
            f"  sql   cols ({len(col_list)}): {col_list}",
            f"  torch cols ({len(tn_cols)}): {tn_cols}",
        ]
        only_sql = sorted(set(col_list) - set(tn_cols))
        only_torch = sorted(set(tn_cols) - set(col_list))
        if only_sql:
            msgs.append(f"  only in sql:   {only_sql}")
        if only_torch:
            msgs.append(f"  only in torch: {only_torch}")
        return "mismatch_columns", msgs

    if nrows != len(tn):
        return "mismatch_rows", [header, f"row count differs: sql={nrows} torch={len(tn)}"]

    col_diffs: list[tuple[str, str, float, float, np.ndarray, np.ndarray, np.ndarray]] = []
    total_bad = 0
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
    col_diffs.sort(key=lambda x: x[4].size, reverse=True)
    msgs = [
        header,
        f"mismatched: {total_bad}/{total_cells} cells ({pct:.1f}%) "
        f"across {len(col_diffs)}/{ncols} columns: {', '.join(c[0] for c in col_diffs)}",
    ]
    for col, kind, atol, rtol, bad, sv, tv in col_diffs:
        if kind == "float":
            msgs.append(f"  {col}: {bad.size}/{nrows} rows (float, atol={atol:.0e}, rtol={rtol:.0e})")
        else:
            msgs.append(f"  {col}: {bad.size}/{nrows} rows (exact)")
        for i in bad[:max_diffs]:
            msgs.append(f"    row {i}: sql={sv[i]!r}  torch={tv[i]!r}")
        if bad.size > max_diffs:
            msgs.append(f"    ... showing {max_diffs}/{bad.size} rows")
    return "mismatch_values", msgs


def validate_query(
    sql_path: Path,
    tables: dict[str, cudf.DataFrame],
    plan_path: Path | None = None,
    *,
    plan_source: str | None = None,
    model: str = "torch_eager",
    max_diffs: int = 5,
) -> tuple[str, str, str]:
    """Compare DuckDB SQL output to a torch plan. Returns ``(category, message, traceback)``."""
    if (plan_path is None) == (plan_source is None):
        raise ValueError("pass exactly one of plan_path or plan_source")

    try:
        sql_text = sql_path.read_text(encoding="utf-8")
    except Exception as exc:
        return "error_load_sql", str(exc), traceback.format_exc()

    try:
        if plan_source is not None:
            mod = _load_torch_module_from_source(plan_source)
        else:
            mod = load_baseline_torch_plan(plan_path, model)  # type: ignore[arg-type]
    except Exception as exc:
        return "error_load_torch_plan", str(exc), traceback.format_exc()

    try:
        sql_df = _run_duckdb(sql_text, tables)
    except Exception as exc:
        return "error_run_sql", str(exc), traceback.format_exc()

    try:
        torch_df = _to_pandas_df(mod.run_query(tables_snapshot(tables)), list(sql_df.columns))
    except Exception as exc:
        return "error_run_torch_plan", str(exc), traceback.format_exc()

    category, msgs = _compare_dataframes(sql_df, torch_df, max_diffs)
    return category, "\n".join(msgs), ""
