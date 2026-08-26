"""
Merge baseline timing CSVs and kernel-plan logs into one query-timing CSV per benchmark.

Run from repo root::

    poetry run python kernel_plans/prepare_results.py
    poetry run python kernel_plans/prepare_results.py benchmarks=[tpch] output_dir=results
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from results.paths import (
    BASELINE_MODEL_PREFIX,
    DUCKDB_BASELINE_JSON_NAME,
    RESULTS_DIR,
    SIRIUS_BASELINE_JSON_NAME,
)
from kernel_plans.utils import sf_tag
from baseline_db.duckdb.utils import DUCKDB_BASELINE_MODEL
from baseline_db.sirius.utils import SIRIUS_BASELINE_MODEL

_CONF_DIR = Path(__file__).resolve().parent / "conf"
_DEFAULT_MODEL_PRICING_CSV = _CONF_DIR / "model_pricing.csv"

COLUMNS = [
    "benchmark",
    "scale_factor",
    "gpu",
    "model",
    "framework",
    "level",
    "run_kind",
    "min_speedup_requested",
    "query_id",
    "functional_correctness_pass",
    "speedup_pass",
    "time_median_ms",
    "time_range_ms",
    "speedup_vs_torch_eager",
    "speedup_vs_torch_compile",
    "time_saved_vs_torch_compile_ms",
    "calls_to_save_1h",
    "num_rounds",
    "total_input_tokens",
    "total_output_tokens",
    "time_to_generate",
]

ROW_HYPER = ("model", "framework", "level", "run_kind", "min_speedup_requested")
SLICE_HYPER = ("benchmark", "scale_factor", "gpu")
_MS_PER_HOUR = 3_600_000

# Leaderboard rank: copy this metric into ``sort_metric`` and sort by it.
LEADERBOARD_SORT_METRIC = "overall_speedup_vs_torch_compile"
LEADERBOARD_SORT_ASCENDING = False  # False = higher sort_metric is rank 1

LEADERBOARD_DIR = "leaderboards"
LEADERBOARD_COMPACT_DIR = "leaderboards-compact"
MODEL_TYPE: dict[str, str] = {
    "aws/claude-opus-4-7": "proprietary",
    "azure/gpt-5.5": "proprietary",
    "gcp/gemini-3.1-pro-preview": "proprietary",
    "aws/claude-sonnet-4-6": "proprietary",
    "aws/claude-haiku-4-5": "proprietary",
    "mistralai/Devstral-2-123B-Instruct-2512": "openweight",
    "Qwen/Qwen3.5-397B-A17B-FP8": "openweight",
    "deepseek-ai/DeepSeek-V4-Flash": "openweight",
    "MiniMaxAI/MiniMax-M2.5": "openweight",
    "openai/gpt-oss-120b": "openweight",
}


def _model_type(row: dict) -> str:
    model = str(row.get("model", ""))
    framework = str(row.get("framework", ""))
    if framework == "sirius" or model == SIRIUS_BASELINE_MODEL:
        return "gpu database"
    if model in ("baseline_torch_compile", "baseline_torch_eager"):
        return "baseline torch plans"
    return MODEL_TYPE.get(model, "")


def _is_true(value) -> bool:
    return str(value).lower() == "true"


def _to_float(value):
    if value in (None, ""):
        return None
    return float(value)


def _blank_row() -> dict:
    return {col: "" for col in COLUMNS}


def _bool_str(value) -> str:
    if value is True or str(value).lower() == "true":
        return "true"
    if value is False or str(value).lower() == "false":
        return "false"
    return "" if value in (None, "") else str(value)


def _speedup(ref_ms, cand_ms) -> str | float:
    if ref_ms in (None, "") or cand_ms in (None, ""):
        return ""
    ref, cand = float(ref_ms), float(cand_ms)
    if cand <= 0:
        return ""
    return round(ref / cand, 3)


def _candidate_time_ms(row: dict, compile_ms: float) -> float | None:
    if row["run_kind"] == "model":
        if row.get("speedup_pass") == "false":
            return compile_ms
        cand = _to_float(row.get("time_median_ms"))
        if cand is not None and cand > 0:
            return cand
        return compile_ms
    return _to_float(row.get("time_median_ms"))


def _time_saved_vs_compile_ms(row: dict, compile_ms: float | None) -> float | str:
    if compile_ms is None:
        return ""
    cand = _candidate_time_ms(row, compile_ms)
    if cand is None:
        return ""
    return round(compile_ms - cand, 3)


def _calls_to_save_one_hour(saved_ms) -> float | str:
    saved = _to_float(saved_ms)
    if saved is None or saved <= 0:
        return ""
    return round(_MS_PER_HOUR / saved, 3)


def _runs_to_save_1h(saved_ms) -> int | str:
    saved = _to_float(saved_ms)
    if saved is None or saved <= 0:
        return ""
    return int(round(_MS_PER_HOUR / saved))


def _apply_compile_savings(row: dict, compile_ms: float | None) -> None:
    saved = _time_saved_vs_compile_ms(row, compile_ms)
    row["time_saved_vs_torch_compile_ms"] = saved
    row["calls_to_save_1h"] = _calls_to_save_one_hour(saved)


def _sort_key(row: dict) -> tuple:
    sf = row["scale_factor"]
    try:
        sf_key = float(sf)
    except (TypeError, ValueError):
        sf_key = sf
    min_sp = row["min_speedup_requested"]
    try:
        min_sp_key = float(min_sp) if min_sp != "" else -1.0
    except (TypeError, ValueError):
        min_sp_key = min_sp
    return (
        row["benchmark"],
        sf_key,
        row["gpu"],
        row["model"],
        row["framework"],
        row["level"],
        row["run_kind"],
        min_sp_key,
        row["query_id"],
    )


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_model_pricing(path: Path | None = None) -> dict[str, dict[str, float]]:
    """model_name -> {input_cost_per_1m, output_cost_per_1m} (USD per 1M tokens)."""
    pricing_path = path or _DEFAULT_MODEL_PRICING_CSV
    if not pricing_path.is_file():
        return {}
    pricing: dict[str, dict[str, float]] = {}
    for row in _read_csv(pricing_path):
        model = row.get("model_name", "").strip()
        if not model:
            continue
        pricing[model] = {
            "input_cost_per_1m": float(row["input_cost_per_1m_tokens"]),
            "output_cost_per_1m": float(row["output_cost_per_1m_tokens"]),
        }
    return pricing


def compute_token_cost_usd(
    input_tokens,
    output_tokens,
    pricing: dict[str, float] | None,
) -> float | None:
    if pricing is None:
        return None
    inp = _to_float(input_tokens) or 0.0
    out = _to_float(output_tokens) or 0.0
    return (inp / 1_000_000) * pricing["input_cost_per_1m"] + (out / 1_000_000) * pricing["output_cost_per_1m"]


def _load_metadata(run_dir: Path) -> dict:
    path = run_dir / "metadata.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _baseline_key(meta: dict, run_dir: Path, query_id: str) -> tuple:
    return (
        meta.get("benchmark", run_dir.parts[-4]),
        meta.get("scale_factor", ""),
        meta.get("gpu", run_dir.parts[-2]),
        query_id,
    )


def _baseline_torch_index(benchmark: str, results_dir: Path) -> dict[tuple, dict[str, float]]:
    """(benchmark, scale_factor, gpu, query_id) -> eager_ms / compile_ms from baseline runs."""
    index: dict[tuple, dict[str, float]] = {}
    for run_dir in _discover_baseline_runs(benchmark, results_dir):
        meta = _load_metadata(run_dir)
        model = str(meta.get("model", run_dir.name))
        for row in _read_csv(run_dir / "timing.csv"):
            ms = row.get("median_ms")
            if not ms:
                continue
            key = _baseline_key(meta, run_dir, row["id"])
            slot = index.setdefault(key, {})
            if "eager" in model:
                slot["eager_ms"] = float(ms)
            elif "compile" in model:
                slot["compile_ms"] = float(ms)
    return index


def _baseline_speedups(model: str, median_ms, refs: dict[str, float]) -> tuple[str | float, str | float]:
    eager_ms = refs.get("eager_ms")
    compile_ms = refs.get("compile_ms")
    if "eager" in model:
        return 1.0, _speedup(compile_ms, median_ms)
    if "compile" in model:
        return _speedup(eager_ms, median_ms), 1.0
    return "", ""


def _baseline_rows(run_dir: Path, torch_index: dict[tuple, dict[str, float]]) -> list[dict]:
    timing = {r["id"]: r for r in _read_csv(run_dir / "timing.csv")}
    validation = {r["id"]: r for r in _read_csv(run_dir / "validation.csv")}
    meta = _load_metadata(run_dir)
    model = str(meta.get("model", run_dir.name))

    hyper = _blank_row()
    hyper.update(
        {
            "benchmark": meta.get("benchmark", run_dir.parts[-4]),
            "scale_factor": meta.get("scale_factor", ""),
            "gpu": meta.get("gpu", run_dir.parts[-2]),
            "model": model,
            "framework": "torch",
            "level": "full",
            "run_kind": "baseline",
            "min_speedup_requested": "",
        }
    )

    rows: list[dict] = []
    for query_id in sorted(timing):
        t = timing[query_id]
        v = validation.get(query_id, {})
        median_ms = t.get("median_ms", "")
        refs = torch_index.get(_baseline_key(meta, run_dir, query_id), {})
        sp_eager, sp_compile = _baseline_speedups(model, median_ms, refs)
        row = dict(hyper)
        row.update(
            {
                "query_id": query_id,
                "functional_correctness_pass": _bool_str(v.get("pass")),
                "speedup_pass": "",
                "time_median_ms": median_ms,
                "time_range_ms": t.get("range_ms", ""),
                "speedup_vs_torch_eager": sp_eager,
                "speedup_vs_torch_compile": sp_compile,
            }
        )
        _apply_compile_savings(row, refs.get("compile_ms"))
        rows.append(row)
    return rows


def _best_candidate_timing(query_data: dict) -> tuple[float | None, float | None, float | None, float | None]:
    agg = query_data.get("aggregate") or {}
    best = agg.get("best_correct_ms") or {}
    median = best.get("value")
    best_round = best.get("round")
    spread = None
    sp_eager = None
    sp_compile = None
    if best_round is not None:
        for rnd in query_data.get("rounds") or []:
            if rnd.get("round") == best_round:
                timing = rnd.get("timing") or {}
                spread = timing.get("candidate_spread_ms")
                sp_eager = timing.get("speedup_vs_eager")
                sp_compile = timing.get("speedup_vs_compile")
                break
    if median is not None and (sp_eager is None or sp_compile is None):
        baseline = query_data.get("baseline") or {}
        if sp_eager is None:
            sp_eager = _speedup(baseline.get("baseline_eager_ms"), median)
        if sp_compile is None:
            sp_compile = _speedup(baseline.get("baseline_compile_ms"), median)
    return median, spread, sp_eager, sp_compile


def _experiment_rows(json_path: Path) -> list[dict]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    hyper = _blank_row()
    hyper.update(
        {
            "benchmark": data.get("benchmark", ""),
            "scale_factor": data.get("scale_factor", ""),
            "gpu": data.get("gpu", ""),
            "model": data.get("model", ""),
            "framework": data.get("framework", ""),
            "level": data.get("level", ""),
            "run_kind": "model",
            "min_speedup_requested": data.get("min_speedup", ""),
        }
    )

    rows: list[dict] = []
    for query_id in sorted(data.get("queries") or {}):
        q = data["queries"][query_id]
        agg = q.get("aggregate") or {}
        baseline = q.get("baseline") or {}
        median, spread, sp_eager, sp_compile = _best_candidate_timing(q)
        timing = q.get("timing") or {}
        row = dict(hyper)
        row.update(
            {
                "query_id": query_id,
                "functional_correctness_pass": _bool_str(q.get("correct")),
                "speedup_pass": _bool_str(q.get("passed")),
                "time_median_ms": "" if median is None else median,
                "time_range_ms": "" if spread is None else spread,
                "speedup_vs_torch_eager": "" if sp_eager is None else sp_eager,
                "speedup_vs_torch_compile": "" if sp_compile is None else sp_compile,
                "num_rounds": agg.get("num_rounds", ""),
                "total_input_tokens": agg.get("total_input_tokens", ""),
                "total_output_tokens": agg.get("total_output_tokens", ""),
                "time_to_generate": timing.get("elapsed_seconds", ""),
            }
        )
        _apply_compile_savings(row, _to_float(baseline.get("baseline_compile_ms")))
        rows.append(row)
    return rows


def _discover_baseline_runs(benchmark: str, results_dir: Path) -> list[Path]:
    root = results_dir / benchmark
    if not root.is_dir():
        return []
    runs: list[Path] = []
    for timing_csv in sorted(root.rglob("timing.csv")):
        run_dir = timing_csv.parent
        if run_dir.name.startswith(BASELINE_MODEL_PREFIX) and (run_dir / "validation.csv").is_file():
            runs.append(run_dir)
    return runs


def _discover_experiment_logs(benchmark: str, logs_dir: Path) -> list[Path]:
    root = logs_dir / benchmark
    if not root.is_dir():
        return []
    return sorted(root.rglob("generate_kernel_plans.json"))


def _discover_duckdb_baseline_logs(benchmark: str, logs_dir: Path) -> list[Path]:
    root = logs_dir / benchmark
    if not root.is_dir():
        return []
    return sorted(root.rglob(DUCKDB_BASELINE_JSON_NAME))


def _discover_sirius_baseline_logs(benchmark: str, logs_dir: Path) -> list[Path]:
    root = logs_dir / benchmark
    if not root.is_dir():
        return []
    return sorted(root.rglob(SIRIUS_BASELINE_JSON_NAME))


def _db_baseline_rows(json_path: Path, *, default_model: str, default_framework: str) -> list[dict]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    track_slug = str(
        data.get("gpu")
        or data.get("cpu_slug")
        or data.get("cpu", {}).get("slug")
        or json_path.parent.name
    )
    hyper = _blank_row()
    hyper.update(
        {
            "benchmark": data.get("benchmark", ""),
            "scale_factor": data.get("scale_factor", ""),
            "gpu": track_slug,
            "model": data.get("model", default_model),
            "framework": data.get("framework", default_framework),
            "level": data.get("level", "full"),
            "run_kind": data.get("run_kind", "baseline"),
            "min_speedup_requested": "",
        }
    )

    rows: list[dict] = []
    for query_id in sorted(data.get("queries") or {}):
        timing = data["queries"][query_id]
        row = dict(hyper)
        row.update(
            {
                "query_id": query_id,
                "functional_correctness_pass": "",
                "speedup_pass": "",
                "time_median_ms": timing.get("median_ms", ""),
                "time_range_ms": timing.get("range_ms", ""),
                "speedup_vs_torch_eager": "",
                "speedup_vs_torch_compile": "",
            }
        )
        rows.append(row)
    return rows


def _duckdb_baseline_rows(json_path: Path) -> list[dict]:
    return _db_baseline_rows(
        json_path,
        default_model=DUCKDB_BASELINE_MODEL,
        default_framework="duckdb",
    )


def _sirius_baseline_rows(json_path: Path) -> list[dict]:
    return _db_baseline_rows(
        json_path,
        default_model=SIRIUS_BASELINE_MODEL,
        default_framework="sirius",
    )


def _db_baseline_torch_key(row: dict) -> tuple:
    return (row["benchmark"], row["scale_factor"], row["gpu"], row["query_id"])


def _enrich_db_baseline_speedups(
    rows: list[dict], torch_index: dict[tuple, dict[str, float]]
) -> None:
    for row in rows:
        if not _is_db_baseline(row):
            continue
        refs = torch_index.get(_db_baseline_torch_key(row), {})
        compile_ms = refs.get("compile_ms")
        eager_ms = refs.get("eager_ms")
        median_ms = row.get("time_median_ms")
        if compile_ms is not None:
            row["speedup_vs_torch_compile"] = _speedup(compile_ms, median_ms)
            _apply_compile_savings(row, compile_ms)
        if eager_ms is not None:
            row["speedup_vs_torch_eager"] = _speedup(eager_ms, median_ms)


def prepare_benchmark(
    benchmark: str,
    *,
    results_dir: Path,
    logs_dir: Path,
    baseline_db_logs_dir: Path,
    include_duckdb: bool = True,
    include_sirius: bool = True,
) -> list[dict]:
    torch_index = _baseline_torch_index(benchmark, results_dir)
    rows: list[dict] = []
    for run_dir in _discover_baseline_runs(benchmark, results_dir):
        rows.extend(_baseline_rows(run_dir, torch_index))
    if include_duckdb:
        for json_path in _discover_duckdb_baseline_logs(benchmark, baseline_db_logs_dir):
            rows.extend(_duckdb_baseline_rows(json_path))
    if include_sirius:
        for json_path in _discover_sirius_baseline_logs(benchmark, baseline_db_logs_dir):
            rows.extend(_sirius_baseline_rows(json_path))
    for json_path in _discover_experiment_logs(benchmark, logs_dir):
        rows.extend(_experiment_rows(json_path))
    _enrich_db_baseline_speedups(rows, torch_index)
    rows.sort(key=_sort_key)
    return rows


def write_csv(path: Path, rows: list[dict], *, fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames or COLUMNS
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _leaderboard_columns(levels: list[int]) -> list[str]:
    metric_cols = [
        "query_count",
        "functional_correctness_pass_rate",
        *[f"speedup_pass_rate_{p}pct" for p in levels],
        "mean_query_speedup_vs_torch_compile",
        "overall_speedup_vs_torch_compile",
        "mean_time_saved_vs_torch_compile_ms",
        "suite_runs_to_save_1h",
        "mean_time_ms",
        "total_time_s",
        "max_speedup_query_id",
        "max_speedup_query_speedup_vs_tc",
        "max_speedup_query_timesaved_vs_tc",
        "max_speedup_query_runs_to_save_1h",
        "max_timesaved_query_id",
        "max_timesaved_query_speedup_vs_tc",
        "max_timesaved_query_timesaved_vs_tc",
        "max_timesaved_query_runs_to_save_1h",
        "mean_num_rounds",
        "mean_total_input_tokens_k",
        "mean_total_output_tokens_k",
        "mean_cost_to_generate_usd",
        "mean_time_to_generate_s",
    ]
    return [
        "rank",
        "model",
        "model_type",
        "framework",
        "level",
        "sort_metric",
        "run_kind",
        "min_speedup_requested",
        *metric_cols,
    ]


def _leaderboard_sort_key(row: dict, sort_metric: str, ascending: bool) -> tuple:
    val = _to_float(row.get(sort_metric))
    missing = val is None
    if ascending:
        return (missing, val if val is not None else float("inf"))
    return (missing, -(val if val is not None else 0.0))


def _apply_sort_metric(row: dict, sort_metric: str) -> None:
    row["sort_metric"] = row.get(sort_metric, "")


def _apply_model_type(row: dict) -> None:
    row["model_type"] = _model_type(row)


def _compile_times(rows: list[dict]) -> dict[str, float]:
    """Queries with torch.compile baseline timing and functional_correctness_pass=true."""
    compile_ms: dict[str, float] = {}
    for row in rows:
        if row["run_kind"] != "baseline" or "compile" not in row["model"]:
            continue
        if not _is_true(row.get("functional_correctness_pass")):
            continue
        ms = _to_float(row.get("time_median_ms"))
        if ms is not None:
            compile_ms[row["query_id"]] = ms
    return compile_ms


def _query_speedup_vs_compile(row: dict, compile_ms: float) -> float | None:
    sp = _to_float(row.get("speedup_vs_torch_compile"))
    if sp is not None:
        return sp
    cand = _to_float(row.get("time_median_ms"))
    if cand is not None and cand > 0:
        return compile_ms / cand
    return None


def _effective_time_ms(row: dict, compile_ms: float) -> float | None:
    """Candidate time for leaderboard timing columns.

    Model runs without a measured time, or that failed ``speedup_pass``, count as
    baseline torch.compile (no better than the reference).
    """
    if row["run_kind"] != "model":
        return _to_float(row.get("time_median_ms"))
    return _candidate_time_ms(row, compile_ms)


def _micro_query_speedup(row: dict, compile_ms: float) -> float:
    if row["run_kind"] == "model" and row.get("speedup_pass") == "false":
        return 1.0
    sp = _query_speedup_vs_compile(row, compile_ms)
    return sp if sp is not None else 1.0


def _mean_numeric_field(by_query: dict[str, dict], queries: list[str], field: str) -> float | str:
    """Mean over ``queries``; missing values count as 0 (same denominator as ``query_count``)."""
    if _group_run_kind(by_query, queries) != "model":
        return ""
    total = 0.0
    for q in queries:
        total += _to_float(by_query[q].get(field)) or 0.0
    return round(total / len(queries), 3)


def _mean_tokens_k(by_query: dict[str, dict], queries: list[str], field: str) -> float | str:
    mean = _mean_numeric_field(by_query, queries, field)
    if mean == "":
        return ""
    return round(float(mean) / 1000, 3)


def _group_run_kind(by_query: dict[str, dict], queries: list[str]) -> str:
    return by_query[queries[0]]["run_kind"] if queries else ""


def _query_time_saved_ms(row: dict, compile_ms: float) -> float | None:
    cand = _effective_time_ms(row, compile_ms)
    if cand is None:
        return None
    return round(compile_ms - cand, 3)


def _model_query_extrema_fields(
    by_query: dict[str, dict], queries: list[str], compile_ms: dict[str, float]
) -> dict[str, str | float]:
    blank = {
        "max_speedup_query_id": "",
        "max_speedup_query_speedup_vs_tc": "",
        "max_speedup_query_timesaved_vs_tc": "",
        "max_speedup_query_runs_to_save_1h": "",
        "max_timesaved_query_id": "",
        "max_timesaved_query_speedup_vs_tc": "",
        "max_timesaved_query_timesaved_vs_tc": "",
        "max_timesaved_query_runs_to_save_1h": "",
    }
    sample = by_query[queries[0]]
    tc_queries = [q for q in queries if q in compile_ms]
    if not tc_queries:
        return blank
    if _group_run_kind(by_query, queries) != "model" and not _is_db_baseline(sample):
        return blank

    best_sp_q: str | None = None
    best_sp: float | None = None
    best_saved_q: str | None = None
    best_saved: float | None = None
    for q in tc_queries:
        row = by_query[q]
        sp = _query_speedup_vs_compile(row, compile_ms[q])
        saved = _query_time_saved_ms(row, compile_ms[q])
        if sp is not None and (best_sp is None or sp > best_sp):
            best_sp = sp
            best_sp_q = q
        if saved is not None and saved > 0 and (best_saved is None or saved > best_saved):
            best_saved = saved
            best_saved_q = q

    out = dict(blank)
    if best_sp_q is not None and best_sp is not None:
        saved = _query_time_saved_ms(by_query[best_sp_q], compile_ms[best_sp_q])
        out["max_speedup_query_id"] = best_sp_q
        out["max_speedup_query_speedup_vs_tc"] = round(best_sp, 3)
        out["max_speedup_query_timesaved_vs_tc"] = saved if saved is not None else ""
        out["max_speedup_query_runs_to_save_1h"] = _runs_to_save_1h(saved)
    if best_saved_q is not None and best_saved is not None:
        sp = _query_speedup_vs_compile(by_query[best_saved_q], compile_ms[best_saved_q])
        out["max_timesaved_query_id"] = best_saved_q
        out["max_timesaved_query_speedup_vs_tc"] = round(sp, 3) if sp is not None else ""
        out["max_timesaved_query_timesaved_vs_tc"] = best_saved
        out["max_timesaved_query_runs_to_save_1h"] = _runs_to_save_1h(best_saved)
    return out


def _is_duckdb_baseline(row: dict) -> bool:
    return row.get("run_kind") == "baseline" and row.get("framework") == "duckdb"


def _is_sirius_baseline(row: dict) -> bool:
    return row.get("run_kind") == "baseline" and row.get("framework") == "sirius"


def _is_db_baseline(row: dict) -> bool:
    return row.get("run_kind") == "baseline" and row.get("framework") in ("duckdb", "sirius")


def _leaderboard_queries(by_query: dict[str, dict], compile_ms: dict[str, float], sample: dict) -> list[str]:
    if _is_db_baseline(sample):
        return sorted(
            q
            for q, row in by_query.items()
            if _to_float(row.get("time_median_ms")) is not None
        )
    return [q for q in by_query if q in compile_ms]


def _leaderboard_row(
    group_rows: list[dict],
    compile_ms: dict[str, float],
    levels: list[int],
    model_pricing: dict[str, dict[str, float]],
) -> dict:
    by_query = {r["query_id"]: r for r in group_rows}
    sample = group_rows[0]
    queries = _leaderboard_queries(by_query, compile_ms, sample)
    out = {k: sample[k] for k in ROW_HYPER}
    _apply_model_type(out)
    out["query_count"] = len(queries)
    if not queries:
        for col in _leaderboard_columns(levels):
            if col not in ("rank", *ROW_HYPER):
                out[col] = ""
        return out

    if _is_db_baseline(sample):
        times = [_to_float(by_query[q].get("time_median_ms")) for q in queries]
        valid_times = [t for t in times if t is not None]
        tc_queries = [q for q in queries if q in compile_ms]
        if _is_sirius_baseline(sample) and tc_queries:
            out["functional_correctness_pass_rate"] = 100.0
            for pct in levels:
                threshold = 1.0 + pct / 100.0
                passed = sum(
                    1
                    for q in tc_queries
                    if (sp := _query_speedup_vs_compile(by_query[q], compile_ms[q])) is not None
                    and sp >= threshold
                )
                out[f"speedup_pass_rate_{pct}pct"] = round(100.0 * passed / len(tc_queries), 1)
        else:
            out["functional_correctness_pass_rate"] = ""
            for pct in levels:
                out[f"speedup_pass_rate_{pct}pct"] = ""
        out["mean_time_ms"] = round(sum(valid_times) / len(valid_times), 3) if valid_times else ""
        out["total_time_s"] = round(sum(valid_times) / 1000, 3) if valid_times else ""
        if tc_queries:
            effective = [_effective_time_ms(by_query[q], compile_ms[q]) for q in tc_queries]
            compile_total = sum(compile_ms[q] for q in tc_queries)
            effective_total = sum(t for t in effective if t is not None)
            out["overall_speedup_vs_torch_compile"] = (
                round(compile_total / effective_total, 3) if effective_total > 0 else ""
            )
            out["mean_query_speedup_vs_torch_compile"] = round(
                sum(_micro_query_speedup(by_query[q], compile_ms[q]) for q in tc_queries) / len(tc_queries),
                3,
            )
            saved_total = compile_total - effective_total
            out["mean_time_saved_vs_torch_compile_ms"] = round(saved_total / len(tc_queries), 3)
            out["suite_runs_to_save_1h"] = _runs_to_save_1h(saved_total)
        else:
            out["overall_speedup_vs_torch_compile"] = ""
            out["mean_query_speedup_vs_torch_compile"] = ""
            out["mean_time_saved_vs_torch_compile_ms"] = ""
            out["suite_runs_to_save_1h"] = ""
        out.update(_model_query_extrema_fields(by_query, queries, compile_ms))
        out["mean_num_rounds"] = ""
        out["mean_total_input_tokens_k"] = ""
        out["mean_total_output_tokens_k"] = ""
        out["mean_cost_to_generate_usd"] = ""
        out["mean_time_to_generate_s"] = ""
        return out

    out["functional_correctness_pass_rate"] = round(
        100.0 * sum(_is_true(by_query[q]["functional_correctness_pass"]) for q in queries) / len(queries),
        1,
    )
    for pct in levels:
        threshold = 1.0 + pct / 100.0
        passed = 0
        for q in queries:
            sp = _query_speedup_vs_compile(by_query[q], compile_ms[q])
            if sp is not None and sp >= threshold:
                passed += 1
        out[f"speedup_pass_rate_{pct}pct"] = round(100.0 * passed / len(queries), 1)

    effective = [_effective_time_ms(by_query[q], compile_ms[q]) for q in queries]
    compile_total = sum(compile_ms[q] for q in queries)
    effective_total = sum(t for t in effective if t is not None)
    out["mean_time_ms"] = round(effective_total / len(queries), 3) if queries else ""
    out["total_time_s"] = round(effective_total / 1000, 3) if queries else ""
    out["overall_speedup_vs_torch_compile"] = (
        round(compile_total / effective_total, 3) if effective_total > 0 else ""
    )
    out["mean_query_speedup_vs_torch_compile"] = round(
        sum(_micro_query_speedup(by_query[q], compile_ms[q]) for q in queries) / len(queries),
        3,
    )
    saved_total = compile_total - effective_total
    out["mean_time_saved_vs_torch_compile_ms"] = (
        round(saved_total / len(queries), 3) if queries else ""
    )
    out["suite_runs_to_save_1h"] = _runs_to_save_1h(saved_total)
    out.update(_model_query_extrema_fields(by_query, queries, compile_ms))
    out["mean_num_rounds"] = _mean_numeric_field(by_query, queries, "num_rounds")
    out["mean_total_input_tokens_k"] = _mean_tokens_k(by_query, queries, "total_input_tokens")
    out["mean_total_output_tokens_k"] = _mean_tokens_k(by_query, queries, "total_output_tokens")
    pricing = model_pricing.get(sample["model"])
    if pricing and _group_run_kind(by_query, queries) == "model":
        costs = [
            compute_token_cost_usd(
                by_query[q].get("total_input_tokens"),
                by_query[q].get("total_output_tokens"),
                pricing,
            )
            for q in queries
        ]
        out["mean_cost_to_generate_usd"] = round(sum(costs) / len(queries), 4)
    else:
        out["mean_cost_to_generate_usd"] = ""
    out["mean_time_to_generate_s"] = _mean_numeric_field(by_query, queries, "time_to_generate")
    return out


def build_leaderboard_rows(
    rows: list[dict],
    levels: list[int],
    model_pricing: dict[str, dict[str, float]] | None = None,
    *,
    sort_metric: str = LEADERBOARD_SORT_METRIC,
    sort_ascending: bool = LEADERBOARD_SORT_ASCENDING,
) -> dict[tuple, list[dict]]:
    """Group leaderboard tables by (benchmark, scale_factor, gpu)."""
    pricing = model_pricing if model_pricing is not None else load_model_pricing()
    slices: dict[tuple, list[dict]] = {}
    for row in rows:
        key = tuple(row[k] for k in SLICE_HYPER)
        slices.setdefault(key, []).append(row)

    tables: dict[tuple, list[dict]] = {}
    for slice_key, slice_rows in slices.items():
        compile_ms = _compile_times(slice_rows)
        groups: dict[tuple, list[dict]] = {}
        for row in slice_rows:
            hkey = tuple(row[k] for k in ROW_HYPER)
            groups.setdefault(hkey, []).append(row)
        lb_rows = [
            _leaderboard_row(grows, compile_ms, levels, pricing) for grows in groups.values()
        ]
        for row in lb_rows:
            _apply_sort_metric(row, sort_metric)
            _apply_model_type(row)
        lb_rows.sort(key=lambda r: _leaderboard_sort_key(r, sort_metric, sort_ascending))
        for rank, row in enumerate(lb_rows, start=1):
            row["rank"] = rank
        tables[slice_key] = lb_rows
    return tables


def compact_leaderboard_rows(
    lb_rows: list[dict],
    *,
    sort_metric: str = LEADERBOARD_SORT_METRIC,
    sort_ascending: bool = LEADERBOARD_SORT_ASCENDING,
) -> list[dict]:
    """One row per model: keep the best ``(framework, level)`` by ``sort_metric``."""
    best_by_model: dict[str, dict] = {}
    for row in lb_rows:
        if row.get("run_kind") != "model":
            continue
        model = row["model"]
        prev = best_by_model.get(model)
        if prev is None or _leaderboard_sort_key(row, sort_metric, sort_ascending) < _leaderboard_sort_key(
            prev, sort_metric, sort_ascending
        ):
            best_by_model[model] = row

    compact = [dict(r) for r in best_by_model.values()]
    compact.sort(key=lambda r: _leaderboard_sort_key(r, sort_metric, sort_ascending))
    for rank, row in enumerate(compact, start=1):
        row["rank"] = rank
        _apply_sort_metric(row, sort_metric)
    return compact


def write_leaderboards(
    output_dir: Path,
    rows: list[dict],
    levels: list[int],
    *,
    model_pricing: dict[str, dict[str, float]] | None = None,
    sort_metric: str = LEADERBOARD_SORT_METRIC,
    sort_ascending: bool = LEADERBOARD_SORT_ASCENDING,
) -> list[Path]:
    paths: list[Path] = []
    cols = _leaderboard_columns(levels)
    lb_dir = output_dir / LEADERBOARD_DIR
    compact_dir = output_dir / LEADERBOARD_COMPACT_DIR
    tables = build_leaderboard_rows(
        rows, levels, model_pricing, sort_metric=sort_metric, sort_ascending=sort_ascending
    )
    for (benchmark, scale_factor, gpu), lb_rows in tables.items():
        sf = sf_tag(float(scale_factor))
        name = f"{benchmark}_{sf}_{gpu}.csv"
        full_path = lb_dir / name
        write_csv(full_path, lb_rows, fieldnames=cols)
        paths.append(full_path)
        compact_path = compact_dir / name
        compact_rows = compact_leaderboard_rows(
            lb_rows, sort_metric=sort_metric, sort_ascending=sort_ascending
        )
        if compact_rows:
            write_csv(compact_path, compact_rows, fieldnames=cols)
            paths.append(compact_path)
        elif compact_path.is_file():
            compact_path.unlink()
    return paths


@hydra.main(version_base=None, config_path="conf", config_name="prepare_results")
def main(cfg: DictConfig) -> None:
    output_dir = Path(cfg.output_dir)
    if not output_dir.is_absolute():
        output_dir = _ROOT / output_dir

    logs_dir = Path(cfg.logs_dir)
    if not logs_dir.is_absolute():
        logs_dir = _ROOT / logs_dir

    baseline_db_logs_dir = Path(cfg.baseline_db_logs_dir)
    if not baseline_db_logs_dir.is_absolute():
        baseline_db_logs_dir = _ROOT / baseline_db_logs_dir

    benchmarks = OmegaConf.to_container(cfg.benchmarks, resolve=True)
    if isinstance(benchmarks, str):
        benchmarks = [benchmarks]

    prefix = str(cfg.results_prefix)
    levels = [int(x) for x in OmegaConf.to_container(cfg.speedup_pass_levels, resolve=True)]
    pricing_csv = Path(cfg.get("model_pricing_csv", _DEFAULT_MODEL_PRICING_CSV))
    if not pricing_csv.is_absolute():
        pricing_csv = _ROOT / pricing_csv
    model_pricing = load_model_pricing(pricing_csv)
    include_duckdb = bool(cfg.include_duckdb)
    include_sirius = bool(cfg.get("include_sirius", True))
    print(f"Results -> {output_dir}/")
    print(f"  leaderboards -> {output_dir / LEADERBOARD_DIR}/")
    print(f"  leaderboards-compact -> {output_dir / LEADERBOARD_COMPACT_DIR}/")
    print(f"  include_duckdb -> {include_duckdb}")
    print(f"  include_sirius -> {include_sirius}")

    for benchmark in benchmarks:
        print(f"\n--- {benchmark} ---")
        rows = prepare_benchmark(
            str(benchmark),
            results_dir=RESULTS_DIR,
            logs_dir=logs_dir,
            baseline_db_logs_dir=baseline_db_logs_dir,
            include_duckdb=include_duckdb,
            include_sirius=include_sirius,
        )
        out_path = output_dir / f"{prefix}_{benchmark}.csv"
        write_csv(out_path, rows)
        print(f"  query_timing: {len(rows)} rows -> {out_path.name}")
        for lb_path in write_leaderboards(output_dir, rows, levels, model_pricing=model_pricing):
            rel = lb_path.relative_to(output_dir)
            print(f"  {rel.parent.name}: {rel.name}")


if __name__ == "__main__":
    main()
