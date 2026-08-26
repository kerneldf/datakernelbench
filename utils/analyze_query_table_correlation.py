"""
Per-query speedup/time table (best model config + DuckDB + Sirius) and correlations
with TPC-H table count.

Before best-config filtering, prints pooled correlations grouped by framework and
by level (all model×query rows). After filtering, prints per-model best-config
correlations plus all_llms_pooled (22 × num_models points).

Run from repo root::

    poetry run python utils/analyze_query_table_correlation.py
"""

from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import hydra
from omegaconf import DictConfig

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline_db.duckdb.utils import DUCKDB_BASELINE_MODEL
from baseline_db.sirius.utils import SIRIUS_BASELINE_MODEL
from kernel_plans.prepare_results import (
    LEADERBOARD_SORT_METRIC,
    _compile_times,
    _effective_time_ms,
    _query_speedup_vs_compile,
    _to_float,
)
from kernel_plans.utils import sf_tag

TPC_TABLES = (
    "lineitem",
    "orders",
    "customer",
    "part",
    "partsupp",
    "supplier",
    "nation",
    "region",
)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sf_matches(row_sf: str, target: float) -> bool:
    try:
        return float(row_sf) == float(target)
    except (TypeError, ValueError):
        return False


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def _speedup_col(label: str) -> str:
    return f"{_slug(label)}_speedup_vs_tc"


def _time_col(label: str) -> str:
    return f"{_slug(label)}_time_ms"


def _model_combo_label(model: str, framework: str, level: str) -> str:
    short = model.split("/")[-1] if "/" in model else model
    return f"{short}_{framework}_{level}"


def _load_query_timing(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    results_dir: Path,
) -> list[dict]:
    path = results_dir / f"query_timing_{benchmark}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path} (run prepare_results first)")
    return [
        row
        for row in _read_csv(path)
        if row.get("benchmark") == benchmark and _sf_matches(row.get("scale_factor", ""), scale_factor)
    ]


def _load_best_model_configs(compact_path: Path) -> dict[str, tuple[str, str, str]]:
    if not compact_path.is_file():
        raise FileNotFoundError(f"Missing compact leaderboard: {compact_path}")
    out: dict[str, tuple[str, str, str]] = {}
    for row in _read_csv(compact_path):
        if row.get("run_kind") != "model":
            continue
        out[row["model"]] = (row["framework"], row["level"], row.get(LEADERBOARD_SORT_METRIC, ""))
    return out


def _count_tables(sql_path: Path) -> int:
    text = sql_path.read_text(encoding="utf-8").lower()
    return sum(1 for table in TPC_TABLES if re.search(rf"\b{table}\b", text))


def _table_counts(benchmark: str, sql_queries_dir: Path) -> dict[str, int]:
    root = sql_queries_dir
    if not root.is_dir():
        raise FileNotFoundError(f"Missing SQL directory: {root}")
    counts: dict[str, int] = {}
    for path in sorted(root.glob("q*.sql")):
        counts[path.stem] = _count_tables(path)
    return counts


def _rows_for_slice(
    rows: list[dict],
    *,
    gpu: str,
    model: str,
    framework: str | None = None,
    level: str | None = None,
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in rows:
        if row.get("gpu") != gpu:
            continue
        if row.get("model") != model:
            continue
        if framework is not None and row.get("framework") != framework:
            continue
        if level is not None and row.get("level") != level:
            continue
        out[row["query_id"]] = row
    return out


def _query_speedup(row: dict, compile_ms: float) -> float | None:
    sp = _query_speedup_vs_compile(row, compile_ms)
    if sp is not None:
        return round(float(sp), 3)
    median = _to_float(row.get("time_median_ms"))
    if median is not None and median > 0:
        return round(compile_ms / median, 3)
    return None


def _effective_speedup(row: dict, compile_ms: float) -> float | None:
    if row.get("run_kind") == "model" and row.get("speedup_pass") == "false":
        return 1.0
    effective_ms = _effective_time_ms(row, compile_ms)
    if effective_ms is None or effective_ms <= 0:
        return None
    return round(compile_ms / effective_ms, 3)


def _effective_time(row: dict, compile_ms: float) -> float | None:
    if row.get("run_kind") == "model":
        ms = _effective_time_ms(row, compile_ms)
        return round(ms, 3) if ms is not None else None
    ms = _to_float(row.get("time_median_ms"))
    return round(ms, 3) if ms is not None else None


def _pearson_r(x: list[float], y: list[float]) -> float | None:
    if len(x) != len(y) or len(x) < 2:
        return None
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denx = sum((a - mx) ** 2 for a in x) ** 0.5
    deny = sum((b - my) ** 2 for b in y) ** 0.5
    if denx == 0 or deny == 0:
        return None
    return round(num / (denx * deny), 4)


def _spearman_rho(x: list[float], y: list[float]) -> float | None:
    if len(x) != len(y) or len(x) < 2:
        return None

    def _ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        ranks = [0.0] * len(values)
        i = 0
        while i < len(values):
            j = i
            while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg
            i = j + 1
        return ranks

    rx, ry = _ranks(x), _ranks(y)
    n = len(x)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denx = sum((a - mx) ** 2 for a in rx) ** 0.5
    deny = sum((b - my) ** 2 for b in ry) ** 0.5
    if denx == 0 or deny == 0:
        return None
    return round(num / (denx * deny), 4)


def _correlation_pair(xs: list[float], ys: list[float]) -> tuple[float | None, float | None, int]:
    n = min(len(xs), len(ys))
    if n < 2:
        return None, None, n
    return _pearson_r(xs, ys), _spearman_rho(xs, ys), n


def _correlations_from_column(
    out_rows: list[dict],
    table_vals: list[float],
    col: str,
) -> tuple[float | None, float | None, int]:
    pairs = [
        (table_vals[i], float(out_rows[i][col]))
        for i in range(len(out_rows))
        if out_rows[i].get(col) not in ("", None)
    ]
    if len(pairs) < 2:
        return None, None, len(pairs)
    xs, ys = zip(*pairs)
    return _correlation_pair(list(xs), list(ys))


def _print_correlation_table(
    title: str,
    rows: list[tuple[str, float | None, float | None, int]],
) -> None:
    print(title)
    print(f"{'group':<40} {'pearson_r':>10} {'spearman_rho':>13} {'n':>4}")
    print("-" * 71)
    sorted_rows = sorted(
        rows,
        key=lambda item: (item[2] is None, -(item[2] if item[2] is not None else 0.0)),
    )
    for label, r_val, rho, n in sorted_rows:
        r_str = f"{r_val:+.4f}" if r_val is not None else "n/a"
        rho_str = f"{rho:+.4f}" if rho is not None else "n/a"
        print(f"{label:<40} {r_str:>10} {rho_str:>13} {n:>4}")
    print()


def _prefilter_group_correlations(
    model_rows: list[dict],
    table_counts: dict[str, int],
    compile_ms: dict[str, float],
    group_key: str,
) -> list[tuple[str, float | None, float | None, int]]:
    """Pool all model rows before best-config filtering; correlate num_tables vs speedup."""
    buckets: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for row in model_rows:
        query_id = row.get("query_id", "")
        if query_id not in table_counts or query_id not in compile_ms:
            continue
        speedup = _effective_speedup(row, compile_ms[query_id])
        if speedup is None:
            continue
        key = row.get(group_key, "")
        if not key:
            continue
        xs, ys = buckets[key]
        xs.append(float(table_counts[query_id]))
        ys.append(float(speedup))

    out: list[tuple[str, float | None, float | None, int]] = []
    for key in sorted(buckets):
        xs, ys = buckets[key]
        out.append((key, *_correlation_pair(xs, ys)))
    return out


def analyze_query_table_correlation(
    *,
    benchmark: str,
    scale_factor: float,
    gpu: str,
    cpu: str,
    results_dir: Path,
    sql_queries_dir: Path,
    leaderboard_compact: Path,
    output_csv: Path,
) -> Path:
    rows = _load_query_timing(benchmark, scale_factor, gpu, results_dir)
    gpu_rows = [r for r in rows if r.get("gpu") == gpu]
    compile_ms = _compile_times(gpu_rows)
    if not compile_ms:
        raise RuntimeError(f"No torch.compile baseline rows for {benchmark} sf={scale_factor} gpu={gpu}")

    table_counts = _table_counts(benchmark, sql_queries_dir)
    model_rows = [r for r in gpu_rows if r.get("run_kind") == "model"]

    # --- Before best-config filtering ---
    _print_correlation_table(
        "BEFORE filtering — num_tables vs speedup_vs_tc, grouped by framework "
        "(all model×level×query rows, sorted by Spearman rho):",
        _prefilter_group_correlations(model_rows, table_counts, compile_ms, "framework"),
    )
    _print_correlation_table(
        "BEFORE filtering — num_tables vs speedup_vs_tc, grouped by level "
        "(all model×framework×query rows, sorted by Spearman rho):",
        _prefilter_group_correlations(model_rows, table_counts, compile_ms, "level"),
    )

    # --- Best config per model (after filtering) ---
    best_configs = _load_best_model_configs(leaderboard_compact)

    sirius_col = _speedup_col("sirius")
    duckdb_col = _speedup_col("duckdb")
    llm_speedup_columns: list[str] = []
    llm_time_columns: list[str] = []
    speedup_columns: list[str] = []
    time_columns: list[str] = []
    column_labels: dict[str, str] = {}

    for model, (framework, level, _metric) in sorted(best_configs.items()):
        label = _model_combo_label(model, framework, level)
        sp_col = _speedup_col(label)
        tm_col = _time_col(label)
        llm_speedup_columns.append(sp_col)
        llm_time_columns.append(tm_col)
        speedup_columns.append(sp_col)
        time_columns.append(tm_col)
        column_labels[sp_col] = label
        column_labels[tm_col] = label

    sirius_time_col = _time_col("sirius")
    duckdb_time_col = _time_col("duckdb")
    speedup_columns.extend([sirius_col, duckdb_col])
    time_columns.extend([sirius_time_col, duckdb_time_col])
    column_labels[sirius_col] = "sirius"
    column_labels[duckdb_col] = "duckdb"
    column_labels[sirius_time_col] = "sirius"
    column_labels[duckdb_time_col] = "duckdb"

    sirius_by_q = _rows_for_slice(rows, gpu=gpu, model=SIRIUS_BASELINE_MODEL)
    duckdb_by_q = _rows_for_slice(rows, gpu=cpu, model=DUCKDB_BASELINE_MODEL)

    model_by_q: dict[str, dict[str, dict]] = {}
    for model, (framework, level, _) in best_configs.items():
        model_by_q[model] = _rows_for_slice(
            gpu_rows,
            gpu=gpu,
            model=model,
            framework=framework,
            level=level,
        )

    query_ids = sorted(q for q in compile_ms if q.startswith("q") and q in table_counts)

    out_rows: list[dict] = []
    for query_id in query_ids:
        row: dict = {
            "benchmark": benchmark,
            "scale_factor": sf_tag(scale_factor),
            "gpu": gpu,
            "query_id": query_id,
            "num_tables": table_counts[query_id],
            "torch_compile_ms": round(compile_ms[query_id], 3),
        }
        tc = compile_ms[query_id]

        for model, (framework, level, _) in sorted(best_configs.items()):
            label = _model_combo_label(model, framework, level)
            sp_col = _speedup_col(label)
            tm_col = _time_col(label)
            src = model_by_q[model].get(query_id)
            row[sp_col] = _effective_speedup(src, tc) if src else ""
            row[tm_col] = _effective_time(src, tc) if src else ""

        sirius_row = sirius_by_q.get(query_id)
        duckdb_row = duckdb_by_q.get(query_id)
        row[sirius_col] = _query_speedup(sirius_row, tc) if sirius_row else ""
        row[duckdb_col] = _query_speedup(duckdb_row, tc) if duckdb_row else ""
        row[sirius_time_col] = _effective_time(sirius_row, tc) if sirius_row else ""
        row[duckdb_time_col] = _effective_time(duckdb_row, tc) if duckdb_row else ""

        out_rows.append(row)

    fieldnames = [
        "benchmark",
        "scale_factor",
        "gpu",
        "query_id",
        "num_tables",
        "torch_compile_ms",
        *speedup_columns,
        *time_columns,
    ]
    _write_csv(output_csv, out_rows, fieldnames)

    print(
        f"Wrote {output_csv} ({len(out_rows)} queries, "
        f"{len(speedup_columns)} speedup + {len(time_columns)} time columns)"
    )
    print()

    table_vals = [float(r["num_tables"]) for r in out_rows]

    def _metric_correlations(cols: list[str]) -> list[tuple[str, float | None, float | None, int]]:
        return [
            (column_labels[col], *_correlations_from_column(out_rows, table_vals, col))
            for col in cols
        ]

    speedup_corr = _metric_correlations(speedup_columns)
    time_corr = _metric_correlations(time_columns)

    pooled_speedup_x: list[float] = []
    pooled_speedup_y: list[float] = []
    pooled_time_x: list[float] = []
    pooled_time_y: list[float] = []
    for i, row in enumerate(out_rows):
        nt = table_vals[i]
        for sp_col, tm_col in zip(llm_speedup_columns, llm_time_columns):
            sp_val = row.get(sp_col)
            tm_val = row.get(tm_col)
            if sp_val not in ("", None):
                pooled_speedup_x.append(nt)
                pooled_speedup_y.append(float(sp_val))
            if tm_val not in ("", None):
                pooled_time_x.append(nt)
                pooled_time_y.append(float(tm_val))

    speedup_corr.append(
        ("all_llms_pooled", *_correlation_pair(pooled_speedup_x, pooled_speedup_y))
    )
    time_corr.append(
        ("all_llms_pooled", *_correlation_pair(pooled_time_x, pooled_time_y))
    )

    _print_correlation_table(
        "AFTER filtering — num_tables vs speedup_vs_tc (best config per model, "
        "sorted by Spearman rho):",
        speedup_corr,
    )
    _print_correlation_table(
        "AFTER filtering — num_tables vs time_ms (best config per model, "
        "sorted by Spearman rho):",
        time_corr,
    )

    return output_csv


@hydra.main(
    version_base=None,
    config_path="conf",
    config_name="analyze_query_table_correlation",
)
def main(cfg: DictConfig) -> None:
    analyze_query_table_correlation(
        benchmark=str(cfg.benchmark),
        scale_factor=float(cfg.scale_factor),
        gpu=str(cfg.gpu),
        cpu=str(cfg.cpu),
        results_dir=_ROOT / str(cfg.results_dir),
        sql_queries_dir=_ROOT / str(cfg.sql_queries_dir),
        leaderboard_compact=_ROOT / str(cfg.leaderboard_compact),
        output_csv=_ROOT / str(cfg.output_csv),
    )


if __name__ == "__main__":
    main()
