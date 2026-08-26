"""
Validate baseline torch plans against DuckDB SQL results.

One Hydra run = one config slice (``benchmark``, ``scale_factor``, ``gpu``, ``model``),
matching ``benchmark_torch_plans.py``.

Run from repo root::

    poetry run python baseline/validate_torch_plans.py
    poetry run python baseline/validate_torch_plans.py model=torch_eager benchmark=tpch scale_factor=1

Writes (same directory as ``timing.csv``)::

  results/<benchmark>/<sf>/<gpu>/baseline_<model>/validation.csv
  logs/baseline/<benchmark>/<sf>/<gpu>/baseline_<model>/validate_torch_plans.log
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import hydra
from omegaconf import DictConfig
from tqdm.auto import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.utils import (  # noqa: E402
    BASELINE_OUTPUTS_DIR,
    BENCHMARKS_DIR,
    FAIL_CATEGORIES,
    data_dir,
    load_tables,
    sf_tag,
    torch_plan_path,
    validate_query,
)
from kernel_plans.utils import resolve_gpu, setup_logging  # noqa: E402
from results.paths import (  # noqa: E402
    baseline_model_name,
    baseline_run_log_path,
    normalize_baseline_torch_model,
    timing_run_dir,
    validation_csv,
)

VALIDATION_FIELDNAMES = ("id", "pass", "failure")
VALIDATE_LOG_NAME = "validate_torch_plans.log"


def _validation_row(*, query_id: str, passed: bool, failure: str = "") -> dict[str, str]:
    return {
        "id": query_id,
        "pass": "true" if passed else "false",
        "failure": failure if not passed else "",
    }


def _write_validation_csv(csv_path: Path, rows: list[dict[str, str]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=VALIDATION_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def validate_torch_plans(
    *,
    gpu: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    max_diffs: int = 5,
    limit: int | None = None,
    debug: bool = False,
) -> int:
    sf = sf_tag(scale_factor)
    sql_dir = BENCHMARKS_DIR / benchmark / "sql_queries"
    out_dir = timing_run_dir(benchmark, scale_factor, gpu, model)
    results_path = validation_csv(benchmark, scale_factor, gpu, model)
    log_path = baseline_run_log_path(
        benchmark, scale_factor, gpu, model, VALIDATE_LOG_NAME
    )
    log = setup_logging(log_path, debug=debug)

    sql_files = sorted(sql_dir.glob("q*.sql"))
    if limit is not None:
        sql_files = sql_files[:limit]
    if not sql_files:
        log.error("No SQL files in {}", sql_dir)
        return 1

    tables = load_tables(data_dir(benchmark, scale_factor, BENCHMARKS_DIR))
    passed: list[str] = []
    failed_by_category: defaultdict[str, list[str]] = defaultdict(list)
    validation_rows: list[dict[str, str]] = []

    log.info(
        "benchmark={} scale_factor={} gpu={} model={}",
        benchmark,
        scale_factor,
        gpu,
        baseline_model_name(model),
    )
    log.info("max_diffs={} limit={}", max_diffs, limit)
    log.info("results_dir={}", out_dir)
    log.info("")
    log.info("---- per-query ----")
    log.info("")

    desc = f"validate {baseline_model_name(model)} {benchmark}:{sf}/{gpu}"
    for sql_path in tqdm(sql_files, desc=desc):
        q = sql_path.stem
        py_path = torch_plan_path(benchmark, q, BASELINE_OUTPUTS_DIR)
        log.info("---- {} ----", q)

        if not py_path.is_file():
            failed_by_category["error_find_torch_plan"].append(q)
            validation_rows.append(
                _validation_row(query_id=q, passed=False, failure="error_find_torch_plan")
            )
            log.info("FAIL [error_find_torch_plan] expected {}", py_path)
            log.info("")
            continue

        category, message, tb = validate_query(
            sql_path, tables, py_path, model=model, max_diffs=max_diffs
        )
        if category == "pass":
            passed.append(q)
            validation_rows.append(_validation_row(query_id=q, passed=True))
            log.info("PASS")
        else:
            failed_by_category[category].append(q)
            validation_rows.append(_validation_row(query_id=q, passed=False, failure=category))
            log.info("FAIL [{}] {}", category, message.replace("\n", "\n  "))
            if tb:
                log.info("")
                log.info("  >>>>>>>>>> TRACEBACK >>>>>>>>>>")
                for line in tb.rstrip("\n").splitlines():
                    log.info("  {}", line)
                log.info("  <<<<<<<<<< TRACEBACK <<<<<<<<<<")
        log.info("")

    _write_validation_csv(results_path, validation_rows)

    total = len(sql_files)
    n_pass = len(passed)
    n_fail = total - n_pass
    pp = (100.0 * n_pass / total) if total else 0.0

    log.info("---- summary ----")
    log.info("queries total: {}", total)
    log.info("passed: {}/{} ({:.1f}%) — {}", n_pass, total, pp, ", ".join(passed) or "(none)")
    log.info("failed: {}/{} ({:.1f}%)", n_fail, total, 100.0 - pp)
    log.info("")
    log.info("failures by category:")
    any_fail = False
    for key, label in FAIL_CATEGORIES.items():
        queries = failed_by_category.get(key)
        if queries:
            log.info("  {}: {} — {}", label, len(queries), ", ".join(queries))
            any_fail = True
    if not any_fail:
        log.info("  (none)")
    log.info("validation: {}", results_path)
    log.info("log: {}", log_path)
    return 0 if n_fail == 0 else 1


@hydra.main(version_base=None, config_path="conf", config_name="validate_torch_plans")
def main(cfg: DictConfig) -> None:
    gpu = resolve_gpu(cfg.gpu)
    model = normalize_baseline_torch_model(cfg.model)
    scale_factor = float(cfg.scale_factor)
    raise SystemExit(
        validate_torch_plans(
            gpu=gpu,
            benchmark=cfg.benchmark,
            scale_factor=scale_factor,
            model=model,
            max_diffs=int(cfg.max_diffs),
            limit=cfg.limit,
            debug=bool(cfg.debug),
        )
    )


if __name__ == "__main__":
    main()
