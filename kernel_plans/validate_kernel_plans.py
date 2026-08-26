"""
Validate kernel plans against the baseline torch plan across datasets.

Reads ``generate_kernel_plans.json`` and only re-checks queries that originally
passed correctness (``correct: true``). For each dataset under ``data/<tag>/``,
runs baseline + candidate and compares with ``compare_outputs``.

Run from repo root::

    poetry run python kernel_plans/validate_kernel_plans.py
    poetry run python kernel_plans/validate_kernel_plans.py datasets=[sf1,sf10_s1]
"""

from __future__ import annotations

import json
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import hydra
from omegaconf import DictConfig, ListConfig, OmegaConf
from tqdm.auto import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kernel_plans.benchmark_kernel_plans import validate_vs_baseline  # noqa: E402
from kernel_plans.utils import (  # noqa: E402
    BENCHMARK_DIR,
    baseline_plan_path,
    load_module_from_path,
    load_tables,
    log_dir,
    output_dir,
    resolve_gpu,
    setup_logging,
)

FAIL_CATEGORIES = {
    "error_not_found": "candidate kernel plan missing",
    "error_find_baseline": "baseline torch plan missing",
    "error_load_baseline": "baseline torch plan load error",
    "error_load_candidate": "candidate plan load error",
    "error_run_baseline": "baseline run_query error",
    "error_run_candidate": "candidate run_query error",
    "mismatch_columns": "column names/order differ",
    "mismatch_rows": "row count differs",
    "mismatch_values": "cell values differ",
}


def _data_dir(benchmark: str, dataset: str) -> Path:
    return BENCHMARK_DIR / benchmark / "data" / dataset


def _require_data(benchmark: str, dataset: str) -> Path:
    path = _data_dir(benchmark, dataset)
    if not path.is_dir():
        raise FileNotFoundError(f"Data directory not found: {path}")
    return path


def _as_dataset_list(datasets) -> list[str]:
    if isinstance(datasets, (list, ListConfig, tuple)):
        return [str(d) for d in datasets]
    if datasets is None:
        return []
    return [str(datasets)]


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 1) if d else 0.0


def load_originally_correct_queries(generate_json: Path) -> tuple[list[str], int]:
    """Return (sorted correct query ids, total queries) from generate_kernel_plans.json."""
    if not generate_json.is_file():
        raise FileNotFoundError(f"generate_kernel_plans.json not found: {generate_json}")

    data = json.loads(generate_json.read_text(encoding="utf-8"))
    overview = (data.get("aggregate") or {}).get("summary", {}).get("overview") or []
    if not overview:
        raise ValueError(f"No aggregate.summary.overview in {generate_json}")

    correct = sorted(row["query"] for row in overview if row.get("correct"))
    return correct, len(overview)


def validate_query_on_dataset(
    *,
    query: str,
    benchmark: str,
    candidate_path: Path,
    tables: dict,
    max_diffs: int = 5,
) -> tuple[str, str, str]:
    """Compare candidate vs baseline torch plan on ``tables``."""
    bpath = baseline_plan_path(benchmark, query)
    if not bpath.is_file():
        return "error_find_baseline", f"missing {bpath}", ""
    if not candidate_path.is_file():
        return "error_not_found", f"missing {candidate_path}", ""

    try:
        baseline_mod = load_module_from_path(bpath)
    except Exception as exc:
        return "error_load_baseline", str(exc), traceback.format_exc()

    try:
        candidate_mod = load_module_from_path(candidate_path)
    except Exception as exc:
        return "error_load_candidate", str(exc), traceback.format_exc()

    return validate_vs_baseline(baseline_mod, candidate_mod, tables, max_diffs=max_diffs)


def validate_kernel_plans(
    *,
    gpu: str,
    framework: str,
    level: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    datasets: list[str],
    max_diffs: int = 5,
    limit: int | None = None,
    debug: bool = False,
) -> int:
    if not datasets:
        raise ValueError("datasets must be a non-empty list (e.g. [sf1, sf10, sf10_s1])")

    plan_out = output_dir(benchmark, scale_factor, gpu, model, framework, level)
    ldir = log_dir(benchmark, scale_factor, gpu, model, framework, level)
    ldir.mkdir(parents=True, exist_ok=True)
    log_path = ldir / "validate_kernel_plans.log"
    json_path = log_path.with_suffix(".json")
    generate_json = ldir / "generate_kernel_plans.json"
    log = setup_logging(log_path, debug=debug)

    originally_correct, queries_total = load_originally_correct_queries(generate_json)
    if limit is not None:
        originally_correct = originally_correct[:limit]

    for tag in datasets:
        _require_data(benchmark, tag)

    log.info(
        "gpu={} framework={} level={} benchmark={} scale_factor={} model={}",
        gpu,
        framework,
        level,
        benchmark,
        scale_factor,
        model,
    )
    log.info("datasets={}", datasets)
    log.info("plans={}", plan_out)
    log.info("generate_json={}", generate_json)
    log.info(
        "queries_total={}  originally_correct={} — {}",
        queries_total,
        len(originally_correct),
        ", ".join(originally_correct) or "(none)",
    )
    log.info("max_diffs={} limit={}", max_diffs, limit)
    log.info("")

    results: dict[str, dict[str, dict]] = {}
    failed_by_category: defaultdict[str, list[str]] = defaultdict(list)
    query_ok: dict[str, bool] = {q: True for q in originally_correct}

    for tag in datasets:
        data_path = _require_data(benchmark, tag)
        log.info("---- dataset {} ----", tag)
        if not originally_correct:
            log.info("(no originally-correct queries)")
            log.info("")
            continue

        tables = load_tables(data_path)
        for q in tqdm(originally_correct, desc=f"validate {tag}"):
            category, message, tb = validate_query_on_dataset(
                query=q,
                benchmark=benchmark,
                candidate_path=plan_out / f"{q}.py",
                tables=tables,
                max_diffs=max_diffs,
            )
            passed = category == "pass"
            if not passed:
                query_ok[q] = False
                failed_by_category[category].append(f"{q}:{tag}")

            results.setdefault(q, {})[tag] = {
                "correctness": category,
                "message": message,
                "traceback": tb if debug else "",
            }
            log.info(
                "{} @ {}: {}",
                q,
                tag,
                "PASS" if passed else f"FAIL [{category}]",
            )
            if not passed and message:
                log.info("  {}", message.replace("\n", "\n  "))
            if debug and tb:
                log.debug("traceback:\n{}", tb)

        log.info("")

    matching = sorted(q for q, ok in query_ok.items() if ok)
    conflicting = sorted(q for q, ok in query_ok.items() if not ok)
    n_orig = len(originally_correct)
    n_match = len(matching)
    n_conflict = len(conflicting)
    matching_rate_pct = _pct(n_match, n_orig)
    conflicting_rate_pct = _pct(n_conflict, n_orig)

    aggregate = {
        "queries_total": queries_total,
        "originally_passed": n_orig,
        "matching": n_match,
        "conflicting": n_conflict,
        "matching_rate_pct": matching_rate_pct,
        "conflicting_rate_pct": conflicting_rate_pct,
        "matching_queries": matching,
        "conflicting_queries": conflicting,
        "originally_passed_queries": originally_correct,
        "datasets": datasets,
        "failed_by_category": {
            FAIL_CATEGORIES.get(k, k): v for k, v in failed_by_category.items()
        },
    }
    json_path.write_text(
        json.dumps(
            {
                "gpu": gpu,
                "framework": framework,
                "level": level,
                "benchmark": benchmark,
                "scale_factor": scale_factor,
                "model": model,
                "datasets": datasets,
                "queries_total": queries_total,
                "originally_passed": n_orig,
                "matching": n_match,
                "conflicting": n_conflict,
                "matching_rate_pct": matching_rate_pct,
                "conflicting_rate_pct": conflicting_rate_pct,
                "aggregate": aggregate,
                "queries": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    log.info("---- summary ----")
    log.info("queries_total: {}", queries_total)
    log.info("originally_passed: {} — {}", n_orig, ", ".join(originally_correct) or "(none)")
    log.info(
        "matching: {} ({:.1f}%) — {}",
        n_match,
        matching_rate_pct,
        ", ".join(matching) or "(none)",
    )
    log.info(
        "conflicting: {} ({:.1f}%) — {}",
        n_conflict,
        conflicting_rate_pct,
        ", ".join(conflicting) or "(none)",
    )
    if failed_by_category:
        log.info("failures by category:")
        for cat, keys in failed_by_category.items():
            label = FAIL_CATEGORIES.get(cat, cat)
            log.info("  {}: {} — {}", label, len(keys), ", ".join(keys))
    log.info("json: {}", json_path)
    log.info("log: {}", log_path)
    return 0 if n_conflict == 0 else 1


@hydra.main(version_base=None, config_path="conf", config_name="validate_kernel_plans")
def main(cfg: DictConfig) -> None:
    gpu = resolve_gpu(cfg.gpu)
    datasets = _as_dataset_list(OmegaConf.to_container(cfg.datasets, resolve=True))
    raise SystemExit(
        validate_kernel_plans(
            gpu=gpu,
            framework=cfg.framework,
            level=cfg.level,
            benchmark=cfg.benchmark,
            scale_factor=float(cfg.scale_factor),
            model=cfg.model,
            datasets=datasets,
            max_diffs=int(cfg.max_diffs),
            limit=cfg.limit,
            debug=bool(cfg.debug),
        )
    )


if __name__ == "__main__":
    main()
