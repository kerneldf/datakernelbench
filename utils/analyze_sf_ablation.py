"""
Scale-factor ablation over query_timing CSVs.

Finds queries where baseline torch.compile succeeded at every configured SF,
then writes per-model timing stats on that common query set (one row per SF).

Run from repo root::

    poetry run python utils/analyze_sf_ablation.py
    poetry run python utils/analyze_sf_ablation.py models=[azure/gpt-5.5]
    poetry run python utils/analyze_sf_ablation.py models=[azure/gpt-5.5] frameworks=[cuda] levels=[full]
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kernel_plans.prepare_results import _compile_times, _effective_time_ms
from kernel_plans.utils import sf_tag

GROUP_COLS = ("model", "framework", "level", "run_kind")

OUTPUT_COLUMNS = [
    "benchmark",
    "gpu",
    "scale_factor",
    "common_query_count",
    "model",
    "framework",
    "level",
    "run_kind",
    "mean_time_ms",
    "total_time_ms",
    "baseline_compile_total_ms",
    "overall_speedup_vs_torch_compile",
]


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sf_label(sf: float) -> str:
    return sf_tag(float(sf))


def _sf_list_tag(scale_factors: list[float]) -> str:
    return "_".join(_sf_label(sf) for sf in scale_factors)


def _load_rows(benchmark: str, gpu: str, scale_factors: list[float], results_dir: Path) -> list[dict]:
    path = results_dir / f"query_timing_{benchmark}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path} (run prepare_results for {benchmark} first)")
    sf_set = {float(sf) for sf in scale_factors}
    return [
        row
        for row in _read_csv(path)
        if row.get("benchmark") == benchmark
        and row.get("gpu") == gpu
        and float(row["scale_factor"]) in sf_set
    ]


def _group_key(row: dict) -> tuple:
    return tuple(row.get(col, "") for col in GROUP_COLS)


def _effective_for_query(by_query: dict[str, dict], query_id: str, compile_ms: float) -> float:
    if query_id in by_query:
        effective = _effective_time_ms(by_query[query_id], compile_ms)
        if effective is not None:
            return effective
    return compile_ms


def _model_sfs(group_rows: list[dict]) -> set[float]:
    return {float(row["scale_factor"]) for row in group_rows}


def _combo_label(model: str, framework: str, level: str) -> str:
    return f"{model} {framework}/{level}"


def _sf_stats(
    group_rows: list[dict],
    sf: float,
    common_queries: list[str],
    compile_ms: dict[str, float],
) -> tuple[float, float]:
    by_query: dict[str, dict] = {}
    for row in group_rows:
        if float(row["scale_factor"]) != sf:
            continue
        q = row["query_id"]
        prev = by_query.get(q)
        if prev is None or (not prev.get("time_median_ms") and row.get("time_median_ms")):
            by_query[q] = row
    times = [_effective_for_query(by_query, q, compile_ms[q]) for q in common_queries]
    total = sum(times)
    return round(total / len(common_queries), 3), round(total, 3)


def _parse_str_list(value) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _include_row(
    row: dict,
    models: set[str],
    frameworks: set[str],
    levels: set[str],
    include_baselines: bool,
) -> bool:
    run_kind = row.get("run_kind", "")
    if run_kind == "baseline":
        return include_baselines
    if run_kind != "model":
        return False
    if models and row.get("model", "") not in models:
        return False
    if frameworks and row.get("framework", "") not in frameworks:
        return False
    if levels and row.get("level", "") not in levels:
        return False
    return True


def analyze_sf_ablation(
    benchmark: str,
    scale_factors: list[float],
    gpu: str,
    results_dir: Path,
    output_dir: Path,
    models: list[str] | None = None,
    frameworks: list[str] | None = None,
    levels: list[str] | None = None,
    include_baselines: bool = True,
) -> Path:
    scale_factors = sorted({float(sf) for sf in scale_factors})
    model_filter = set(models or [])
    framework_filter = set(frameworks or [])
    level_filter = set(levels or [])

    rows = _load_rows(benchmark, gpu, scale_factors, results_dir)
    rows_by_sf: dict[float, list[dict]] = defaultdict(list)
    for row in rows:
        rows_by_sf[float(row["scale_factor"])].append(row)

    missing = [sf for sf in scale_factors if not rows_by_sf.get(sf)]
    if missing:
        raise ValueError(f"No query_timing rows for {benchmark}/{gpu} at scale factors: {missing}")

    succeeded_by_sf = {sf: set(_compile_times(rows_by_sf[sf]).keys()) for sf in scale_factors}
    common = sorted(set.intersection(*succeeded_by_sf.values()))
    excluded_by_sf = {sf: sorted(succeeded_by_sf[sf] - set(common)) for sf in scale_factors}

    compile_by_sf = {
        sf: {q: ms for q, ms in _compile_times(rows_by_sf[sf]).items() if q in common}
        for sf in scale_factors
    }
    compile_totals_by_sf = {sf: round(sum(compile_by_sf[sf].values()), 3) for sf in scale_factors}

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if _include_row(row, model_filter, framework_filter, level_filter, include_baselines):
            groups[_group_key(row)].append(row)

    sf_set = set(scale_factors)
    complete_groups: dict[tuple, list[dict]] = {}
    partial_groups: dict[tuple, set[float]] = {}
    for key, group_rows in groups.items():
        present = _model_sfs(group_rows)
        if present == sf_set:
            complete_groups[key] = group_rows
        else:
            partial_groups[key] = present

    out_rows: list[dict] = []
    for group_rows in complete_groups.values():
        sample = group_rows[0]
        for sf in scale_factors:
            mean_ms, total_ms = _sf_stats(group_rows, sf, common, compile_by_sf[sf])
            compile_total = compile_totals_by_sf[sf]
            out_rows.append(
                {
                    "benchmark": benchmark,
                    "gpu": gpu,
                    "scale_factor": _sf_label(sf),
                    "common_query_count": len(common),
                    "model": sample["model"],
                    "framework": sample["framework"],
                    "level": sample["level"],
                    "run_kind": sample["run_kind"],
                    "mean_time_ms": mean_ms,
                    "total_time_ms": total_ms,
                    "baseline_compile_total_ms": compile_total,
                    "overall_speedup_vs_torch_compile": (
                        round(compile_total / total_ms, 3) if total_ms > 0 else ""
                    ),
                }
            )

    out_rows.sort(key=lambda r: (r["model"], r["framework"], r["level"], r["scale_factor"]))

    out_path = output_dir / f"sf_ablation_{benchmark}_{gpu}_{_sf_list_tag(scale_factors)}.csv"
    _write_csv(out_path, out_rows)

    sf_labels = [_sf_label(sf) for sf in scale_factors]
    print(f"benchmark: {benchmark}  gpu: {gpu}  scale_factors: {sf_labels}")
    print(f"source: {results_dir / f'query_timing_{benchmark}.csv'}")
    if model_filter or framework_filter or level_filter:
        print(
            "filters:"
            f" models={sorted(model_filter) if model_filter else '(all)'}"
            f" frameworks={sorted(framework_filter) if framework_filter else '(all)'}"
            f" levels={sorted(level_filter) if level_filter else '(all)'}"
        )
    print()
    print("Succeeded query counts by scale factor:")
    for sf in scale_factors:
        print(f"  {_sf_label(sf)}: {len(succeeded_by_sf[sf])} queries")
    print()
    print(f"Common queries across all SFs ({len(common)}):")
    print(f"  {', '.join(common) if common else '(none)'}")
    print()
    print("Excluded from common set (succeeded at this SF but not in intersection):")
    for sf in scale_factors:
        excluded = excluded_by_sf[sf]
        print(f"  {_sf_label(sf)}: {', '.join(excluded) if excluded else '(none)'}")
    print()
    model_complete = [k for k in complete_groups if k[3] == "model"]
    print(f"Model/framework/level combos with results at all SFs ({len(model_complete)}):")
    if model_complete:
        labels = sorted(_combo_label(k[0], k[1], k[2]) for k in model_complete)
        print(f"  {', '.join(labels)}")
    else:
        print("  (none)")
    print()
    print(f"Partial combos excluded from output ({len(partial_groups)}):")
    if partial_groups:
        for (model, framework, level, run_kind), present in sorted(partial_groups.items()):
            missing = [_sf_label(sf) for sf in scale_factors if sf not in present]
            has = [_sf_label(sf) for sf in scale_factors if sf in present]
            suffix = f" ({run_kind})" if run_kind != "model" else ""
            print(
                f"  {_combo_label(model, framework, level)}{suffix}: "
                f"has {', '.join(has)}; missing {', '.join(missing)}"
            )
    else:
        print("  (none)")
    print()
    print(f"Wrote {out_path}")

    return out_path


@hydra.main(version_base=None, config_path="conf", config_name="analyze_sf_ablation")
def main(cfg: DictConfig) -> None:
    results_dir = Path(cfg.results_dir)
    if not results_dir.is_absolute():
        results_dir = _ROOT / results_dir
    output_dir = Path(cfg.output_dir)
    if not output_dir.is_absolute():
        output_dir = _ROOT / output_dir

    scale_factors = OmegaConf.to_container(cfg.scale_factors, resolve=True)
    if isinstance(scale_factors, (int, float, str)):
        scale_factors = [scale_factors]

    models = _parse_str_list(OmegaConf.to_container(cfg.get("models", []), resolve=True))
    frameworks = _parse_str_list(OmegaConf.to_container(cfg.get("frameworks", []), resolve=True))
    levels = _parse_str_list(OmegaConf.to_container(cfg.get("levels", []), resolve=True))

    analyze_sf_ablation(
        benchmark=str(cfg.benchmark),
        scale_factors=[float(sf) for sf in scale_factors],
        gpu=str(cfg.gpu),
        results_dir=results_dir,
        output_dir=output_dir,
        models=models,
        frameworks=frameworks,
        levels=levels,
        include_baselines=bool(cfg.get("include_baselines", True)),
    )


if __name__ == "__main__":
    main()
