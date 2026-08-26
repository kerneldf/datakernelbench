"""
Prompt ablation analysis over kernel-plan logs vs leaderboard baselines.

For each prompt drop under logs/kernel_plans/ablations, reads
overall_speedup_vs_torch_compile from generate_kernel_plans.json.
Compares against the no-drop value from results/leaderboards.

Run from repo root::

    poetry run python utils/analyze_prompt_ablation.py
    poetry run python utils/analyze_prompt_ablation.py models=[azure/gpt-5.5]
    poetry run python utils/analyze_prompt_ablation.py models=[azure/gpt-5.5] frameworks=[cuda] levels=[full]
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

from kernel_plans.utils import sf_tag

OUTPUT_COLUMNS = [
    "benchmark",
    "gpu",
    "scale_factor",
    "model",
    "framework",
    "level",
    "prompt_drop",
    "overall_speedup_vs_torch_compile",
    "baseline_overall_speedup_vs_torch_compile",
    "delta_vs_baseline",
]

JSON_NAME = "generate_kernel_plans.json"
LEADERBOARD_DIR = "leaderboards"


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _parse_str_list(value) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _sf_label(sf: float) -> str:
    return sf_tag(float(sf))


def _combo_key(model: str, framework: str, level: str) -> tuple[str, str, str]:
    return (model, framework, level)


def _matches_filters(
    model: str,
    framework: str,
    level: str,
    models: set[str],
    frameworks: set[str],
    levels: set[str],
) -> bool:
    if models and model not in models:
        return False
    if frameworks and framework not in frameworks:
        return False
    if levels and level not in levels:
        return False
    return True


def _load_leaderboard_baselines(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    results_dir: Path,
) -> dict[tuple[str, str, str], float]:
    sf = _sf_label(scale_factor)
    path = results_dir / LEADERBOARD_DIR / f"{benchmark}_{sf}_{gpu}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path} (run prepare_results first)")
    baselines: dict[tuple[str, str, str], float] = {}
    for row in _read_csv(path):
        if row.get("run_kind", "") != "model":
            continue
        speedup = row.get("overall_speedup_vs_torch_compile", "")
        if speedup in (None, ""):
            continue
        key = _combo_key(row["model"], row["framework"], row["level"])
        baselines[key] = round(float(speedup), 3)
    return baselines


def _load_ablation_runs(
    logs_dir: Path,
    benchmark: str,
    scale_factor: float,
    gpu: str,
) -> dict[str, dict[tuple[str, str, str], float]]:
    sf = _sf_label(scale_factor)
    runs: dict[str, dict[tuple[str, str, str], float]] = {}
    if not logs_dir.is_dir():
        raise FileNotFoundError(f"Missing ablation logs dir: {logs_dir}")

    for json_path in sorted(logs_dir.glob(f"*/{benchmark}/{sf}/{gpu}/*/*/*/{JSON_NAME}")):
        prompt_drop = json_path.relative_to(logs_dir).parts[0]
        with json_path.open(encoding="utf-8") as f:
            doc = json.load(f)
        speedup = doc.get("aggregate", {}).get("summary", {}).get("overall_speedup_vs_torch_compile")
        if speedup is None:
            continue
        key = _combo_key(doc["model"], doc["framework"], doc["level"])
        runs.setdefault(prompt_drop, {})[key] = round(float(speedup), 3)
    return runs


def _row(
    benchmark: str,
    gpu: str,
    scale_factor: float,
    model: str,
    framework: str,
    level: str,
    prompt_drop: str,
    speedup: float,
    baseline: float | None,
) -> dict:
    delta = round(speedup - baseline, 3) if baseline is not None else ""
    return {
        "benchmark": benchmark,
        "gpu": gpu,
        "scale_factor": _sf_label(scale_factor),
        "model": model,
        "framework": framework,
        "level": level,
        "prompt_drop": prompt_drop,
        "overall_speedup_vs_torch_compile": speedup,
        "baseline_overall_speedup_vs_torch_compile": baseline if baseline is not None else "",
        "delta_vs_baseline": delta,
    }


def analyze_prompt_ablation(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    logs_dir: Path,
    results_dir: Path,
    output_dir: Path,
    models: list[str] | None = None,
    frameworks: list[str] | None = None,
    levels: list[str] | None = None,
) -> Path:
    model_filter = set(models or [])
    framework_filter = set(frameworks or [])
    level_filter = set(levels or [])

    baselines = _load_leaderboard_baselines(benchmark, scale_factor, gpu, results_dir)
    ablation_runs = _load_ablation_runs(logs_dir, benchmark, scale_factor, gpu)
    prompt_drops = sorted(ablation_runs)

    filtered_baselines = {
        key: val
        for key, val in baselines.items()
        if _matches_filters(key[0], key[1], key[2], model_filter, framework_filter, level_filter)
    }
    filtered_ablations = {
        drop: {
            key: val
            for key, val in combos.items()
            if _matches_filters(key[0], key[1], key[2], model_filter, framework_filter, level_filter)
        }
        for drop, combos in ablation_runs.items()
    }

    combo_keys: set[tuple[str, str, str]] = set()
    for combos in filtered_ablations.values():
        combo_keys.update(combos)

    out_rows: list[dict] = []
    for model, framework, level in sorted(combo_keys):
        baseline = filtered_baselines.get((model, framework, level))
        if baseline is not None:
            out_rows.append(
                _row(benchmark, gpu, scale_factor, model, framework, level, "none", baseline, baseline)
            )
        for drop in prompt_drops:
            speedup = filtered_ablations.get(drop, {}).get((model, framework, level))
            if speedup is None:
                continue
            out_rows.append(
                _row(benchmark, gpu, scale_factor, model, framework, level, drop, speedup, baseline)
            )

    out_rows.sort(key=lambda r: (r["model"], r["framework"], r["level"], r["prompt_drop"]))

    out_path = output_dir / f"prompt_ablation_{benchmark}_{gpu}_{_sf_label(scale_factor)}.csv"
    _write_csv(out_path, out_rows)

    sf_label = _sf_label(scale_factor)
    print(f"benchmark: {benchmark}  gpu: {gpu}  scale_factor: {sf_label}")
    print(f"logs: {logs_dir}")
    print(f"leaderboard: {results_dir / LEADERBOARD_DIR / f'{benchmark}_{sf_label}_{gpu}.csv'}")
    if model_filter or framework_filter or level_filter:
        print(
            "filters:"
            f" models={sorted(model_filter) if model_filter else '(all)'}"
            f" frameworks={sorted(framework_filter) if framework_filter else '(all)'}"
            f" levels={sorted(level_filter) if level_filter else '(all)'}"
        )
    print()
    print(f"Prompt drops found ({len(prompt_drops)}):")
    print(f"  {', '.join(prompt_drops) if prompt_drops else '(none)'}")
    print()
    print(f"Model/framework/level combos in output ({len(combo_keys)}):")
    if combo_keys:
        labels = sorted(f"{m} {f}/{l}" for m, f, l in combo_keys)
        print(f"  {', '.join(labels)}")
    else:
        print("  (none)")
    print()
    missing_baselines = sorted(
        key
        for drop, combos in filtered_ablations.items()
        for key in combos
        if key not in filtered_baselines
    )
    if missing_baselines:
        print("Ablation runs without leaderboard baseline:")
        for model, framework, level in missing_baselines:
            print(f"  {model} {framework}/{level}")
    else:
        print("Ablation runs without leaderboard baseline: (none)")
    print()
    print(f"Wrote {out_path}")

    return out_path


@hydra.main(version_base=None, config_path="conf", config_name="analyze_prompt_ablation")
def main(cfg: DictConfig) -> None:
    logs_dir = Path(cfg.logs_dir)
    if not logs_dir.is_absolute():
        logs_dir = _ROOT / logs_dir
    results_dir = Path(cfg.results_dir)
    if not results_dir.is_absolute():
        results_dir = _ROOT / results_dir
    output_dir = Path(cfg.output_dir)
    if not output_dir.is_absolute():
        output_dir = _ROOT / output_dir

    analyze_prompt_ablation(
        benchmark=str(cfg.benchmark),
        scale_factor=float(cfg.scale_factor),
        gpu=str(cfg.gpu),
        logs_dir=logs_dir,
        results_dir=results_dir,
        output_dir=output_dir,
        models=_parse_str_list(OmegaConf.to_container(cfg.get("models", []), resolve=True)),
        frameworks=_parse_str_list(OmegaConf.to_container(cfg.get("frameworks", []), resolve=True)),
        levels=_parse_str_list(OmegaConf.to_container(cfg.get("levels", []), resolve=True)),
    )


if __name__ == "__main__":
    main()
