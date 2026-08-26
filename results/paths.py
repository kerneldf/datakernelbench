"""Path helpers for persisted timing records (baseline torch, kernel plans, LLM models)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
BASELINE_LOGS_DIR = ROOT / "logs" / "baseline"
BASELINE_DB_LOGS_DIR = ROOT / "logs" / "baseline_db"
DUCKDB_BASELINE_JSON_NAME = "benchmark_duckdb.json"
SIRIUS_BASELINE_JSON_NAME = "benchmark_sirius.json"

# Baseline torch execution variants (one run / one results dir per model).
BASELINE_TORCH_MODELS = ("torch_eager", "torch_compile")
BASELINE_MODEL_PREFIX = "baseline_"


def baseline_model_name(model: str) -> str:
    """``torch_eager`` → ``baseline_torch_eager`` (results dir name and metadata)."""
    name = model.strip().lower()
    if name.startswith(BASELINE_MODEL_PREFIX):
        return name
    return f"{BASELINE_MODEL_PREFIX}{name}"


def baseline_model_short(model: str) -> str:
    """``baseline_torch_eager`` → ``torch_eager`` (Hydra config / execution mode)."""
    name = model.strip().lower()
    if name.startswith(BASELINE_MODEL_PREFIX):
        return name[len(BASELINE_MODEL_PREFIX) :]
    return name


def normalize_baseline_torch_model(model: str) -> str:
    """Hydra ``model`` value: ``torch_eager`` or ``torch_compile``."""
    name = baseline_model_short(str(model))
    if name not in BASELINE_TORCH_MODELS:
        raise ValueError(f"model must be one of {BASELINE_TORCH_MODELS}, got {model!r}")
    return name


def sf_tag(scale_factor: float) -> str:
    from kernel_plans.utils import sf_tag as _sf_tag

    return _sf_tag(scale_factor)


def timing_run_dir(benchmark: str, scale_factor: float, gpu: str, model: str) -> Path:
    """``results/<benchmark>/<sf>/<gpu>/<baseline_model>/`` (e.g. baseline_torch_eager)."""
    return RESULTS_DIR / benchmark / sf_tag(scale_factor) / gpu / baseline_model_name(model)


def timing_csv(benchmark: str, scale_factor: float, gpu: str, model: str) -> Path:
    return timing_run_dir(benchmark, scale_factor, gpu, model) / "timing.csv"


def timing_metadata_json(benchmark: str, scale_factor: float, gpu: str, model: str) -> Path:
    return timing_run_dir(benchmark, scale_factor, gpu, model) / "metadata.json"


def validation_csv(benchmark: str, scale_factor: float, gpu: str, model: str) -> Path:
    """Per-query pass/fail; same run dir as ``timing.csv`` (join on ``id``)."""
    return timing_run_dir(benchmark, scale_factor, gpu, model) / "validation.csv"


def kernel_plan_run_dir(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    model: str,
    framework: str,
    level: str,
) -> Path:
    """``results/<benchmark>/<sf>/<gpu>/<model>/<framework>/<level>/``."""
    from kernel_plans.utils import model_tag

    return (
        RESULTS_DIR
        / benchmark
        / sf_tag(scale_factor)
        / gpu
        / model_tag(model)
        / framework
        / level
    )


def kernel_plan_timing_csv(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    model: str,
    framework: str,
    level: str,
) -> Path:
    return kernel_plan_run_dir(benchmark, scale_factor, gpu, model, framework, level) / "timing.csv"


def kernel_plan_validation_csv(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    model: str,
    framework: str,
    level: str,
) -> Path:
    return kernel_plan_run_dir(benchmark, scale_factor, gpu, model, framework, level) / "validation.csv"


def kernel_plan_metadata_json(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    model: str,
    framework: str,
    level: str,
) -> Path:
    return kernel_plan_run_dir(benchmark, scale_factor, gpu, model, framework, level) / "metadata.json"


def duckdb_baseline_json(benchmark: str, scale_factor: float, cpu_slug: str) -> Path:
    """``logs/baseline_db/<benchmark>/<sf>/<cpu_slug>/benchmark_duckdb.json``."""
    return (
        BASELINE_DB_LOGS_DIR
        / benchmark
        / sf_tag(scale_factor)
        / cpu_slug
        / DUCKDB_BASELINE_JSON_NAME
    )


def sirius_baseline_json(benchmark: str, scale_factor: float, gpu: str) -> Path:
    """``logs/baseline_db/<benchmark>/<sf>/<gpu>/benchmark_sirius.json``."""
    return (
        BASELINE_DB_LOGS_DIR
        / benchmark
        / sf_tag(scale_factor)
        / gpu
        / SIRIUS_BASELINE_JSON_NAME
    )


def baseline_run_log_path(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    model: str,
    log_name: str,
) -> Path:
    """``logs/baseline/<benchmark>/<sf>/<gpu>/<baseline_model>/<log_name>``."""
    return (
        BASELINE_LOGS_DIR
        / benchmark
        / sf_tag(scale_factor)
        / gpu
        / baseline_model_name(model)
        / log_name
    )
