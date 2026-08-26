"""Shared helpers for kernel-plan generation and benchmarking (self-contained)."""

from __future__ import annotations

import json
import os
import importlib.util
import gc
import linecache
import logging
import re
import shutil
import tempfile
import types
from datetime import datetime
from pathlib import Path

import cudf
import pandas as pd
import torch
from dotenv import load_dotenv
from loguru import logger
from openai import OpenAI
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts" / "kernel_plans"

BENCHMARK_DIR = ROOT / "benchmarks"
BASELINE_DIR = ROOT / "outputs" / "baseline"
OUTPUTS_DIR = ROOT / "outputs" / "kernel_plans"
LOGS_DIR = ROOT / "logs" / "kernel_plans"

SUPPORTED_GPUS = ("h100", "a100", "v100")
SUPPORTED_FRAMEWORKS = ("triton", "cuda", "pytorch")
SUPPORTED_LEVELS = ("core", "full")

SQL_PLACEHOLDER = "{{INSERT_SQL_QUERY_HERE}}"
REF_PLAN_PLACEHOLDER = "{{INSERT_REFERENCE_TORCH_PLAN_HERE}}"

WARMUP = 2
RUNS = 5

_NOISY_LOGGERS = ("httpx", "httpcore", "openai", "urllib3", "hydra")


def silence_noisy_loggers() -> None:
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def progress_phase(pbar=None, *, progress_path: Path | None = None, **fields) -> None:
    """Update tqdm postfix; workers may write progress_path for parent polling."""
    if pbar is not None:
        pbar.set_postfix(**fields, refresh=True)
    if progress_path is not None:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(json.dumps(fields), encoding="utf-8")


def refresh_postfix_from_progress(pbar, progress_path: Path, *, default: dict | None = None) -> None:
    if pbar is None:
        return
    fields = default
    if progress_path.is_file():
        try:
            fields = json.loads(progress_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    if fields:
        pbar.set_postfix(**fields, refresh=True)


def describe_stats(values: list[float]) -> dict | None:
    if not values:
        return None
    return pd.Series(values, dtype=float).describe().round(3).to_dict()


def log_df(log, df: pd.DataFrame) -> None:
    for line in df.to_string(index=False).splitlines():
        log.info("  {}", line)


def setup_logging(log_path: Path | None = None, *, debug: bool = False, append: bool = False):
    """Mirror terminal output to stdout and optional run log file."""
    silence_noisy_loggers()
    logger.remove()
    level = "DEBUG" if debug else "INFO"

    def _stdout(msg: str) -> None:
        tqdm.write(msg.rstrip("\n"))

    logger.add(_stdout, format="{message}", level=level)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_path,
            format="{message}",
            level=level,
            mode="a" if append else "w",
            encoding="utf-8",
        )
    return logger


def sf_tag(scale_factor: float) -> str:
    """Directory tag: sf1, sf10, sf0_01 (underscore only when scale_factor < 1)."""
    sf = float(scale_factor)
    if sf < 1:
        return f"sf{str(sf).replace('.', '_')}"
    if sf == int(sf):
        return f"sf{int(sf)}"
    return f"sf{str(sf).replace('.', '_')}"


def model_tag(model: str) -> str:
    """Filesystem-safe tag from a LiteLLM model id (e.g. ``aws/claude-opus-4-7`` → ``aws__claude-opus-4-7``)."""
    return model.strip().lower().replace("/", "__").replace(":", "_")


def run_dir(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    model: str,
    framework: str,
    level: str,
) -> Path:
    """``<benchmark>/<sf>/<gpu>/<model>/<framework>/<level>/`` — matches baseline results layout."""
    return (
        Path(benchmark)
        / sf_tag(scale_factor)
        / gpu
        / model_tag(model)
        / framework
        / level
    )


def ablation_prefix(
    *,
    drop_data_prompt: bool = False,
    drop_gpu_prompt: bool = False,
) -> Path | None:
    if drop_data_prompt and drop_gpu_prompt:
        return Path("ablations") / "drop_data_and_gpu_prompt"
    if drop_data_prompt:
        return Path("ablations") / "drop_data_prompt"
    if drop_gpu_prompt:
        return Path("ablations") / "drop_gpu_prompt"
    return None


def output_dir(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    model: str,
    framework: str,
    level: str,
    *,
    drop_data_prompt: bool = False,
    drop_gpu_prompt: bool = False,
) -> Path:
    rel = run_dir(benchmark, scale_factor, gpu, model, framework, level)
    abl = ablation_prefix(
        drop_data_prompt=drop_data_prompt, drop_gpu_prompt=drop_gpu_prompt
    )
    if abl is not None:
        rel = abl / rel
    return OUTPUTS_DIR / rel


def log_dir(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    model: str,
    framework: str,
    level: str,
    *,
    drop_data_prompt: bool = False,
    drop_gpu_prompt: bool = False,
) -> Path:
    rel = run_dir(benchmark, scale_factor, gpu, model, framework, level)
    abl = ablation_prefix(
        drop_data_prompt=drop_data_prompt, drop_gpu_prompt=drop_gpu_prompt
    )
    if abl is not None:
        rel = abl / rel
    return LOGS_DIR / rel


def reset_run_dir(path: Path) -> None:
    """Remove prior run artifacts at path so a new run starts clean."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


reset_log_dir = reset_run_dir  # alias


def log_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(seconds, 60)
    if mins < 60:
        return f"{int(mins)}m {secs:.1f}s"
    hours, mins = divmod(mins, 60)
    return f"{int(hours)}h {int(mins)}m {secs:.1f}s"


_CUDA_POISON_MARKERS = (
    "illegal memory access",
    "cudaerrorillegaladdress",
    "cuda_error_illegal_address",
    "cuda error",
)


def _text_has_cuda_error(text: str) -> bool:
    lower = text.lower()
    return any(m in lower for m in _CUDA_POISON_MARKERS)


def query_had_cuda_error(summary: dict) -> bool:
    for rnd in summary.get("rounds", []):
        for key in ("message", "traceback"):
            if _text_has_cuda_error(rnd.get(key) or ""):
                return True
    if _text_has_cuda_error(summary.get("reason") or ""):
        return True
    return False


def bench_had_cuda_error(bench: dict) -> bool:
    return result_had_cuda_error(bench)


def result_had_cuda_error(result: dict) -> bool:
    return _text_has_cuda_error(result.get("message") or "") or _text_has_cuda_error(
        result.get("traceback") or ""
    )


def try_reset_cuda_device() -> bool:
    """Last-resort reset after illegal memory access; may allow cuDF reload."""
    if not torch.cuda.is_available():
        return True
    try:
        import cupy.cuda.runtime as rt

        rt.deviceReset()
        return True
    except Exception:
        pass
    try:
        import ctypes

        err = ctypes.CDLL("libcudart.so").cudaDeviceReset()
        return err == 0
    except Exception:
        return False


def release_gpu_memory() -> bool:
    """Best-effort GPU cleanup between queries. Returns False if CUDA may be poisoned."""
    poisoned = False
    gc.collect()
    try:
        torch._dynamo.reset()
    except Exception:
        poisoned = True
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            poisoned = True
        try:
            torch.cuda.empty_cache()
        except Exception:
            poisoned = True
    return not poisoned


def recover_after_gpu_query(
    tables: dict[str, cudf.DataFrame],
    *,
    query: str,
    had_cuda_error: bool,
    benchmark: str,
    scale_factor: float,
    log,
) -> bool:
    """Clear GPU cache; reload cuDF tables if a bad kernel poisoned CUDA.

    Returns False if the GPU context is unrecoverable — caller should stop the run.
    """
    cuda_ok = release_gpu_memory()
    if cuda_ok and not had_cuda_error:
        return True
    log.warning("CUDA error after {} — attempting device reset and table reload", query)
    if try_reset_cuda_device():
        log.info("CUDA device reset after {}", query)
    try:
        fresh = load_tables(data_path(benchmark, scale_factor))
        tables.clear()
        tables.update(fresh)
        release_gpu_memory()
        log.info("tables reloaded after {}", query)
        return True
    except Exception as exc:
        log.error("table reload failed after {}: {}", query, exc)
        log.error(
            "GPU context unrecoverable — stop the run and restart the process "
            "(remaining queries will fail until restart)"
        )
        return False


def recover_after_query(
    tables: dict[str, cudf.DataFrame],
    summary: dict,
    *,
    benchmark: str,
    scale_factor: float,
    log,
) -> bool:
    return recover_after_gpu_query(
        tables,
        query=summary.get("query", "?"),
        had_cuda_error=query_had_cuda_error(summary),
        benchmark=benchmark,
        scale_factor=scale_factor,
        log=log,
    )


def data_path(benchmark: str, scale_factor: float) -> Path:
    return BENCHMARK_DIR / benchmark / "data" / sf_tag(scale_factor)


def baseline_plan_path(benchmark: str, query: str) -> Path:
    """Baseline torch plan (shared across scale factors): outputs/baseline/<benchmark>/qNN.py"""
    return BASELINE_DIR / benchmark / f"{query}.py"


def sql_path(benchmark: str, query: str) -> Path:
    return BENCHMARK_DIR / benchmark / "sql_queries" / f"{query}.sql"


def detect_gpu() -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no GPU detected.")
    name = torch.cuda.get_device_name(0).lower()
    for gpu in SUPPORTED_GPUS:
        if gpu in name:
            return gpu
    raise RuntimeError(
        f"Unsupported GPU '{torch.cuda.get_device_name(0)}'. "
        f"Expected one of: {', '.join(g.upper() for g in SUPPORTED_GPUS)}."
    )


def resolve_gpu(gpu: str | None) -> str:
    return gpu if gpu else detect_gpu()


def configure_cudf_io_env() -> None:
    """Disable cuFile/GDS CSV path in libcudf (avoids cufile worker crashes in subprocesses)."""
    os.environ.setdefault("LIBCUDF_CUFILE_POLICY", "OFF")


def worker_subprocess_env() -> dict[str, str]:
    """Environment for isolated per-query workers (must be set before Python imports cuDF)."""
    env = os.environ.copy()
    env.setdefault("LIBCUDF_CUFILE_POLICY", "OFF")
    return env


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
        raise RuntimeError(f"No CSV tables under {dir_path}")
    return tables


def tables_snapshot(tables: dict[str, cudf.DataFrame]) -> dict[str, cudf.DataFrame]:
    return {name: df.copy(deep=True) for name, df in tables.items()}


def load_module_from_path(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "run_query"):
        raise AttributeError(f"{path} has no run_query(tables)")
    return mod


def load_module_from_source(source: str, *, filename: str = "<kernel_plan>") -> types.ModuleType:
    """Load generated plan source from a real temp file (Triton needs on-disk source)."""
    if not filename.endswith(".py"):
        filename = f"{filename}.py"
    tmpdir = tempfile.mkdtemp(prefix="dkb_kernel_plan_")
    path = Path(tmpdir) / Path(filename).name
    path.write_text(source, encoding="utf-8")
    linecache.checkcache(str(path))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "run_query"):
        raise AttributeError(f"{filename} has no run_query(tables)")
    return mod


def compose_prompt(
    *,
    framework: str,
    level: str,
    gpu: str,
    benchmark: str,
    scale_factor: float,
    reference_plan: str,
    sql: str,
    drop_data_prompt: bool = False,
    drop_gpu_prompt: bool = False,
) -> str:
    if framework not in SUPPORTED_FRAMEWORKS:
        raise ValueError(f"framework must be one of {SUPPORTED_FRAMEWORKS}")
    if level not in SUPPORTED_LEVELS:
        raise ValueError(f"level must be one of {SUPPORTED_LEVELS}")
    if gpu not in SUPPORTED_GPUS:
        raise ValueError(f"gpu must be one of {SUPPORTED_GPUS}")

    parts: list[str] = []
    prompt_files = [
        "base.md",
        f"levels/{level}.md",
        f"frameworks/{framework}.md",
    ]
    if not drop_gpu_prompt:
        prompt_files.append(f"gpus/{gpu}.md")
    for rel in prompt_files:
        parts.append((PROMPTS_DIR / rel).read_text(encoding="utf-8"))

    env_path = PROMPTS_DIR / "environment.md"
    if env_path.is_file():
        parts.append(env_path.read_text(encoding="utf-8"))

    if not drop_data_prompt:
        data_sf = PROMPTS_DIR / "data" / f"{benchmark}_{sf_tag(scale_factor)}.md"
        data_base = PROMPTS_DIR / "data" / f"{benchmark}.md"
        if data_sf.is_file():
            parts.append(data_sf.read_text(encoding="utf-8"))
        elif data_base.is_file():
            parts.append(data_base.read_text(encoding="utf-8"))

    prompt = "\n\n".join(parts)
    return (
        prompt.replace(REF_PLAN_PLACEHOLDER, reference_plan.rstrip())
        .replace(SQL_PLACEHOLDER, sql.rstrip())
    )


LLM_PROVIDERS = frozenset({"litellm", "rits"})
DEFAULT_LLM_PROVIDER = "litellm"


def normalize_llm_provider(provider: str) -> str:
    p = provider.strip().lower()
    if p not in LLM_PROVIDERS:
        raise ValueError(
            f"llm_provider must be one of {sorted(LLM_PROVIDERS)}, got {provider!r}"
        )
    return p


# RITS experiment models (keep in sync with playground/test_rits/test_rits.py CHOSEN_MODELS).
RITS_CHOSEN_MODEL_URLS: dict[str, str] = {
    "mistralai/Devstral-2-123B-Instruct-2512": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/devstral-2-123b-2512/v1",
    "moonshotai/Kimi-K2.5": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/moonshotai-kimi-k2-5/v1",
    "Qwen/Qwen3.5-397B-A17B-FP8": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/qwen3-5-397b-a17b-fp8/v1",
    "deepseek-ai/DeepSeek-V4-Flash": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/deepseek-v4-flash/v1",
    "MiniMaxAI/MiniMax-M2.5": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/minimax-m2-5/v1",
    "openai/gpt-oss-120b": "https://inference-3scale-apicast-production.apps.rits.fmaas.res.ibm.com/gpt-oss-120b/v1",
}


def rits_openai_base_url(model: str, *, rits_base_url: str | None = None) -> str:
    """OpenAI-compatible base URL for a RITS-hosted model (see playground/test_rits)."""
    if model in RITS_CHOSEN_MODEL_URLS:
        return RITS_CHOSEN_MODEL_URLS[model]
    base = (rits_base_url or os.getenv("RITS_BASE_URL") or "").rstrip("/")
    if not base:
        raise RuntimeError("RITS_BASE_URL is required when llm_provider=rits")
    suffix = model.rsplit("/", 2)[-1].lower().replace(".", "-")
    return f"{base}/{suffix}/v1"


def llm_client(provider: str = DEFAULT_LLM_PROVIDER, *, model: str | None = None) -> OpenAI:
    """OpenAI client for LiteLLM (default) or IBM RITS inference."""
    load_dotenv(ROOT / ".env")
    provider = normalize_llm_provider(provider)
    if provider == "rits":
        if not model:
            raise ValueError("model is required when llm_provider=rits")
        rits_key = os.getenv("RITS_API_KEY")
        if not rits_key:
            raise RuntimeError("RITS_API_KEY is required when llm_provider=rits")
        return OpenAI(
            api_key="unused",
            base_url=rits_openai_base_url(model),
            default_headers={"RITS_API_KEY": rits_key},
        )
    base_url = os.getenv("LITELLM_BASE_URL")
    return OpenAI(
        api_key=os.getenv("LITELLM_API_KEY"),
        base_url=f"{base_url}/v1" if base_url else None,
    )


def format_llm_conversation(messages: list[dict]) -> str:
    """Flatten role/content messages into one string (debug logs)."""
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "?")
        parts.append(f"[{role}]\n{m.get('content', '')}")
    return "\n\n".join(parts)


def rits_responses_messages(api_messages: list[dict]) -> list[dict]:
    """RITS Responses API: role + content only (no OpenAI ``type: message``)."""
    return [
        {"role": m["role"], "content": m["content"]}
        for m in api_messages
        if m.get("role") is not None and m.get("content") is not None
    ]


def llm_responses_input(provider: str, api_messages: list[dict]) -> str | list[dict]:
    """LiteLLM uses Responses items with ``type``; RITS uses ``role`` + ``content`` only."""
    if normalize_llm_provider(provider) == "rits":
        return rits_responses_messages(api_messages)
    return api_messages


def llm_responses_create(
    client: OpenAI,
    *,
    provider: str,
    model: str,
    api_messages: list[dict],
    **kwargs,
):
    return client.responses.create(
        model=model,
        input=llm_responses_input(provider, api_messages),
        **kwargs,
    )


def llm_responses_parse(
    client: OpenAI,
    *,
    provider: str,
    model: str,
    api_messages: list[dict],
    text_format,
    **kwargs,
):
    """Responses API structured output via Pydantic (``text_format=BaseModel``)."""
    return client.responses.parse(
        model=model,
        input=llm_responses_input(provider, api_messages),
        text_format=text_format,
        **kwargs,
    )


def llm_output(resp) -> str:
    out = getattr(resp, "output_text", None)
    if out is not None:
        return out
    return resp.output[-1].content[0].text


def llm_usage(resp) -> dict[str, int | None]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}
    return {
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def llm_hit_output_limit(resp, max_output_tokens: int | None) -> bool:
    if getattr(resp, "status", None) == "incomplete":
        details = getattr(resp, "incomplete_details", None)
        if details and getattr(details, "reason", None) == "max_output_tokens":
            return True
    out = llm_usage(resp).get("output_tokens")
    return out is not None and max_output_tokens is not None and out >= max_output_tokens


def parse_python_fence(text: str) -> str | None:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None
