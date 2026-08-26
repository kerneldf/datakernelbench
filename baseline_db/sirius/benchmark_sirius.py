"""
Benchmark TPC-H queries in Sirius legacy gpu_processing mode.

One Hydra run = one benchmark + scale factor on the current GPU host.

Writes a single JSON artifact:

  logs/baseline_db/<benchmark>/<sf>/<gpu>/benchmark_sirius.json

Requires a pre-built Sirius duckdb and a populated DuckDB database file
(``INSTALL tpch; LOAD tpch; CALL dbgen(sf=...);``).

Run from repo root::

    poetry run python baseline_db/sirius/benchmark_sirius.py
    poetry run python baseline_db/sirius/benchmark_sirius.py scale_factor=10 limit=3
"""

from __future__ import annotations

import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline_db.sirius.utils import (  # noqa: E402
    SIRIUS_BASELINE_MODEL,
    SUPPORTED_BENCHMARKS,
    SiriusDuckdbSession,
    bench_query_times,
    default_database_path,
    default_duckdb_bin,
    default_sirius_root,
    detect_cpu_info,
    detect_memory_info,
    iter_benchmark_queries,
    mean_query_median_ms,
    query_timing_payload,
    resolve_gpu,
    sirius_baseline_json_path,
    sf_tag,
    write_benchmark_json,
)


def _resolve_path(value: str | None, *, default: Path) -> Path:
    if value is None or str(value).strip() == "":
        return default
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = _ROOT / path
    return path.resolve()


def _build_run_payload(
    *,
    cfg: DictConfig,
    cpu: dict,
    memory: dict,
    gpu: str,
    sirius_root: Path,
    duckdb_bin: Path,
    database_path: Path,
    queries: dict[str, dict],
    failures: list[str],
) -> dict:
    return {
        "benchmark": str(cfg.benchmark),
        "scale_factor": float(cfg.scale_factor),
        "cpu_model": cpu["model_name"],
        "cpu_slug": cpu["slug"],
        "cpu": cpu,
        "memory": memory,
        "gpu": gpu,
        "model": SIRIUS_BASELINE_MODEL,
        "framework": "sirius",
        "level": "gpu_processing",
        "run_kind": "baseline",
        "warmup": int(cfg.warmup),
        "runs": int(cfg.runs),
        "limit": cfg.limit,
        "gpu_cache_size": str(cfg.gpu_cache_size),
        "gpu_processing_size": str(cfg.gpu_processing_size),
        "pinned_memory_size": str(cfg.pinned_memory_size or cfg.gpu_processing_size),
        "sirius_root": str(sirius_root),
        "duckdb_bin": str(duckdb_bin),
        "database_path": str(database_path),
        "allow_unsigned": bool(cfg.allow_unsigned),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "failures": failures,
        "mean_time_ms": mean_query_median_ms(queries),
        "queries": queries,
    }


def benchmark_sirius(
    *,
    benchmark: str,
    scale_factor: float,
    gpu: str | None,
    warmup: int,
    runs: int,
    limit: int | None = None,
    sirius_root: Path | None = None,
    duckdb_bin: Path | None = None,
    database_path: Path | None = None,
    gpu_cache_size: str = "30 GB",
    gpu_processing_size: str = "40 GB",
    pinned_memory_size: str | None = None,
    allow_unsigned: bool = True,
    run_config: DictConfig | None = None,
) -> int:
    if benchmark not in SUPPORTED_BENCHMARKS:
        raise ValueError(f"benchmark must be one of {SUPPORTED_BENCHMARKS}, got {benchmark!r}")

    resolved_gpu = resolve_gpu(gpu)
    root = sirius_root or default_sirius_root()
    bin_path = duckdb_bin or default_duckdb_bin(root)
    db_path = database_path or default_database_path(root, scale_factor)

    cpu = detect_cpu_info()
    memory = detect_memory_info()
    out_path = sirius_baseline_json_path(benchmark, scale_factor, resolved_gpu)
    if out_path.is_file():
        out_path.unlink()

    query_items = list(iter_benchmark_queries(benchmark))
    if limit is not None:
        query_items = query_items[: int(limit)]
    if not query_items:
        tqdm.write(f"No queries found for benchmark={benchmark!r}")
        return 1

    tqdm.write(
        f"benchmarking {benchmark.upper()} SF={scale_factor} in Sirius gpu_processing "
        f"(gpu={resolved_gpu}, cache={gpu_cache_size}, processing={gpu_processing_size}, "
        f"warmup={warmup}, runs={runs})"
    )
    tqdm.write(f"  duckdb: {bin_path}")
    tqdm.write(f"  database: {db_path}")

    queries: dict[str, dict] = {}
    failures: list[str] = []

    desc = f"sirius {benchmark}/{sf_tag(scale_factor)}/{resolved_gpu}"
    with SiriusDuckdbSession(
        duckdb_bin=bin_path,
        database_path=db_path,
        gpu_cache_size=gpu_cache_size,
        gpu_processing_size=gpu_processing_size,
        pinned_memory_size=pinned_memory_size,
        allow_unsigned=allow_unsigned,
        sirius_root=root,
    ) as session:
        for query_id, sql in tqdm(query_items, desc=desc):
            try:
                warmup_times, run_times = bench_query_times(
                    session, sql, warmup=warmup, runs=runs
                )
                queries[query_id] = query_timing_payload(
                    query_id=query_id,
                    warmup_times=warmup_times,
                    run_times=run_times,
                )
            except Exception as exc:
                msg = f"{query_id}: {exc}"
                failures.append(msg)
                tqdm.write(f"  fail {msg}")
                tqdm.write(traceback.format_exc())

    cfg = run_config or OmegaConf.create(
        {
            "benchmark": benchmark,
            "scale_factor": scale_factor,
            "warmup": warmup,
            "runs": runs,
            "limit": limit,
            "gpu_cache_size": gpu_cache_size,
            "gpu_processing_size": gpu_processing_size,
            "pinned_memory_size": pinned_memory_size,
            "allow_unsigned": allow_unsigned,
        }
    )
    payload = _build_run_payload(
        cfg=cfg,
        cpu=cpu,
        memory=memory,
        gpu=resolved_gpu,
        sirius_root=root,
        duckdb_bin=bin_path,
        database_path=db_path,
        queries=queries,
        failures=failures,
    )
    write_benchmark_json(out_path, payload)

    mean_ms = payload.get("mean_time_ms")
    tqdm.write(f"wrote {len(queries)} queries → {out_path}")
    if mean_ms is not None:
        tqdm.write(f"mean_time_ms (mean of query medians): {mean_ms}")
    if failures:
        tqdm.write(f"{len(failures)} query failure(s)")
    return 0 if not failures else 1


@hydra.main(version_base=None, config_path="conf", config_name="benchmark_sirius")
def main(cfg: DictConfig) -> None:
    benchmark = str(cfg.benchmark).lower()
    if benchmark not in SUPPORTED_BENCHMARKS:
        raise ValueError(f"benchmark must be one of {SUPPORTED_BENCHMARKS}, got {benchmark!r}")

    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    root = _resolve_path(cfg.sirius_root, default=default_sirius_root())
    bin_path = _resolve_path(cfg.duckdb_bin, default=default_duckdb_bin(root))
    db_path = _resolve_path(
        cfg.database_path,
        default=default_database_path(root, float(cfg.scale_factor)),
    )

    raise SystemExit(
        benchmark_sirius(
            benchmark=benchmark,
            scale_factor=float(cfg.scale_factor),
            gpu=cfg.gpu,
            warmup=int(cfg.warmup),
            runs=int(cfg.runs),
            limit=cfg.limit,
            sirius_root=root,
            duckdb_bin=bin_path,
            database_path=db_path,
            gpu_cache_size=str(cfg.gpu_cache_size),
            gpu_processing_size=str(cfg.gpu_processing_size),
            pinned_memory_size=(
                None if cfg.pinned_memory_size in (None, "") else str(cfg.pinned_memory_size)
            ),
            allow_unsigned=bool(cfg.allow_unsigned),
            run_config=cfg,
        )
    )


if __name__ == "__main__":
    main()
