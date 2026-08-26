"""Shared helpers for Sirius (gpu_processing) baseline benchmarking."""

from __future__ import annotations

import json
import os
import subprocess
import time
from itertools import count
from pathlib import Path
from typing import Iterator

from baseline_db.duckdb.utils import (
    detect_cpu_info,
    detect_memory_info,
    mean_query_median_ms,
    query_timing_payload,
    sf_tag,
    write_benchmark_json,
)
from kernel_plans.utils import resolve_gpu

SUPPORTED_BENCHMARKS = ("tpch",)
SIRIUS_BASELINE_MODEL = "sirius"
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def default_sirius_root() -> Path:
    env = os.environ.get("SIRIUS_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    raise FileNotFoundError(
        "Sirius root not configured. Clone Sirius outside this repo and set:\n"
        "  export SIRIUS_ROOT=/path/to/sirius\n"
        "or pass sirius_root=/path/to/sirius to benchmark_sirius.py"
    )


def default_duckdb_bin(sirius_root: Path) -> Path:
    for rel in ("build/legacy-release/duckdb", "build/release/duckdb"):
        candidate = sirius_root / rel
        if candidate.is_file():
            return candidate
    return sirius_root / "build/legacy-release/duckdb"


def default_database_path(sirius_root: Path, scale_factor: float) -> Path:
    sf = sf_tag(scale_factor)
    for candidate in (
        sirius_root / f"tpch_{sf}.duckdb",
        sirius_root / "test_datasets" / f"tpch_{sf}.duckdb",
    ):
        if candidate.is_file():
            return candidate
    return sirius_root / f"tpch_{sf}.duckdb"


def iter_benchmark_queries(benchmark: str) -> Iterator[tuple[str, str]]:
    """Yield ``(query_id, sql)`` from ``benchmarks/<benchmark>/sql_queries/``."""
    if benchmark not in SUPPORTED_BENCHMARKS:
        raise ValueError(f"benchmark must be one of {SUPPORTED_BENCHMARKS}, got {benchmark!r}")

    sql_dir = _REPO_ROOT / "benchmarks" / benchmark / "sql_queries"
    if not sql_dir.is_dir():
        raise FileNotFoundError(f"SQL directory not found: {sql_dir}")

    for path in sorted(sql_dir.glob("q*.sql")):
        yield path.stem, path.read_text(encoding="utf-8")


def wrap_gpu_processing(sql: str) -> str:
    body = sql.strip().rstrip(";").replace("\\", "\\\\").replace('"', '\\"')
    return f'CALL gpu_processing("{body}");'


def sirius_subprocess_env(sirius_root: Path) -> dict[str, str]:
    """Runtime env for Sirius-built duckdb (Pixi-linked shared libs + SIRIUS_DISABLE)."""
    env = os.environ.copy()
    env["SIRIUS_DISABLE"] = "1"
    pixi_lib = sirius_root / ".pixi" / "envs" / "default" / "lib"
    if pixi_lib.is_dir():
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{pixi_lib}:{prev}" if prev else str(pixi_lib)
    return env


def sirius_root_from_duckdb_bin(duckdb_bin: Path) -> Path:
    # .../build/release/duckdb -> repo root
    return duckdb_bin.resolve().parents[2]


def sirius_baseline_json_path(benchmark: str, scale_factor: float, gpu: str) -> Path:
    from results.paths import sirius_baseline_json

    return sirius_baseline_json(benchmark, scale_factor, gpu)


class SiriusDuckdbSession:
    """One long-lived Sirius DuckDB process (gpu_buffer_init state persists on GPU)."""

    def __init__(
        self,
        *,
        duckdb_bin: Path,
        database_path: Path,
        gpu_cache_size: str,
        gpu_processing_size: str,
        pinned_memory_size: str | None,
        allow_unsigned: bool = True,
        sirius_root: Path | None = None,
    ) -> None:
        if not duckdb_bin.is_file():
            raise FileNotFoundError(f"Sirius duckdb binary not found: {duckdb_bin}")
        if not database_path.is_file():
            raise FileNotFoundError(
                f"Database not found: {database_path}\n"
                "Create it with:\n"
                f"  SIRIUS_DISABLE=1 {duckdb_bin} -unsigned {database_path} "
                f'-c "INSTALL tpch; LOAD tpch; CALL dbgen(sf=...);"'
            )

        env = sirius_subprocess_env(
            sirius_root if sirius_root is not None else sirius_root_from_duckdb_bin(duckdb_bin)
        )
        args = [str(duckdb_bin)]
        if allow_unsigned:
            args.append("-unsigned")
        args.append(str(database_path))

        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("failed to open pipes to Sirius duckdb process")

        self._marker_seq = count(1)
        pinned = pinned_memory_size or gpu_processing_size
        init_sql = (
            f"CALL gpu_buffer_init('{gpu_cache_size}', '{gpu_processing_size}', "
            f"pinned_memory_size = '{pinned}');"
        )
        self._run(init_sql)

    def _run(self, sql: str) -> str:
        marker = f"__sirius_marker_{next(self._marker_seq)}__"
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None

        self._proc.stdin.write(sql + "\n")
        self._proc.stdin.write(f"SELECT '{marker}' AS __sirius_marker__;\n")
        self._proc.stdin.flush()

        chunks: list[str] = []
        while True:
            line = self._proc.stdout.readline()
            if line == "":
                raise RuntimeError("Sirius duckdb process exited unexpectedly")
            chunks.append(line)
            if marker in line:
                break

        output = "".join(chunks)
        lowered = output.lower()
        if " error:" in lowered or lowered.startswith("error:"):
            raise RuntimeError(output.strip())
        return output

    def execute_gpu_query(self, sql: str) -> None:
        self._run(wrap_gpu_processing(sql))

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        rc = self._proc.wait(timeout=120)
        if rc != 0:
            raise RuntimeError(f"Sirius duckdb exited with code {rc}")

    def __enter__(self) -> SiriusDuckdbSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def bench_query_times(
    session: SiriusDuckdbSession,
    sql: str,
    *,
    warmup: int,
    runs: int,
) -> tuple[list[float], list[float]]:
    warmup_times: list[float] = []
    for _ in range(warmup):
        t0 = time.perf_counter()
        session.execute_gpu_query(sql)
        warmup_times.append((time.perf_counter() - t0) * 1000.0)

    run_times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.execute_gpu_query(sql)
        run_times.append((time.perf_counter() - t0) * 1000.0)
    return warmup_times, run_times


__all__ = [
    "SIRIUS_BASELINE_MODEL",
    "SUPPORTED_BENCHMARKS",
    "SiriusDuckdbSession",
    "bench_query_times",
    "default_database_path",
    "default_duckdb_bin",
    "default_sirius_root",
    "detect_cpu_info",
    "detect_memory_info",
    "iter_benchmark_queries",
    "mean_query_median_ms",
    "query_timing_payload",
    "resolve_gpu",
    "sirius_baseline_json_path",
    "write_benchmark_json",
]
