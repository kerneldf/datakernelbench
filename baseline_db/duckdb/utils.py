"""Shared helpers for DuckDB baseline benchmarking."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Iterator

import duckdb
import numpy as np

SUPPORTED_BENCHMARKS = ("tpch", "tpcds")
DUCKDB_BASELINE_MODEL = "duckdb"


def sf_tag(scale_factor: float) -> str:
    from kernel_plans.utils import sf_tag as _sf_tag

    return _sf_tag(scale_factor)


def cpu_model_slug(model_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    return slug or "unknown_cpu"


def _parse_lscpu() -> dict[str, str]:
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return {}
    fields: dict[str, str] = {}
    for line in out.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        fields[key.strip()] = val.strip()
    return fields


def _parse_meminfo_kb() -> dict[str, int]:
    fields: dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                token = rest.strip().split()[0]
                if token.isdigit():
                    fields[key.strip()] = int(token)
    except OSError:
        pass
    return fields


def _format_ram_bytes(num_bytes: int) -> str:
    gib = num_bytes / (1024**3)
    if gib >= 1:
        return f"{gib:.2f} GiB"
    mib = num_bytes / (1024**2)
    return f"{mib:.0f} MiB"


def detect_memory_info() -> dict:
    """Collect total and available RAM from ``/proc/meminfo``."""
    mem = _parse_meminfo_kb()
    total_kb = mem.get("MemTotal", 0)
    available_kb = mem.get("MemAvailable", mem.get("MemFree", 0))
    total_bytes = total_kb * 1024
    available_bytes = available_kb * 1024
    return {
        "total_bytes": total_bytes,
        "available_bytes": available_bytes,
        "total_ram": _format_ram_bytes(total_bytes) if total_bytes else "unknown",
        "available_ram": _format_ram_bytes(available_bytes) if available_bytes else "unknown",
    }


def detect_cpu_info() -> dict:
    """Collect CPU details for benchmark metadata and path naming."""
    lscpu = _parse_lscpu()
    model_name = lscpu.get("Model name", "")
    if not model_name:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    model_name = line.split(":", 1)[1].strip()
                    break

    logical_cpus = os.cpu_count()
    sockets = lscpu.get("Socket(s)")
    cores_per_socket = lscpu.get("Core(s) per socket")
    threads_per_core = lscpu.get("Thread(s) per core")
    numa_nodes = lscpu.get("NUMA node(s)")
    l3_cache = lscpu.get("L3 cache")
    max_mhz = lscpu.get("CPU max MHz") or lscpu.get("CPU(s) scaling MHz")

    return {
        "model_name": model_name or "unknown",
        "slug": cpu_model_slug(model_name or "unknown"),
        "logical_cpus": logical_cpus,
        "sockets": int(sockets) if sockets and sockets.isdigit() else sockets,
        "cores_per_socket": int(cores_per_socket) if cores_per_socket and cores_per_socket.isdigit() else cores_per_socket,
        "threads_per_core": int(threads_per_core) if threads_per_core and threads_per_core.isdigit() else threads_per_core,
        "numa_nodes": int(numa_nodes) if numa_nodes and numa_nodes.isdigit() else numa_nodes,
        "l3_cache": l3_cache,
        "max_mhz": max_mhz,
    }


def connect_benchmark(benchmark: str, scale_factor: float) -> duckdb.DuckDBPyConnection:
    if benchmark not in SUPPORTED_BENCHMARKS:
        raise ValueError(f"benchmark must be one of {SUPPORTED_BENCHMARKS}, got {benchmark!r}")

    con = duckdb.connect(database=":memory:")
    con.execute(f"INSTALL {benchmark}; LOAD {benchmark};")
    if benchmark == "tpch":
        con.execute(f"CALL dbgen(sf={scale_factor});")
    else:
        con.execute(f"CALL dsdgen(sf={scale_factor});")
    return con


def iter_benchmark_queries(
    con: duckdb.DuckDBPyConnection,
    benchmark: str,
) -> Iterator[tuple[str, str]]:
    """Yield ``(query_id, sql)`` pairs from DuckDB benchmark extensions."""
    if benchmark == "tpch":
        df = con.execute("FROM tpch_queries();").df()
        for _, row in df.iterrows():
            yield f"q{int(row['query_nr']):02d}", str(row["query"])
        return

    for i in range(1, 100):
        row = con.execute(
            f"SELECT query FROM tpcds_queries() WHERE query_nr = {i};"
        ).fetchone()
        if not row or row[0] is None:
            continue
        yield f"q{i:02d}", str(row[0])


def bench_query_times(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    *,
    warmup: int,
    runs: int,
) -> tuple[list[float], list[float]]:
    """Return ``(warmup_ms[], timed_run_ms[])`` for one SQL statement."""
    warmup_times: list[float] = []
    for _ in range(warmup):
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        warmup_times.append((time.perf_counter() - t0) * 1000.0)

    run_times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        run_times.append((time.perf_counter() - t0) * 1000.0)
    return warmup_times, run_times


def timing_stats_ms(run_times: list[float]) -> dict[str, float]:
    arr = np.asarray(run_times, dtype=np.float64)
    median = float(np.median(arr))
    min_v = float(arr.min())
    max_v = float(arr.max())
    range_v = max_v - min_v
    range_pct = (100.0 * range_v / median) if median > 0 else 0.0
    return {
        "median_ms": round(median, 3),
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std(ddof=0)), 3),
        "min_ms": round(min_v, 3),
        "max_ms": round(max_v, 3),
        "range_ms": round(range_v, 3),
        "range_pct": round(range_pct, 3),
    }


def query_timing_payload(
    *,
    query_id: str,
    warmup_times: list[float],
    run_times: list[float],
) -> dict:
    payload = {"id": query_id, **timing_stats_ms(run_times)}
    payload["warmup_ms"] = [round(t, 3) for t in warmup_times]
    payload["repeat_ms"] = [round(t, 3) for t in run_times]
    return payload


def mean_query_median_ms(queries: dict[str, dict]) -> float | None:
    """Mean of per-query ``median_ms`` values (run-level aggregate)."""
    medians = [q["median_ms"] for q in queries.values() if q.get("median_ms") is not None]
    if not medians:
        return None
    return round(float(np.mean(medians)), 3)


def duckdb_baseline_json_path(benchmark: str, scale_factor: float, cpu_slug: str) -> Path:
    from results.paths import duckdb_baseline_json

    return duckdb_baseline_json(benchmark, scale_factor, cpu_slug)


def write_benchmark_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
