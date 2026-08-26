"""
Load benchmark tables as cuDF (same as kernel_plans) and print GPU memory per scale factor.

Uses CUDA driver memory (``torch.cuda.mem_get_info``), not PyTorch's allocator — cuDF
data lives in RMM and does not show up in ``torch.cuda.memory_allocated()``.

Run from repo root::

    poetry run python playground/test_data/measure_table_memory.py
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from kernel_plans.utils import configure_cudf_io_env, data_path, load_tables, sf_tag

BENCHMARK = "tpch"
SCALE_FACTORS = [1, 10, 20]


def _format_bytes(num_bytes: int) -> str:
    gib = num_bytes / (1024**3)
    if gib >= 1:
        return f"{gib:.2f} GiB"
    return f"{num_bytes / (1024**2):.0f} MiB"


def _rmm_allocated_bytes() -> int | None:
    try:
        import rmm

        return int(rmm.mr.get_current_device_resource().get_allocated_bytes())
    except Exception:
        return None


def _device_mem_stats() -> dict[str, int | float]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to measure cuDF GPU memory.")
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    used = total - free
    stats: dict[str, int | float] = {
        "total": total,
        "used": used,
        "free": free,
        "used_pct": 100.0 * used / total,
    }
    rmm_bytes = _rmm_allocated_bytes()
    if rmm_bytes is not None:
        stats["rmm_allocated"] = rmm_bytes
        stats["rmm_allocated_pct"] = 100.0 * rmm_bytes / total
    return stats


def _cudf_estimated_bytes(tables: dict) -> int:
    return sum(int(df.memory_usage(deep=True).sum()) for df in tables.values())


def _print_mem(label: str, stats: dict[str, int | float]) -> None:
    line = (
        f"{label}: device used {_format_bytes(int(stats['used']))} "
        f"({stats['used_pct']:.1f}%), "
        f"free {_format_bytes(int(stats['free']))}, "
        f"total {_format_bytes(int(stats['total']))}"
    )
    if "rmm_allocated" in stats:
        line += (
            f"; RMM allocated {_format_bytes(int(stats['rmm_allocated']))} "
            f"({stats['rmm_allocated_pct']:.1f}%)"
        )
    print(line)


def _free_tables(tables: dict) -> None:
    for name in list(tables):
        del tables[name]
    tables.clear()
    gc.collect()
    try:
        import rmm

        rmm.reinitialize(pool_allocator=False)
    except Exception:
        pass
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def main() -> None:
    configure_cudf_io_env()
    empty = _device_mem_stats()
    _print_mem("baseline (before any load)", empty)

    for sf in SCALE_FACTORS:
        path = data_path(BENCHMARK, sf)
        tag = sf_tag(float(sf))
        print(f"\n--- {BENCHMARK} SF={sf} ({tag}) ---")
        print(f"data: {path}")

        tables = load_tables(path)
        rows = sum(len(df) for df in tables.values())
        est = _cudf_estimated_bytes(tables)
        stats = _device_mem_stats()
        delta = int(stats["used"]) - int(empty["used"])
        delta_pct = 100.0 * delta / int(stats["total"])

        print(f"tables: {len(tables)}, rows: {rows:,}")
        print(f"cuDF size estimate (column bytes): {_format_bytes(est)}")
        _print_mem("after load", stats)
        print(f"delta vs baseline: {_format_bytes(delta)} ({delta_pct:.1f}% of device)")

        _free_tables(tables)
        _print_mem("after free", _device_mem_stats())


if __name__ == "__main__":
    main()
