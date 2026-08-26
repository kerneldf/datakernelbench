"""
Write minimal data-characteristics prompts for kernel-plan composition.

Loads benchmark CSVs with cuDF (same as torch_plans) and writes one Markdown file
under ``prompts/kernel_plans/data/``:

  <benchmark>.md              — table names (``include_row_counts=False``)
  <benchmark>_sf<tag>.md      — table names + row counts (``include_row_counts=True``)

Run from repo root::

    poetry run python utils/write_data_characteristics.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.utils import data_dir, load_tables

DEFAULT_BENCHMARK_DIR = Path("benchmarks")
DEFAULT_OUTPUT_DIR = Path("prompts/kernel_plans/data")


def _load_tables(dir_path: Path) -> dict:
    """Load benchmark CSVs with cuDF; fall back to pandas if no GPU."""
    try:
        return load_tables(dir_path)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}".lower()
        if "cuda" not in err and "cudaruntime" not in err:
            raise
        import pandas as pd

        if not dir_path.is_dir():
            raise FileNotFoundError(f"Data directory not found: {dir_path}") from exc
        tables: dict = {}
        for p in sorted(dir_path.glob("*.csv")):
            df = pd.read_csv(p)
            for col in df.columns:
                if col.endswith("date"):
                    df[col] = pd.to_datetime(df[col]).astype("datetime64[s]")
            tables[p.stem] = df
        if not tables:
            raise RuntimeError(f"No CSV tables found under {dir_path}") from exc
        return tables


def sf_tag(scale_factor: float) -> str:
    sf = float(scale_factor)
    if sf < 1:
        return f"sf{str(sf).replace('.', '_')}"
    if sf == int(sf):
        return f"sf{int(sf)}"
    return f"sf{str(sf).replace('.', '_')}"


def _sorted_table_names(tables: dict) -> list[str]:
    return sorted(tables.keys())


def _in_memory_bytes(tables: dict) -> int:
    total = 0
    for df in tables.values():
        total += int(df.memory_usage(deep=True).sum())
    return total


def _format_approx_size(num_bytes: int) -> str:
    gb = num_bytes / (1024**3)
    if gb >= 0.1:
        return f"~{gb:.1f} GB" if gb < 10 else f"~{gb:.0f} GB"
    mb = num_bytes / (1024**2)
    return f"~{mb:.0f} MB"


def _dtype_columns(tables: dict) -> dict[str, list[str]]:
    by_dtype: dict[str, list[str]] = defaultdict(list)
    for table in _sorted_table_names(tables):
        for col in tables[table].columns:
            dtype = str(tables[table][col].dtype)
            qualified = f"{table}.{col}"
            if qualified not in by_dtype[dtype]:
                by_dtype[dtype].append(qualified)
    return dict(sorted(by_dtype.items()))


def build_prompt_text(
    benchmark: str,
    tables: dict,
    scale_factor: float,
    *,
    include_row_counts: bool,
    add_dtype: bool,
) -> str:
    table_names = _sorted_table_names(tables)
    names = ", ".join(f"`{t}`" for t in table_names)
    parts = [
        "<DATA_CHARACTERISTICS>\n\n",
        f"**Benchmark:** `{benchmark}`  \n",
        f"**Table count:** {len(table_names)}  \n",
        f"**Tables:** {names}\n",
    ]
    if add_dtype:
        parts.append("\n### Column dtypes\n")
        for dtype, cols in _dtype_columns(tables).items():
            col_list = ", ".join(f"`{c}`" for c in cols)
            parts.append(f"- **{dtype}:** {col_list}\n")
    if include_row_counts:
        approx = _format_approx_size(_in_memory_bytes(tables))
        parts.append(
            f"\n**Scale factor:** {scale_factor}  \n"
            f"**Approx. in-memory size:** {approx} "
            f"(all tables as loaded for `run_query`; compare to GPU HBM)\n"
        )
        parts.append("\n### Row counts\n")
        parts.append("| table | rows |\n|-------|------|\n")
        total = 0
        for name in table_names:
            n = int(len(tables[name]))
            total += n
            parts.append(f"| `{name}` | {n:,} |\n")
        parts.append(f"| **total** | {total:,} |\n")
    parts.append("\n</DATA_CHARACTERISTICS>\n")
    return "".join(parts)


def write_data_characteristics_prompt(
    benchmark: str,
    scale_factor: float,
    *,
    include_row_counts: bool = True,
    add_dtype: bool = True,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    benchmark_root: str | Path = DEFAULT_BENCHMARK_DIR,
) -> Path:
    """
    Load benchmark CSVs and write one prompt file.

    ``include_row_counts=True``  → ``<benchmark>_sf<tag>.md`` with a row-count table.
    ``include_row_counts=False`` → ``<benchmark>.md`` (schema only; SF used only to load CSVs).
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tables = _load_tables(data_dir(benchmark, scale_factor, benchmark_root=benchmark_root))
    tag = sf_tag(scale_factor)
    filename = f"{benchmark}_{tag}.md" if include_row_counts else f"{benchmark}.md"
    path = out / filename
    path.write_text(
        build_prompt_text(
            benchmark,
            tables,
            scale_factor,
            include_row_counts=include_row_counts,
            add_dtype=add_dtype,
        ),
        encoding="utf-8",
    )
    return path


if __name__ == "__main__":

    path = write_data_characteristics_prompt("tpch", 0.01, include_row_counts=False)
    print(f"tpch schema-only: {path}")

    for sf in (1, 10, 20):
        path = write_data_characteristics_prompt("tpch", sf, include_row_counts=True)
        print(f"tpch sf={sf}: {path}")

    # path = write_data_characteristics_prompt("tpcds", 0.01, include_row_counts=False)
    # print(f"tpcds schema-only: {path}") 

    # for sf in (0.01, 0.1, 1):
    #     path = write_data_characteristics_prompt("tpcds", sf, include_row_counts=True)
    #     print(f"tpcds sf={sf}: {path}")

