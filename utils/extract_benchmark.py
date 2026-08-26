"""
Generate benchmark data and artifacts via DuckDB (tpch / tpcds extensions).

Run from repo root::

    poetry run python utils/extract_benchmark.py
    poetry run python utils/extract_benchmark.py scale_factor=0.01 benchmarks=[tpch]
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import hydra
from omegaconf import DictConfig, OmegaConf

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _sf_tag(scale_factor: float) -> str:
    sf = float(scale_factor)
    if sf < 1:
        return f"sf{str(sf).replace('.', '_')}"
    if sf == int(sf):
        return f"sf{int(sf)}"
    return f"sf{str(sf).replace('.', '_')}"


def extract_benchmark(
    benchmark_type: str = "tpch",
    scale_factor: float = 0.01,
    output_base_dir: str | Path = "benchmarks",
) -> None:
    """
    Generate data, export CSV files, SQL queries, logical plans (EXPLAIN JSON),
    and per-table metadata (SUMMARIZE, PRAGMA storage_info).

    Layout (four top-level dirs per benchmark; json_plans and metadata are per scale factor):

      .../ data / sf<x> / <table>.csv
      .../ meta_data / sf<x> / summarize|storage_info / <table>.csv
      .../ sql_queries / qXX.sql
      .../ json_plans / sf<x> / qXX.json
    """
    tag = _sf_tag(scale_factor)
    output_base = Path(output_base_dir)
    benchmark_dir = output_base / benchmark_type
    data_dir = benchmark_dir / "data" / tag
    meta_dir = benchmark_dir / "meta_data" / tag
    query_dir = benchmark_dir / "sql_queries"
    plan_dir = benchmark_dir / "json_plans" / tag
    sql_result_dir = benchmark_dir / "sql_query_results" / tag

    for d in (data_dir, meta_dir, query_dir, plan_dir, sql_result_dir):
        d.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    con.execute(f"INSTALL {benchmark_type}; LOAD {benchmark_type};")

    def run_to_csv(sql: str, path: Path) -> None:
        con.execute(sql).df().to_csv(path, index=False)

    def explain_json(query_sql: str) -> str:
        rows = con.execute(f"EXPLAIN (FORMAT JSON) {query_sql}").fetchall()
        if not rows:
            raise ValueError("No EXPLAIN output returned.")
        if len(rows) == 1 and len(rows[0]) >= 1:
            return rows[0][-1]
        return "\n".join(str(row[-1]) for row in rows if row)

    def execute_query_df(query_sql: str):
        return con.execute(query_sql).df()

    def save_query_artifacts(q_num: int, q_sql: str) -> None:
        stem = f"q{q_num:02d}"
        sql_path = query_dir / f"{stem}.sql"
        plan_path = plan_dir / f"{stem}.json"
        sql_result_path = sql_result_dir / f"{stem}.csv"

        sql_path.write_text(q_sql, encoding="utf-8")

        try:
            execute_query_df(q_sql).to_csv(sql_result_path, index=False)
        except Exception as e:
            raise RuntimeError(
                f"[{benchmark_type}:{tag}:{stem}] SQL execute failed: {e}"
            ) from e

        try:
            plan_json = explain_json(q_sql)
        except Exception as e:
            raise RuntimeError(
                f"[{benchmark_type}:{tag}:{stem}] EXPLAIN JSON (plan build) failed: {e}"
            ) from e

        plan_path.write_text(plan_json, encoding="utf-8")

    def export_table_metadata(table: str) -> None:
        for sub, sql in (
            ("summarize", f"SUMMARIZE {table}"),
            ("storage_info", f"PRAGMA storage_info('{table}')"),
        ):
            out = meta_dir / sub
            out.mkdir(parents=True, exist_ok=True)
            run_to_csv(sql, out / f"{table}.csv")

    print(f"--- Generating {benchmark_type.upper()} (SF={scale_factor}) ---")
    if benchmark_type == "tpch":
        con.execute(f"CALL dbgen(sf={scale_factor});")
    else:
        con.execute(f"CALL dsdgen(sf={scale_factor});")

    tables = con.execute("SELECT table_name FROM duckdb_tables();").df()["table_name"].tolist()
    for table in tables:
        csv_path = data_dir / f"{table}.csv"
        con.execute(f"COPY {table} TO '{csv_path}' (FORMAT CSV, HEADER);")
        print(f"Exported Table: {table}")
        export_table_metadata(table)

    print(f"--- Exporting {benchmark_type.upper()} sql_queries + json_plans + results ---")
    if benchmark_type == "tpch":
        for _, row in con.execute("FROM tpch_queries();").df().iterrows():
            save_query_artifacts(int(row["query_nr"]), row["query"])
    else:
        for i in range(1, 100):
            try:
                row = con.execute(
                    f"SELECT query FROM tpcds_queries() WHERE query_nr = {i};"
                ).fetchone()
                if not row or row[0] is None:
                    continue
                save_query_artifacts(i, row[0])
            except Exception as e:
                raise RuntimeError(
                    f"[{benchmark_type}:{tag}:q{i:02d}] Failed to read query text: {e}"
                ) from e

    print(
        f"\nDone! data: {data_dir}  meta_data: {meta_dir}  "
        f"sql_queries: {query_dir}  json_plans: {plan_dir}  "
        f"sql_query_results: {sql_result_dir}"
    )


@hydra.main(version_base=None, config_path="conf", config_name="extract_benchmark")
def main(cfg: DictConfig) -> None:
    output_base = Path(cfg.output_base_dir)
    if not output_base.is_absolute():
        output_base = _ROOT / output_base
    benchmarks = OmegaConf.to_container(cfg.benchmarks, resolve=True)
    if isinstance(benchmarks, str):
        benchmarks = [benchmarks]
    for benchmark_type in benchmarks:
        extract_benchmark(
            benchmark_type=str(benchmark_type),
            scale_factor=float(cfg.scale_factor),
            output_base_dir=output_base,
        )


if __name__ == "__main__":
    main()
