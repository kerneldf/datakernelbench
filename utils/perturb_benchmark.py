"""
Create reproducible perturbed variants of previously extracted benchmark data.

Reads   benchmarks/<bench>/data/sf<x>/*.csv  and  benchmarks/<bench>/sql_queries/qXX.sql
Writes  benchmarks/<bench>/{data,meta_data,json_plans,sql_query_results}/sf<x>_s<seed>/

Perturbations (only "safe" columns, keys are never touched; ground-truth query
results are recomputed on the perturbed tables):

- DECIMAL/DOUBLE columns: multiplicative jitter of +-NUMERIC_JITTER.
- DATE columns: uniform shift of +-DATE_JITTER_DAYS days.
- Low-cardinality VARCHAR (categorical) columns: with probability
  CATEGORICAL_FLIP_PROB a value is replaced by another value drawn from the
  column's existing domain (the set of distinct values never changes, so
  query literals like l_returnflag = 'R' stay meaningful).

Run from repo root::

    poetry run python utils/perturb_benchmark.py
    poetry run python utils/perturb_benchmark.py scale_factor=1 seeds=[1,2,3]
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

NUMERIC_JITTER = 0.3
DATE_JITTER_DAYS = 30
CATEGORICAL_FLIP_PROB = 0.3
CATEGORICAL_MAX_DISTINCT = 250
_KEY_SUFFIXES = ("key", "_sk", "_id")
_SKIP_NAME_PARTS = ("name", "address", "phone", "comment")


def _sf_tag(scale_factor: float) -> str:
    sf = float(scale_factor)
    if sf < 1:
        return f"sf{str(sf).replace('.', '_')}"
    if sf == int(sf):
        return f"sf{int(sf)}"
    return f"sf{str(sf).replace('.', '_')}"


def _perturb_table(con: duckdb.DuckDBPyConnection, table: str) -> None:
    cols = con.execute(f"PRAGMA table_info('{table}')").fetchall()
    for _, name, dtype, *_ in cols:
        lname = name.lower()
        if lname.endswith(_KEY_SUFFIXES) or any(p in lname for p in _SKIP_NAME_PARTS):
            continue
        t = dtype.upper()
        if t.startswith("DECIMAL") or t in ("DOUBLE", "FLOAT", "REAL"):
            j = NUMERIC_JITTER
            con.execute(
                f"UPDATE {table} SET {name} = "
                f"round({name} * (1 - {j} + 2 * {j} * random()), 2)"
            )
            print(f"  {table}.{name}: numeric jitter +-{j:.0%}")
        elif t == "DATE":
            d = DATE_JITTER_DAYS
            con.execute(
                f"UPDATE {table} SET {name} = "
                f"{name} + (CAST(floor(random() * {2 * d + 1}) AS INT) - {d})"
            )
            print(f"  {table}.{name}: date shift +-{d} days")
        elif t == "VARCHAR":
            vals = [
                r[0]
                for r in con.execute(
                    f"SELECT DISTINCT {name} FROM {table} "
                    f"WHERE {name} IS NOT NULL ORDER BY {name}"
                ).fetchall()
            ]
            if not 1 < len(vals) <= CATEGORICAL_MAX_DISTINCT:
                continue
            lit = "[" + ", ".join("'" + v.replace("'", "''") + "'" for v in vals) + "]"
            con.execute(
                f"UPDATE {table} SET {name} = CASE "
                f"WHEN random() < {CATEGORICAL_FLIP_PROB} THEN "
                f"{lit}[1 + CAST(floor(random() * {len(vals)}) AS INT)] "
                f"ELSE {name} END"
            )
            print(
                f"  {table}.{name}: categorical resample "
                f"p={CATEGORICAL_FLIP_PROB} (domain={len(vals)})"
            )


def perturb_benchmark(
    benchmark_type: str,
    scale_factor: float,
    seed: int,
    output_base_dir: str | Path,
) -> None:
    tag = _sf_tag(scale_factor)
    out_tag = f"{tag}_s{seed}"
    benchmark_dir = Path(output_base_dir) / benchmark_type
    src_data_dir = benchmark_dir / "data" / tag
    query_dir = benchmark_dir / "sql_queries"
    data_dir = benchmark_dir / "data" / out_tag
    meta_dir = benchmark_dir / "meta_data" / out_tag
    plan_dir = benchmark_dir / "json_plans" / out_tag
    sql_result_dir = benchmark_dir / "sql_query_results" / out_tag

    src_csvs = sorted(src_data_dir.glob("*.csv"))
    if not src_csvs:
        raise FileNotFoundError(
            f"No source data in {src_data_dir}; run extract_benchmark.py first."
        )
    for d in (data_dir, meta_dir, plan_dir, sql_result_dir):
        d.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    # threads=1 + setseed makes per-row random() fully reproducible.
    con.execute("SET threads = 1;")
    for csv in src_csvs:
        con.execute(
            f"CREATE TABLE {csv.stem} AS FROM read_csv('{csv}', header = true);"
        )
    con.execute(f"SELECT setseed({(seed % 100000) / 100000});")

    print(f"--- Perturbing {benchmark_type.upper()} {tag} -> {out_tag} ---")
    for csv in src_csvs:
        _perturb_table(con, csv.stem)

    for csv in src_csvs:
        table = csv.stem
        con.execute(f"COPY {table} TO '{data_dir / f'{table}.csv'}' (FORMAT CSV, HEADER);")
        for sub, sql in (
            ("summarize", f"SUMMARIZE {table}"),
            ("storage_info", f"PRAGMA storage_info('{table}')"),
        ):
            out = meta_dir / sub
            out.mkdir(parents=True, exist_ok=True)
            con.execute(sql).df().to_csv(out / f"{table}.csv", index=False)
        print(f"Exported Table: {table}")

    print(f"--- Re-running sql_queries for {out_tag} (results + json_plans) ---")
    for sql_path in sorted(query_dir.glob("q*.sql")):
        stem = sql_path.stem
        q_sql = sql_path.read_text(encoding="utf-8")
        try:
            con.execute(q_sql).df().to_csv(sql_result_dir / f"{stem}.csv", index=False)
        except Exception as e:
            raise RuntimeError(
                f"[{benchmark_type}:{out_tag}:{stem}] SQL execute failed: {e}"
            ) from e
        rows = con.execute(f"EXPLAIN (FORMAT JSON) {q_sql}").fetchall()
        plan_json = (
            rows[0][-1]
            if len(rows) == 1
            else "\n".join(str(row[-1]) for row in rows if row)
        )
        (plan_dir / f"{stem}.json").write_text(plan_json, encoding="utf-8")

    print(
        f"\nDone! data: {data_dir}  meta_data: {meta_dir}  "
        f"json_plans: {plan_dir}  sql_query_results: {sql_result_dir}"
    )


@hydra.main(version_base=None, config_path="conf", config_name="perturb_benchmark")
def main(cfg: DictConfig) -> None:
    output_base = Path(cfg.output_base_dir)
    if not output_base.is_absolute():
        output_base = _ROOT / output_base
    benchmarks = OmegaConf.to_container(cfg.benchmarks, resolve=True)
    if isinstance(benchmarks, str):
        benchmarks = [benchmarks]
    seeds = OmegaConf.to_container(cfg.seeds, resolve=True)
    if isinstance(seeds, int):
        seeds = [seeds]
    for benchmark_type in benchmarks:
        for seed in seeds:
            perturb_benchmark(
                benchmark_type=str(benchmark_type),
                scale_factor=float(cfg.scale_factor),
                seed=int(seed),
                output_base_dir=output_base,
            )


if __name__ == "__main__":
    main()
