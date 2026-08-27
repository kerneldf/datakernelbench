# Dask artifacts (preview)

**Links:** [Project page](https://kerneldf.github.io/datakernelbench/) · [Paper](https://arxiv.org/abs/2608.25061) · [Code](https://github.com/kerneldf/datakernelbench) · Data: [Hugging Face](https://huggingface.co/datasets/kerneldf/datakernelbench) · [Zenodo](https://zenodo.org/records/22103819)

TPC-H SF100 TorchPlans and GPT-5.5 kernels (`q01`–`q22`). Same query folders as [`artifacts/`](../artifacts/) (`sql/`, `torchplans/`, `kernels/`). Copied from the `dask` branch. **Not a release.** For a hands-on tutorial, see [`../artifacts/datakernelbench_tutorial.ipynb`](../artifacts/datakernelbench_tutorial.ipynb): it covers the main cuDF variant, where tables are loaded fully into one GPU's memory, unlike the Dask-cuDF variant here, which loads partitions on demand.

## Why this folder exists

The main benchmark ([`artifacts/`](../artifacts/)) loads full **cuDF** tables into one GPU. That fails when the dataset is larger than device memory.

These files are a **preview**: preliminary evidence that the same approach can extend to data larger than one GPU’s memory. They extend TorchPlan with **Dask-cuDF**: tables are split into partitions and loaded on demand. `run_query` uses `map_partitions`; each chunk runs `_process_partition` → `_query_core` on a GPU worker. The same layout runs on **one or more GPUs** (Dask schedules partitions onto workers). See [Dask cuDF](https://docs.rapids.ai/api/dask-cudf/stable/).

We may refine and scale this with more examples and release it later as a **separate project**.

## Disclaimer

The coding harness on this branch only works with **cuDF** tables in [`artifacts/`](../artifacts/). It does **not** run these files. Supporting dask-cuDF needs harness changes. 

The `.py` files can still be executed if you load tables with a dask-cuDF backend instead of a single cuDF DataFrame (often only the table-load path changes).

## TPC-H data (multi-GPU)

DuckDB `dbgen`. **Parquet is recommended** (task optimizer). CSV works too. Parquet stores different dtypes than CSV, so extract casts DATE → TIMESTAMP, DECIMAL → DOUBLE, and small ints → BIGINT. After load, columns ending in `date` must be `datetime64[s]`.

### Extract

```python
import duckdb
from pathlib import Path

out = Path("data/sf100")
out.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute("INSTALL tpch; LOAD tpch; CALL dbgen(sf=100);")

def parquet_sql(table: str) -> str:
    cols = con.execute(
        "SELECT column_name, data_type FROM duckdb_columns() "
        f"WHERE table_name = '{table}' ORDER BY column_index"
    ).fetchall()
    exprs = []
    for name, dtype in cols:
        if dtype == "DATE":
            exprs.append(f'CAST("{name}" AS TIMESTAMP) AS "{name}"')
        elif dtype.startswith("DECIMAL"):
            exprs.append(f'CAST("{name}" AS DOUBLE) AS "{name}"')
        elif dtype in ("TINYINT", "SMALLINT", "INTEGER"):
            exprs.append(f'CAST("{name}" AS BIGINT) AS "{name}"')
        else:
            exprs.append(f'"{name}"')
    return f"SELECT {', '.join(exprs)} FROM {table}"

fmt = "parquet"  # or "csv"
for (table,) in con.execute("SELECT table_name FROM duckdb_tables()").fetchall():
    dest = out / f"{table}.{fmt}"
    if fmt == "csv":
        con.execute(f"COPY {table} TO '{dest}' (FORMAT CSV, HEADER);")
    else:
        con.execute(f"COPY ({parquet_sql(table)}) TO '{dest}' (FORMAT PARQUET);")
```

### Load

```python
import dask
import dask.dataframe as dd
from dask_cuda import LocalCUDACluster
from distributed import Client
from pathlib import Path

dask.config.set({"dataframe.backend": "cudf"})
client = Client(LocalCUDACluster())  # one worker per visible GPU

def load_tpch(data_dir: Path, ext="parquet"):
    read = dd.read_csv if ext == "csv" else dd.read_parquet
    tables = {}
    for p in sorted(data_dir.glob(f"*.{ext}")):
        df = read(p)
        for col in df.columns:
            if col.endswith("date"):
                df[col] = df[col].astype("datetime64[s]")
        tables[p.stem] = df
    return tables

tables = load_tpch(Path("data/sf100"), ext="parquet")
```

### Run

From this folder (`torchplans/q06.py`).

```python
from importlib.util import module_from_spec, spec_from_file_location

def load_impl(path: str):
    """Import a query implementation (TorchPlan or kernel) from a file path."""
    name = path.replace("/", "_").replace("-", "_").removesuffix(".py")
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

q06 = load_impl("torchplans/q06.py")
print(q06.run_query(tables))
```

## Layout

| Path | Contents |
|------|----------|
| [`sql/`](sql/) | TPC-H SQL |
| [`torchplans/`](torchplans/) | Baseline TorchPlans (`dask_cudf` + `map_partitions`) |
| [`kernels/cuda-full/`](kernels/cuda-full/) | GPT-5.5 CUDA, full pipeline |
| [`kernels/cuda-core/`](kernels/cuda-core/) | GPT-5.5 CUDA, `_query_core` only |
| [`kernels/triton-full/`](kernels/triton-full/) | GPT-5.5 Triton, full pipeline |
| [`kernels/triton-core/`](kernels/triton-core/) | GPT-5.5 Triton, `_query_core` only |

## Citation

If you use DataKernelBench, please cite:

```bibtex
@misc{datakernelbench,
      title={DataKernelBench: Can LLMs Optimize Database Queries on GPUs?}, 
      author={Gokul Karthik Kumar and Yotam Perlitz and Corey Lammie and Andrea Giovannini and Katja Hose},
      year={2026},
      eprint={2608.25061},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2608.25061}, 
}
```
