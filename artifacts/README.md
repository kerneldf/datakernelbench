---
pretty_name: DataKernelBench
license: apache-2.0
task_categories:
  - text-generation
tags:
  - sql
  - cuda
  - triton
  - tpc-h
  - gpu
homepage: https://kerneldf.github.io/datakernelbench
configs:
  - config_name: default
    data_files:
      - split: test
        path: metadata.jsonl
---

# DataKernelBench

**Can LLMs optimize database queries on GPUs?**

DataKernelBench evaluates LLMs on a **novel task**: optimizing analytical database queries as GPU kernels. It first represents each SQL query as a validated PyTorch program called a **TorchPlan**. It then evaluates LLMs by asking them to optimize either the tensor-intensive core (`core`) or the full query implementation (`full`) using CUDA or Triton, with execution-guided repair. The benchmark covers all 22 TPC-H queries.

On TPC-H SF10 using one NVIDIA H100, the strongest configuration—GPT-5.5 with CUDA at the full-query level—achieves **2.11× overall speedup over compiled TorchPlan with a 100% pass rate**. The paper evaluates ten proprietary and open-weight models and analyzes how model strength, backend, optimization scope, and prompt context affect correctness and performance.

**Links:** [Project page](https://kerneldf.github.io/datakernelbench/) · [Paper](https://arxiv.org/abs/2608.25061) · [Code](https://github.com/kerneldf/datakernelbench) · Data: [Hugging Face](https://huggingface.co/datasets/kerneldf/datakernelbench) · [Zenodo](https://zenodo.org/records/22103819)

TPC-H SF10 (H100). Query files are `q01`–`q22`. This archive is the SQL, TorchPlans, and GPT-5.5 kernels.

`metadata.jsonl` is an index of **paths** only. `load_dataset` does not inline the source files.

**New here?** [`datakernelbench_tutorial.ipynb`](datakernelbench_tutorial.ipynb) is a self-contained, tested walkthrough (runs on Colab): check the GPU, generate TPC-H data, load cuDF tables, then run and time the TorchPlan baseline and the LLM-generated Triton/CUDA kernels on Q6. The snippets below are the same code.

```python
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import hf_hub_download

ds = load_dataset("kerneldf/datakernelbench")["test"]
row = ds[0]                    # q01
row["cuda_full"]               # "kernels/cuda-full/q01.py"

src = Path(hf_hub_download(
    "kerneldf/datakernelbench",
    filename=row["cuda_full"],
    repo_type="dataset",
)).read_text()
```

## TPC-H data

DuckDB `dbgen` (same as `utils/extract_benchmark.py`). **CSV is recommended.** After load, columns ending in `date` must be `datetime64[s]`. For the Parquet variant (different on-disk dtypes; used at SF100), see [`artifacts-dask/`](https://github.com/kerneldf/datakernelbench/tree/main/artifacts-dask).

### Extract

```python
import duckdb
from pathlib import Path

SF = 10  # scale factor used in the paper; 1 for a quick run
DATA_DIR = Path("data") / f"sf{SF}"
DATA_DIR.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute(f"INSTALL tpch; LOAD tpch; CALL dbgen(sf={SF});")
for (table,) in con.execute("SELECT table_name FROM duckdb_tables()").fetchall():
    con.execute(f"COPY {table} TO '{DATA_DIR / (table + '.csv')}' (FORMAT CSV, HEADER);")
con.close()
```

### Load

```python
import cudf
from pathlib import Path

def load_tpch(data_dir: Path) -> dict[str, cudf.DataFrame]:
    """Read the TPC-H CSVs into GPU dataframes; date columns become datetime64[s]."""
    tables = {}
    for p in sorted(data_dir.glob("*.csv")):
        df = cudf.read_csv(p)
        for col in df.columns:
            if col.endswith("date"):
                df[col] = df[col].astype("datetime64[s]")
        tables[p.stem] = df
    return tables

tables = load_tpch(Path("data/sf10"))
```

### Run

From this folder (`torchplans/q06.py`). Use `kernels/cuda-full/q06.py` for the featured CUDA kernel.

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
| [`torchplans/`](torchplans/) | Validated baseline TorchPlans (`run_query` + `_query_core`) |
| [`kernels/cuda-full/`](kernels/cuda-full/) | GPT-5.5 CUDA, full pipeline (featured) |
| [`kernels/cuda-core/`](kernels/cuda-core/) | GPT-5.5 CUDA, `_query_core` only |
| [`kernels/triton-full/`](kernels/triton-full/) | GPT-5.5 Triton, full pipeline |
| [`kernels/triton-core/`](kernels/triton-core/) | GPT-5.5 Triton, `_query_core` only |
| [`metadata.jsonl`](metadata.jsonl) | One row per query: `query_id`, `sql`, `torchplan`, `cuda_full`, `cuda_core`, `triton_full`, `triton_core` |
| [`datakernelbench_tutorial.ipynb`](datakernelbench_tutorial.ipynb) | Guided walkthrough of the artifacts on TPC-H Q6 |

## Also in the GitHub repo

[`prompts/`](https://github.com/kerneldf/datakernelbench/tree/main/artifacts/prompts) — TorchPlan and kernel-synthesis templates.

Dask-cuDF / SF100 preview (data larger than one GPU; not a release): [`artifacts-dask/`](https://github.com/kerneldf/datakernelbench/tree/main/artifacts-dask).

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
