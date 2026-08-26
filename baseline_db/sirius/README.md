# Sirius GPU baseline (`gpu_processing`)

TPC-H on [Sirius](https://github.com/sirius-db/sirius) legacy in-memory `gpu_processing` mode.
Output: `logs/baseline_db/tpch/sf10/h100/benchmark_sirius.json`

Sirius is cloned to `~/code/sirius` (outside this repo).

## Setup and run

```bash
# from repo root — always fresh clone, build, and TPC-H dbgen (SF=10 default)
./baseline_db/sirius/setup_sirius.sh

source baseline_db/sirius/sirius.env
poetry run python baseline_db/sirius/benchmark_sirius.py
```

Optional: `SF=10 JOBS=8 SIRIUS_ROOT=~/code/sirius ./baseline_db/sirius/setup_sirius.sh`

Config: `baseline_db/sirius/conf/benchmark_sirius.yaml`

## Notes

- `SIRIUS_DISABLE=1` is required for `gpu_processing` (set in `sirius.env`).
- Do not `LOAD sirius.duckdb_extension` — it is already in the binary.
- Default GPU buffers: 30 GB cache + 40 GB processing (tune in config).
- Merge into leaderboards: `poetry run python kernel_plans/prepare_results.py` (`include_sirius: true`).
