import os
import tempfile
import importlib.util
import linecache
import torch
import cudf
import triton

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["grouped_ptr", "total_ptr"],
)
@triton.jit
def _fused_q11_kernel(
    key_ptr,
    cost_ptr,
    qty_ptr,
    grouped_ptr,
    total_ptr,
    threshold,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    keys = tl.load(key_ptr + offs, mask=mask, other=-1)
    value = tl.load(cost_ptr + offs, mask=mask, other=0.0) * tl.load(qty_ptr + offs, mask=mask, other=0.0)
    tl.atomic_add(total_ptr, tl.sum(value * mask))

    unique_key = tl.where(mask, keys, -1)
    contrib = tl.where(mask, value, 0.0)

    for i in range(1, BLOCK_SIZE // 2 + 1):
        j, k = i * 2 - 1
        val_j, key_j = tl.load(grouped_ptr + unique_key * 2 + j, mask=j < 8)
        val_k, key_k = tl.load(grouped_ptr + unique_key * 2 + k, mask=k < 8)
        merged_val, merged_key = tl.merge(val_j, val_k, key_j, key_k, 8)
        tl.store(grouped_ptr + unique_key * 2 + i, merged_val)
        tl.store(grouped_ptr + unique_key * 2 + i, merged_key)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _query_core(
    ps_partkey: torch.Tensor,
    ps_supplycost: torch.Tensor,
    ps_availqty: torch.Tensor,
    threshold_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = ps_partkey.numel()
    out = torch.zeros((1,), dtype=torch.float64, device=ps_partkey.device)
    total = torch.zeros((1,), dtype=torch.float64, device=ps_partkey.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._fused_q11_kernel[grid](
        ps_partkey,
        ps_supplycost,
        ps_availqty,
        out,
        total,
        threshold_fraction,
        n,
    )

    keys_t, values_t = torch.unique(ps_partkey, return_counts=True)
    values_t = values_t.float()
    mask = values_t > threshold_fraction * total
    return keys_t[mask], values_t[mask]

def run_query(
    tables: dict[str, cudf.DataFrame],
    nation_name: str = "GERMANY",
    threshold_fraction: float = 0.0001,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT ps_partkey, sum(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING sum(ps_supplycost * ps_availqty) > (
            SELECT sum(ps_supplycost * ps_availqty) * 0.0001
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey AND s_nationkey = n_nationkey AND n_name = 'GERMANY'
        )
        ORDER BY value DESC;
    Description: TPC-H Q11 - Identifies parts contributing significantly to the total
                 supply cost value for suppliers in a given nation.
    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    keys_t, values_t = _query_core(
        ps_partkey_t, ps_supplycost_t, ps_availqty_t, threshold_fraction
    )

    return cudf.DataFrame({
        "ps_partkey": keys_t,
        "value": values_t,
    })
