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
        for bs in [1024, 2048, 4096]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["agg_ptr", "total_ptr"],
)
@triton.jit
def _q11_kernel(
    partkey_ptr, cost_ptr, qty_ptr,
    agg_ptr, total_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    
    pkey = tl.load(partkey_ptr + offs, mask=mask, other=0)
    cost = tl.load(cost_ptr + offs, mask=mask, other=0.0)
    qty = tl.load(qty_ptr + offs, mask=mask, other=0.0)
    
    val = cost * qty
    
    # Accumulate per partkey using atomic add
    # pkey is 1-based, direct indexing into agg_buffer
    tl.atomic_add(agg_ptr + pkey, val, mask=mask)
    
    # Accumulate global total sum
    block_sum = tl.sum(val, where=mask)
    tl.atomic_add(total_ptr, block_sum)
'''

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q11_triton_")
    path = os.path.join(tmpdir, "_q11_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q11_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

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
                 Optimized with a fused Triton kernel for scan and aggregate, replacing
                 torch.unique + scatter_add with direct atomic accumulation into a dense buffer.
    Params:
        nation_name (str): nation name filter literal.
        threshold_fraction (float): fractional threshold used in HAVING clause.
    """
    df_partsupp = tables["partsupp"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]

    # Filter nation (cuDF handles string comparison efficiently)
    filtered_nation = df_nation[df_nation["n_name"] == nation_name]

    # Join supplier <-> nation
    sup_nat = df_supplier.merge(
        filtered_nation, left_on="s_nationkey", right_on="n_nationkey"
    )

    # Join partsupp <-> (supplier <-> nation)
    joined = df_partsupp.merge(sup_nat, left_on="ps_suppkey", right_on="s_suppkey")

    # Extract tensors for GPU processing
    ps_partkey_t = torch.as_tensor(joined["ps_partkey"].to_cupy(), dtype=torch.int64)
    ps_supplycost_t = torch.as_tensor(joined["ps_supplycost"].to_cupy(), dtype=torch.float64)
    ps_availqty_t = torch.as_tensor(joined["ps_availqty"].to_cupy(), dtype=torch.float64)

    n = ps_partkey_t.numel()
    if n == 0:
        return cudf.DataFrame({
            "ps_partkey": torch.empty(0, dtype=torch.int64, device='cuda'),
            "value": torch.empty(0, dtype=torch.float64, device='cuda')
        })

    # Determine buffer size based on max partkey (TPC-H keys are 1-based)
    max_partkey = ps_partkey_t.max().item()
    # Allocate aggregation buffer (size = max_key + 1 to accommodate 1-based indexing)
    agg_buffer = torch.zeros(max_partkey + 1, dtype=torch.float64, device=ps_partkey_t.device)
    total_sum = torch.zeros(1, dtype=torch.float64, device=ps_partkey_t.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    
    # Launch fused Triton kernel for scan and aggregate
    _K._q11_kernel[grid](
        ps_partkey_t, ps_supplycost_t, ps_availqty_t,
        agg_buffer, total_sum,
        n,
    )

    # Compute threshold from global total
    total_val = total_sum.item()
    threshold = total_val * threshold_fraction

    # Filter aggregated results by threshold
    mask = agg_buffer > threshold
    partkeys = torch.nonzero(mask, as_tuple=False).squeeze(1)
    values = agg_buffer[partkeys]

    if partkeys.numel() == 0:
        return cudf.DataFrame({
            "ps_partkey": torch.empty(0, dtype=torch.int64, device='cuda'),
            "value": torch.empty(0, dtype=torch.float64, device='cuda')
        })

    # Sort by value DESC
    sort_idx = torch.argsort(values, descending=True)
    sorted_keys = partkeys[sort_idx]
    sorted_values = values[sort_idx]

    return cudf.DataFrame({
        "ps_partkey": sorted_keys,
        "value": sorted_values,
    })
