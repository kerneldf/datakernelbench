import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
import pandas as pd

# ---------------------------------------------------------------------------
# Triton kernel source
# ---------------------------------------------------------------------------
_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q19_kernel(
    qty_ptr,
    price_ptr,
    disc_ptr,
    brand_ptr,
    container_ptr,
    size_ptr,
    thresh_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    q1lo = tl.load(thresh_ptr + 0)
    q1hi = tl.load(thresh_ptr + 1)
    q2lo = tl.load(thresh_ptr + 2)
    q2hi = tl.load(thresh_ptr + 3)
    q3lo = tl.load(thresh_ptr + 4)
    q3hi = tl.load(thresh_ptr + 5)

    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    brand     = tl.load(brand_ptr     + offs, mask=mask, other=0)
    container = tl.load(container_ptr + offs, mask=mask, other=0)
    size      = tl.load(size_ptr      + offs, mask=mask, other=0)
    qty       = tl.load(qty_ptr       + offs, mask=mask, other=0.0)

    cond1 = (
        mask
        & (brand == 12)
        & (container == 1)
        & (qty >= q1lo) & (qty <= q1hi)
        & (size >= 1) & (size <= 5)
    )
    cond2 = (
        mask
        & (brand == 23)
        & (container == 2)
        & (qty >= q2lo) & (qty <= q2hi)
        & (size >= 1) & (size <= 10)
    )
    cond3 = (
        mask
        & (brand == 34)
        & (container == 3)
        & (qty >= q3lo) & (qty <= q3hi)
        & (size >= 1) & (size <= 15)
    )

    keep  = cond1 | cond2 | cond3
    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    disc  = tl.load(disc_ptr  + offs, mask=keep, other=0.0)
    revenue = tl.where(keep, price * (1.0 - disc), 0.0)
    tl.atomic_add(out_ptr, tl.sum(revenue))
'''


def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q19_triton_")
    path = os.path.join(tmpdir, "_q19_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q19_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_K = _load_kernels()

# Pre-build thresh tensor once (values are query constants)
_THRESH = None
_THRESH_DEVICE = None


def _get_thresh(device):
    global _THRESH, _THRESH_DEVICE
    if _THRESH is None or _THRESH_DEVICE != device:
        _THRESH = torch.tensor(
            [1.0, 11.0, 10.0, 20.0, 20.0, 30.0],
            dtype=torch.float64, device=device,
        )
        _THRESH_DEVICE = device
    return _THRESH


def _launch_q19(
    qty: torch.Tensor,
    price: torch.Tensor,
    disc: torch.Tensor,
    brand: torch.Tensor,
    container: torch.Tensor,
    size: torch.Tensor,
) -> float:
    n = qty.numel()
    if n == 0:
        return 0.0
    out = torch.zeros(1, dtype=torch.float64, device=qty.device)
    thresh = _get_thresh(qty.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q19_kernel[grid](
        qty, price, disc, brand, container, size,
        thresh, out, n,
    )
    return float(out.item())


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL:
        SELECT sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM lineitem, part
        WHERE
          (p_partkey = l_partkey AND p_brand = 'Brand#12'
           AND p_container IN ('SM CASE','SM BOX','SM PACK','SM PKG')
           AND l_quantity BETWEEN 1 AND 11 AND p_size BETWEEN 1 AND 5
           AND l_shipmode IN ('AIR','AIR REG')
           AND l_shipinstruct = 'DELIVER IN PERSON')
          OR (p_partkey = l_partkey AND p_brand = 'Brand#23'
           AND p_container IN ('MED BAG','MED BOX','MED PKG','MED PACK')
           AND l_quantity BETWEEN 10 AND 20 AND p_size BETWEEN 1 AND 10
           AND l_shipmode IN ('AIR','AIR REG')
           AND l_shipinstruct = 'DELIVER IN PERSON')
          OR (p_partkey = l_partkey AND p_brand = 'Brand#34'
           AND p_container IN ('LG CASE','LG BOX','LG PACK','LG PKG')
           AND l_quantity BETWEEN 20 AND 30 AND p_size BETWEEN 1 AND 15
           AND l_shipmode IN ('AIR','AIR REG')
           AND l_shipinstruct = 'DELIVER IN PERSON');

    Description:
        TPC-H Q19. cuDF handles string pre-filters and hash join; a single
        fused Triton kernel does filter+project+reduce in one HBM pass.

    Params:
        tables: dict of cuDF DataFrames.
        brand1, brand2, brand3: brand literals.
        shipinstruct: ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # --- cuDF: pre-filter lineitem (string cols) ---
    lm = df_lineitem["l_shipmode"]
    li_mask = (
        ((lm == "AIR") | (lm == "AIR REG"))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
    )
    li = df_lineitem.loc[li_mask, ["l_partkey", "l_quantity", "l_extendedprice", "l_discount"]]

    # --- cuDF: pre-filter part (string cols) ---
    pb = df_part["p_brand"]
    pt_mask = (pb == brand1) | (pb == brand2) | (pb == brand3)
    pt = df_part.loc[pt_mask, ["p_partkey", "p_brand", "p_container", "p_size"]]

    # --- cuDF: hash join ---
    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey")

    n = len(joined)
    if n == 0:
        return 0.0

    # --- cuDF: integer-encode brand ---
    pb2 = joined["p_brand"]
    brand_enc = (
        (pb2 == brand1).astype("int32") * 12
        + (pb2 == brand2).astype("int32") * 23
        + (pb2 == brand3).astype("int32") * 34
    )

    # --- cuDF: integer-encode container group ---
    ct = joined["p_container"]
    cgrp = (
        ((ct == "SM CASE") | (ct == "SM BOX") | (ct == "SM PACK") | (ct == "SM PKG")).astype("int32") * 1
        + ((ct == "MED BAG") | (ct == "MED BOX") | (ct == "MED PKG") | (ct == "MED PACK")).astype("int32") * 2
        + ((ct == "LG CASE") | (ct == "LG BOX") | (ct == "LG PACK") | (ct == "LG PKG")).astype("int32") * 3
    )

    # --- Transfer to GPU tensors (zero-copy via CuPy) ---
    qty   = torch.as_tensor(joined["l_quantity"].to_cupy(),      dtype=torch.float64)
    price = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    disc  = torch.as_tensor(joined["l_discount"].to_cupy(),      dtype=torch.float64)
    brand = torch.as_tensor(brand_enc.to_cupy(),                 dtype=torch.int32)
    cont  = torch.as_tensor(cgrp.to_cupy(),                      dtype=torch.int32)
    size  = torch.as_tensor(joined["p_size"].to_cupy(),          dtype=torch.int32)

    return _launch_q19(qty, price, disc, brand, cont, size)
