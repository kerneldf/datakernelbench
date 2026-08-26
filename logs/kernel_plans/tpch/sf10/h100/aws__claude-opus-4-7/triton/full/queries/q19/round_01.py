import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf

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
    quantity_ptr,
    price_ptr,
    discount_ptr,
    brand_ptr,
    cont_ptr,
    size_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    brand = tl.load(brand_ptr + offs, mask=mask, other=0)
    cont = tl.load(cont_ptr + offs, mask=mask, other=0)
    size = tl.load(size_ptr + offs, mask=mask, other=0)
    qty = tl.load(quantity_ptr + offs, mask=mask, other=0.0)

    # cond1: brand12, SM(1), qty 1..11, size 1..5
    cond1 = (
        (brand == 12) & (cont == 1)
        & (qty >= 1.0) & (qty <= 11.0)
        & (size >= 1) & (size <= 5)
    )
    # cond2: brand23, MED(2), qty 10..20, size 1..10
    cond2 = (
        (brand == 23) & (cont == 2)
        & (qty >= 10.0) & (qty <= 20.0)
        & (size >= 1) & (size <= 10)
    )
    # cond3: brand34, LG(3), qty 20..30, size 1..15
    cond3 = (
        (brand == 34) & (cont == 3)
        & (qty >= 20.0) & (qty <= 30.0)
        & (size >= 1) & (size <= 15)
    )
    keep = mask & (cond1 | cond2 | cond3)

    price = tl.load(price_ptr + offs, mask=keep, other=0.0)
    discount = tl.load(discount_ptr + offs, mask=keep, other=0.0)

    contrib = tl.where(keep, price * (1.0 - discount), 0.0)
    tl.atomic_add(out_ptr, tl.sum(contrib))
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


def _encode_brand(p_brand: cudf.Series, brand1: str, brand2: str, brand3: str) -> cudf.Series:
    """Encode p_brand into int8 ids (0=other, 12, 23, 34)."""
    out = cudf.Series.from_pandas(
        cudf.Series([0] * len(p_brand), dtype="int8").to_pandas()
    )
    # Build via fused arithmetic on cudf
    b12 = (p_brand == brand1).astype("int8") * 12
    b23 = (p_brand == brand2).astype("int8") * 23
    b34 = (p_brand == brand3).astype("int8") * 34
    return (b12 + b23 + b34).astype("int8")


def _encode_container(p_container: cudf.Series) -> cudf.Series:
    """Encode p_container into int8 group id (0=other, 1=SM, 2=MED, 3=LG)."""
    sm = (
        (p_container == "SM CASE")
        | (p_container == "SM BOX")
        | (p_container == "SM PACK")
        | (p_container == "SM PKG")
    ).astype("int8") * 1
    md = (
        (p_container == "MED BAG")
        | (p_container == "MED BOX")
        | (p_container == "MED PKG")
        | (p_container == "MED PACK")
    ).astype("int8") * 2
    lg = (
        (p_container == "LG CASE")
        | (p_container == "LG BOX")
        | (p_container == "LG PACK")
        | (p_container == "LG PKG")
    ).astype("int8") * 3
    return (sm + md + lg).astype("int8")


def run_query(
    tables: dict[str, cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL: TPC-H Q19 - Discounted Revenue with multi-disjunction predicates on part/lineitem.

    Description:
        cuDF performs the string filtering on lineitem (shipmode/shipinstruct) and part
        (brand/container narrowing), the join on partkey, and integer encoding of brand
        and container groups. A single fused Triton kernel then performs the disjunctive
        predicate evaluation (3 OR'd brand/container/qty/size conditions), the
        revenue projection (price * (1 - discount)), and the global sum reduction in one
        memory-bound pass over the joined columns. Numeric (`qty`, `size`, `brand_id`,
        `cont_id`) columns drive the predicate; price/discount are conditionally loaded
        only on selected rows. This is faster than the eager reference because the
        per-row mask materialization, gather, multiplication and reduction collapse into
        one HBM pass with no temporary tensors.

    Params:
        brand1, brand2, brand3 (str): the three brand literals.
        shipinstruct (str): ship instruction literal.
    """
    df_lineitem = tables["lineitem"]
    df_part = tables["part"]

    # --- cuDF: pre-filter lineitem on shipmode/shipinstruct ---
    li_mask = (
        ((df_lineitem["l_shipmode"] == "AIR") | (df_lineitem["l_shipmode"] == "AIR REG"))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
    )
    li = df_lineitem[
        ["l_partkey", "l_quantity", "l_extendedprice", "l_discount"]
    ][li_mask]

    # --- cuDF: pre-filter part on brand set ---
    part_mask = (
        (df_part["p_brand"] == brand1)
        | (df_part["p_brand"] == brand2)
        | (df_part["p_brand"] == brand3)
    )
    pt = df_part[["p_partkey", "p_brand", "p_container", "p_size"]][part_mask]

    # Encode brand & container on the smaller part side BEFORE the join,
    # so the join carries narrow int columns instead of strings.
    pt = pt.assign(
        p_brand_id=_encode_brand(pt["p_brand"], brand1, brand2, brand3),
        p_container_grp=_encode_container(pt["p_container"]),
    )
    pt = pt[["p_partkey", "p_brand_id", "p_container_grp", "p_size"]]

    # --- Join on partkey ---
    joined = li.merge(pt, left_on="l_partkey", right_on="p_partkey")

    # --- Tensorize ---
    quantity_t = torch.as_tensor(joined["l_quantity"].to_cupy(), dtype=torch.float64)
    price_t = torch.as_tensor(joined["l_extendedprice"].to_cupy(), dtype=torch.float64)
    discount_t = torch.as_tensor(joined["l_discount"].to_cupy(), dtype=torch.float64)
    brand_t = torch.as_tensor(joined["p_brand_id"].astype("int8").to_cupy())
    cont_t = torch.as_tensor(joined["p_container_grp"].astype("int8").to_cupy())
    size_t = torch.as_tensor(joined["p_size"].astype("int32").to_cupy())

    n = quantity_t.numel()
    if n == 0:
        return 0.0

    out = torch.zeros(1, dtype=torch.float64, device=quantity_t.device)

    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q19_kernel[grid](
        quantity_t,
        price_t,
        discount_t,
        brand_t,
        cont_t,
        size_t,
        out,
        n,
    )

    return float(out.item())
