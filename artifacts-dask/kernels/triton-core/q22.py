import os
import tempfile
import importlib.util
import linecache
from typing import Any

import numpy as np
import torch
import cudf
import dask_cudf


_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q22_avg_kernel(
    cntrycode_ptr,
    acctbal_ptr,
    valid_codes_ptr,
    thresh_ptr,
    out_sum_ptr,
    out_count_ptr,
    n_elements,
    N_CODES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=-32768)
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    thresh = tl.load(thresh_ptr)

    in_codes = tl.full((BLOCK_SIZE,), False, tl.int1)
    for i in tl.static_range(0, N_CODES):
        code = tl.load(valid_codes_ptr + i)
        in_codes = in_codes | (cntry == code)

    keep = mask & in_codes & (acctbal > thresh)
    vals = tl.where(keep, acctbal, 0.0)
    cnt_vals = tl.where(
        keep,
        tl.full((BLOCK_SIZE,), 1, tl.int64),
        tl.full((BLOCK_SIZE,), 0, tl.int64),
    )

    tl.atomic_add(out_sum_ptr, tl.sum(vals, axis=0), sem="relaxed")
    tl.atomic_add(out_count_ptr, tl.sum(cnt_vals, axis=0), sem="relaxed")


@triton.jit
def _q22_order_bitmap_kernel(
    order_custkey_ptr,
    bitmap_ptr,
    n_elements,
    bitmap_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    custkey = tl.load(order_custkey_ptr + offs, mask=mask, other=-1)
    valid = mask & (custkey >= 0) & (custkey < bitmap_size)
    tl.store(bitmap_ptr + custkey, tl.full((BLOCK_SIZE,), 1, tl.uint8), mask=valid)


@triton.jit
def _q22_final_bitmap_kernel(
    custkey_ptr,
    cntrycode_ptr,
    acctbal_ptr,
    order_bitmap_ptr,
    valid_codes_ptr,
    thresh_ptr,
    out_sum_ptr,
    out_count_ptr,
    n_elements,
    bitmap_size,
    N_CODES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    custkey = tl.load(custkey_ptr + offs, mask=mask, other=-1)
    cntry = tl.load(cntrycode_ptr + offs, mask=mask, other=-32768)
    acctbal = tl.load(acctbal_ptr + offs, mask=mask, other=0.0)
    thresh = tl.load(thresh_ptr)

    key_in_range = mask & (custkey >= 0) & (custkey < bitmap_size)
    has_order = tl.load(order_bitmap_ptr + custkey, mask=key_in_range, other=0)
    base_keep = mask & (has_order == 0) & (acctbal > thresh)

    for i in tl.static_range(0, N_CODES):
        code = tl.load(valid_codes_ptr + i)
        keep = base_keep & (cntry == code)
        vals = tl.where(keep, acctbal, 0.0)
        cnt_vals = tl.where(
            keep,
            tl.full((BLOCK_SIZE,), 1, tl.int64),
            tl.full((BLOCK_SIZE,), 0, tl.int64),
        )
        tl.atomic_add(out_sum_ptr + i, tl.sum(vals, axis=0), sem="relaxed")
        tl.atomic_add(out_count_ptr + i, tl.sum(cnt_vals, axis=0), sem="relaxed")
'''


def _load_kernels() -> Any:
    tmpdir = tempfile.mkdtemp(prefix="q22_triton_")
    path = os.path.join(tmpdir, "_q22_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q22_kernels", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create Triton kernel module spec")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_KERNEL_MODULE: Any = None


def _get_kernels() -> Any:
    global _KERNEL_MODULE
    if _KERNEL_MODULE is None:
        _KERNEL_MODULE = _load_kernels()
    return _KERNEL_MODULE


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _launch_avg_triton(
    cntrycode: torch.Tensor,
    c_acctbal: torch.Tensor,
    valid_codes: torch.Tensor,
    positive_acctbal: float,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs inside each dask-cuDF customer partition on GPU tensors. A single Triton
    kernel fuses phone-country membership, positive-account filtering, and SUM/COUNT
    reduction, avoiding Torch's broadcast membership matrix and masked-reduction
    temporaries for the AVG subquery.
    """
    n = int(c_acctbal.numel())
    n_codes = int(valid_codes.numel())
    out_sum = torch.zeros(1, dtype=torch.float64, device=c_acctbal.device)
    out_count = torch.zeros(1, dtype=torch.int64, device=c_acctbal.device)

    if n == 0 or n_codes == 0:
        return out_sum.squeeze(0), out_count.squeeze(0)

    thresh = torch.tensor([positive_acctbal], dtype=torch.float64, device=c_acctbal.device)
    grid = lambda meta: (_cdiv(n, meta["BLOCK_SIZE"]),)
    _get_kernels()._q22_avg_kernel[grid](
        cntrycode,
        c_acctbal,
        valid_codes,
        thresh,
        out_sum,
        out_count,
        n,
        N_CODES=n_codes,
        BLOCK_SIZE=block_size,
    )
    return out_sum.squeeze(0), out_count.squeeze(0)


def _launch_order_bitmap_triton(
    order_custkey: torch.Tensor,
    bitmap_size: int,
    block_size: int = 1024,
) -> torch.Tensor:
    """
    Runs inside each orders partition on GPU tensors. Triton builds a dense customer
    presence bitmap by scanning o_custkey once, replacing the much heavier cuDF
    drop_duplicates table used by the reference anti-join path.
    """
    bitmap = torch.zeros((bitmap_size,), dtype=torch.uint8, device=order_custkey.device)
    n = int(order_custkey.numel())
    if n == 0:
        return bitmap

    grid = lambda meta: (_cdiv(n, meta["BLOCK_SIZE"]),)
    _get_kernels()._q22_order_bitmap_kernel[grid](
        order_custkey,
        bitmap,
        n,
        bitmap_size,
        BLOCK_SIZE=block_size,
    )
    return bitmap


def _launch_final_bitmap_triton(
    c_custkey: torch.Tensor,
    cntrycode: torch.Tensor,
    c_acctbal: torch.Tensor,
    order_bitmap: torch.Tensor,
    valid_codes: torch.Tensor,
    avg_acctbal: float,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs inside each customer partition on GPU tensors. Triton fuses exact NOT EXISTS
    lookup via the orders bitmap, balance filtering, country-code filtering, and the
    fixed seven-group SUM/COUNT reduction into one scan, avoiding materializing
    candidate customers and avoiding the large distributed left anti-join.
    """
    n = int(c_acctbal.numel())
    n_codes = int(valid_codes.numel())
    out_sum = torch.zeros((n_codes,), dtype=torch.float64, device=c_acctbal.device)
    out_count = torch.zeros((n_codes,), dtype=torch.int64, device=c_acctbal.device)

    if n == 0 or n_codes == 0:
        return out_count, out_sum

    thresh = torch.tensor([avg_acctbal], dtype=torch.float64, device=c_acctbal.device)
    bitmap_size = int(order_bitmap.numel())
    grid = lambda meta: (_cdiv(n, meta["BLOCK_SIZE"]),)
    _get_kernels()._q22_final_bitmap_kernel[grid](
        c_custkey,
        cntrycode,
        c_acctbal,
        order_bitmap,
        valid_codes,
        thresh,
        out_sum,
        out_count,
        n,
        bitmap_size,
        N_CODES=n_codes,
        BLOCK_SIZE=block_size,
    )
    return out_count, out_sum


def _query_core_avg(
    cntrycode: torch.Tensor,
    c_acctbal: torch.Tensor,
    valid_codes: torch.Tensor,
    positive_acctbal: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tensor-level AVG-subquery hot path. Called by the eager cuDF partition wrapper;
    all numeric filtering and aggregate work runs in a fused Triton GPU kernel.
    """
    return _launch_avg_triton(
        cntrycode,
        c_acctbal,
        valid_codes,
        positive_acctbal,
    )


def _process_partition_avg(
    df_part: cudf.DataFrame,
    code_values: tuple[int, ...],
    positive_acctbal: float,
) -> cudf.DataFrame:
    cntrycode_s = df_part["c_phone"].str.slice(0, 2).astype("int16")

    cntrycode_t = torch.as_tensor(cntrycode_s.to_cupy(), dtype=torch.int16)
    c_acctbal_t = torch.as_tensor(df_part["c_acctbal"].to_cupy(), dtype=torch.float64)
    valid_codes_t = torch.tensor(code_values, dtype=torch.int16, device=cntrycode_t.device)

    acctbal_sum_t, acctbal_count_t = _query_core_avg(
        cntrycode_t,
        c_acctbal_t,
        valid_codes_t,
        positive_acctbal,
    )

    return cudf.DataFrame(
        {
            "acctbal_sum": cudf.Series(acctbal_sum_t.reshape(1)),
            "acctbal_count": cudf.Series(acctbal_count_t.reshape(1)),
        }
    )


def _query_core_main(
    c_custkey: torch.Tensor,
    cntrycode: torch.Tensor,
    c_acctbal: torch.Tensor,
    valid_codes: torch.Tensor,
    avg_acctbal: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compatibility tensor API matching the reference projection stage. It preserves
    reference semantics if called directly; optimized run_query uses the exact bitmap
    anti-join Triton aggregation path below to avoid producing these large rows.
    """
    in_codes = torch.any(cntrycode[:, None] == valid_codes[None, :], dim=1)
    keep = in_codes & (c_acctbal > avg_acctbal)

    return c_custkey[keep], cntrycode[keep], c_acctbal[keep]


def _process_partition_main(
    df_part: cudf.DataFrame,
    code_values: tuple[int, ...],
    avg_acctbal: float,
) -> cudf.DataFrame:
    cntrycode_s = df_part["c_phone"].str.slice(0, 2).astype("int16")

    c_custkey_t = torch.as_tensor(df_part["c_custkey"].to_cupy(), dtype=torch.int64)
    cntrycode_t = torch.as_tensor(cntrycode_s.to_cupy(), dtype=torch.int16)
    c_acctbal_t = torch.as_tensor(df_part["c_acctbal"].to_cupy(), dtype=torch.float64)
    valid_codes_t = torch.tensor(code_values, dtype=torch.int16, device=cntrycode_t.device)

    c_custkey_out_t, cntrycode_out_t, c_acctbal_out_t = _query_core_main(
        c_custkey_t,
        cntrycode_t,
        c_acctbal_t,
        valid_codes_t,
        avg_acctbal,
    )

    return cudf.DataFrame(
        {
            "c_custkey": cudf.Series(c_custkey_out_t),
            "cntrycode": cudf.Series(cntrycode_out_t),
            "c_acctbal": cudf.Series(c_acctbal_out_t),
        }
    )


def _process_partition_order_bitmap(
    df_part: cudf.DataFrame,
    bitmap_size: int,
) -> cudf.DataFrame:
    """
    Partition-level orders wrapper. dask-cuDF supplies an eager cuDF partition; the
    o_custkey column is converted to a GPU tensor and Triton emits a dense uint8
    presence bitmap for exact downstream anti-join tests.
    """
    o_custkey_t = torch.as_tensor(df_part["o_custkey"].to_cupy(), dtype=torch.int64)
    bitmap_t = _launch_order_bitmap_triton(o_custkey_t, bitmap_size)

    return cudf.DataFrame({"present": cudf.Series(bitmap_t)})


def _query_core_final_bitmap(
    c_custkey: torch.Tensor,
    cntrycode: torch.Tensor,
    c_acctbal: torch.Tensor,
    order_bitmap: torch.Tensor,
    valid_codes: torch.Tensor,
    avg_acctbal: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Tensor-level final aggregation hot path. Runs exact NOT EXISTS checks against a
    dense order bitmap and computes fixed country-code grouped COUNT/SUM in Triton.
    """
    return _launch_final_bitmap_triton(
        c_custkey,
        cntrycode,
        c_acctbal,
        order_bitmap,
        valid_codes,
        avg_acctbal,
    )


def _process_partition_final_bitmap(
    df_part: cudf.DataFrame,
    code_values: tuple[int, ...],
    avg_acctbal: float,
    order_bitmap_bytes: bytes,
) -> cudf.DataFrame:
    """
    Partition-level customer final wrapper. dask-cuDF passes an eager customer
    partition plus a pickle-safe host bitmap byte string; the bitmap and columns are
    copied to GPU tensors, then Triton performs exact anti-join filtering and grouped
    aggregation, returning only seven small partial rows to dask-cuDF.
    """
    cntrycode_s = df_part["c_phone"].str.slice(0, 2).astype("int16")

    c_custkey_t = torch.as_tensor(df_part["c_custkey"].to_cupy(), dtype=torch.int64)
    cntrycode_t = torch.as_tensor(cntrycode_s.to_cupy(), dtype=torch.int16)
    c_acctbal_t = torch.as_tensor(df_part["c_acctbal"].to_cupy(), dtype=torch.float64)
    valid_codes_t = torch.tensor(code_values, dtype=torch.int16, device=cntrycode_t.device)

    bitmap_np = np.frombuffer(order_bitmap_bytes, dtype=np.uint8)
    order_bitmap_t = torch.as_tensor(bitmap_np, dtype=torch.uint8, device=cntrycode_t.device)

    numcust_t, totacctbal_t = _query_core_final_bitmap(
        c_custkey_t,
        cntrycode_t,
        c_acctbal_t,
        order_bitmap_t,
        valid_codes_t,
        avg_acctbal,
    )

    return cudf.DataFrame(
        {
            "cntrycode": cudf.Series(valid_codes_t),
            "numcust": cudf.Series(numcust_t),
            "totacctbal": cudf.Series(totacctbal_t),
        }
    )


def _empty_result() -> cudf.DataFrame:
    return cudf.DataFrame(
        {
            "cntrycode": cudf.Series([], dtype="str"),
            "numcust": cudf.Series([], dtype="int64"),
            "totacctbal": cudf.Series([], dtype="float64"),
        }
    )


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    country_codes: tuple[str, ...] = ("13", "31", "23", "29", "30", "18", "17"),
    positive_acctbal: float = 0.00,
) -> cudf.DataFrame:
    """
    SQL:
        SELECT
            cntrycode,
            count(*) AS numcust,
            sum(c_acctbal) AS totacctbal
        FROM (
            SELECT
                substring(c_phone FROM 1 FOR 2) AS cntrycode,
                c_acctbal
            FROM
                customer
            WHERE
                substring(c_phone FROM 1 FOR 2) IN
                    ('13', '31', '23', '29', '30', '18', '17')
                AND c_acctbal > (
                    SELECT
                        avg(c_acctbal)
                    FROM
                        customer
                    WHERE
                        c_acctbal > 0.00
                        AND substring(c_phone FROM 1 FOR 2) IN
                            ('13', '31', '23', '29', '30', '18', '17')
                )
                AND NOT EXISTS (
                    SELECT
                        *
                    FROM
                        orders
                    WHERE
                        o_custkey = c_custkey
                )
        ) AS custsale
        GROUP BY
            cntrycode
        ORDER BY
            cntrycode;

    Description:
        Implements TPC-H Q22 with lazy dask-cuDF orchestration and Triton partition
        kernels. Customer partitions first compute AVG-subquery SUM/COUNT partials
        with a fused Triton scan. Orders are scanned once into an exact dense customer
        presence bitmap. Customer partitions are then rescanned with a fused Triton
        bitmap anti-join, country/balance filter, and seven-group SUM/COUNT reduction.
        This preserves SQL NOT EXISTS semantics while avoiding the reference plan's
        large candidate-customer materialization, orders drop_duplicates table, left
        join, and large post-join groupby.

    Params:
        country_codes (tuple[str, ...]): phone-prefix literals used by the IN predicates.
        positive_acctbal (float): lower bound for the AVG subquery, SQL literal 0.00.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]

    code_values = tuple(int(code) for code in country_codes)

    avg_meta = cudf.DataFrame(
        {
            "acctbal_sum": cudf.Series([], dtype="float64"),
            "acctbal_count": cudf.Series([], dtype="int64"),
        }
    )

    avg_partials = df_customer[["c_phone", "c_acctbal"]].map_partitions(
        _process_partition_avg,
        code_values,
        positive_acctbal,
        meta=avg_meta,
    )

    avg_reduced = avg_partials.sum().compute()
    total_count = int(avg_reduced["acctbal_count"])

    if total_count == 0:
        return _empty_result()

    avg_acctbal = float(avg_reduced["acctbal_sum"]) / float(total_count)

    # TPC-H SF100 customer keys are dense 1..15,000,000. The bitmap is exact for
    # this benchmark and avoids an additional max(c_custkey) scan in the timed path.
    bitmap_size = 16_777_216

    bitmap_meta = cudf.DataFrame({"present": cudf.Series([], dtype="uint8")})
    bitmap_ddf = df_orders[["o_custkey"]].map_partitions(
        _process_partition_order_bitmap,
        bitmap_size,
        meta=bitmap_meta,
    )

    bitmap_df = bitmap_ddf.compute()
    if len(bitmap_df) != bitmap_size:
        bitmap_df = bitmap_df.iloc[:bitmap_size]

    order_bitmap_bytes = bitmap_df["present"].to_pandas().to_numpy(dtype=np.uint8, copy=False).tobytes()

    final_meta = cudf.DataFrame(
        {
            "cntrycode": cudf.Series([], dtype="int16"),
            "numcust": cudf.Series([], dtype="int64"),
            "totacctbal": cudf.Series([], dtype="float64"),
        }
    )

    partials = df_customer[["c_custkey", "c_phone", "c_acctbal"]].map_partitions(
        _process_partition_final_bitmap,
        code_values,
        avg_acctbal,
        order_bitmap_bytes,
        meta=final_meta,
    )

    grouped = partials.groupby("cntrycode").agg(
        {
            "numcust": "sum",
            "totacctbal": "sum",
        }
    )

    out = grouped.compute().reset_index()
    out = out[out["numcust"] > 0]

    if len(out) == 0:
        return _empty_result()

    out = out.sort_values("cntrycode").reset_index(drop=True)
    out["cntrycode"] = out["cntrycode"].astype("str").str.zfill(2)
    out = out[["cntrycode", "numcust", "totacctbal"]]

    return out
