import os
import tempfile
import importlib.util
import linecache
from typing import Any

import torch
import triton
import cudf
import dask_cudf


_BLOCK_SIZE = 4096
_MAX_CODES = 8

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl


@triton.jit
def _q22_avg_kernel(
    cntry_ptr,
    acct_ptr,
    thresh_ptr,
    out_sum_ptr,
    out_count_ptr,
    n_elements,
    c0: tl.constexpr,
    c1: tl.constexpr,
    c2: tl.constexpr,
    c3: tl.constexpr,
    c4: tl.constexpr,
    c5: tl.constexpr,
    c6: tl.constexpr,
    c7: tl.constexpr,
    NUM_CODES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pos = tl.load(thresh_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntry = tl.load(cntry_ptr + offs, mask=mask, other=-32768)
    acct = tl.load(acct_ptr + offs, mask=mask, other=0.0)

    in_code = tl.full((BLOCK_SIZE,), False, tl.int1)
    if NUM_CODES >= 1:
        in_code = in_code | (cntry == c0)
    if NUM_CODES >= 2:
        in_code = in_code | (cntry == c1)
    if NUM_CODES >= 3:
        in_code = in_code | (cntry == c2)
    if NUM_CODES >= 4:
        in_code = in_code | (cntry == c3)
    if NUM_CODES >= 5:
        in_code = in_code | (cntry == c4)
    if NUM_CODES >= 6:
        in_code = in_code | (cntry == c5)
    if NUM_CODES >= 7:
        in_code = in_code | (cntry == c6)
    if NUM_CODES >= 8:
        in_code = in_code | (cntry == c7)

    keep = mask & in_code & (acct > pos)
    tl.atomic_add(out_sum_ptr, tl.sum(tl.where(keep, acct, 0.0)))
    tl.atomic_add(out_count_ptr, tl.sum(tl.where(keep, 1, 0)))


@triton.jit
def _q22_mask_kernel(
    cntry_ptr,
    acct_ptr,
    avg_ptr,
    mask_out_ptr,
    n_elements,
    c0: tl.constexpr,
    c1: tl.constexpr,
    c2: tl.constexpr,
    c3: tl.constexpr,
    c4: tl.constexpr,
    c5: tl.constexpr,
    c6: tl.constexpr,
    c7: tl.constexpr,
    NUM_CODES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    avg_val = tl.load(avg_ptr)
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    cntry = tl.load(cntry_ptr + offs, mask=mask, other=-32768)
    acct = tl.load(acct_ptr + offs, mask=mask, other=0.0)

    in_code = tl.full((BLOCK_SIZE,), False, tl.int1)
    if NUM_CODES >= 1:
        in_code = in_code | (cntry == c0)
    if NUM_CODES >= 2:
        in_code = in_code | (cntry == c1)
    if NUM_CODES >= 3:
        in_code = in_code | (cntry == c2)
    if NUM_CODES >= 4:
        in_code = in_code | (cntry == c3)
    if NUM_CODES >= 5:
        in_code = in_code | (cntry == c4)
    if NUM_CODES >= 6:
        in_code = in_code | (cntry == c5)
    if NUM_CODES >= 7:
        in_code = in_code | (cntry == c6)
    if NUM_CODES >= 8:
        in_code = in_code | (cntry == c7)

    keep = mask & in_code & (acct > avg_val)
    tl.store(mask_out_ptr + offs, keep, mask=mask)
'''


def _load_kernels() -> Any:
    tmpdir = tempfile.mkdtemp(prefix="q22_triton_")
    path = os.path.join(tmpdir, "_q22_kernels.py")
    with open(path, "w", encoding="utf-8") as f:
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


def _normalize_codes(country_codes: tuple[str, ...]) -> tuple[int, ...]:
    seen: set[int] = set()
    out: list[int] = []
    for code in country_codes:
        value = int(code)
        if value not in seen:
            seen.add(value)
            out.append(value)
    if len(out) > _MAX_CODES:
        raise ValueError(f"At most {_MAX_CODES} country codes are supported")
    return tuple(out)


def _code_args(code_values: tuple[int, ...]) -> tuple[int, int, int, int, int, int, int, int]:
    padded = tuple(code_values) + tuple([-32768] * (_MAX_CODES - len(code_values)))
    return (
        int(padded[0]),
        int(padded[1]),
        int(padded[2]),
        int(padded[3]),
        int(padded[4]),
        int(padded[5]),
        int(padded[6]),
        int(padded[7]),
    )


def _query_core_avg(
    cntrycode: torch.Tensor,
    c_acctbal: torch.Tensor,
    code_values: tuple[int, ...],
    positive_acctbal: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs on GPU tensors within a cuDF partition. Triton fuses fixed country-code
    membership, positive-balance filtering, and SUM/COUNT reduction into one
    coalesced scan, avoiding PyTorch's intermediate boolean IN matrix.
    """
    n = int(c_acctbal.numel())
    out_sum = torch.zeros(1, dtype=torch.float64, device=c_acctbal.device)
    out_count = torch.zeros(1, dtype=torch.int64, device=c_acctbal.device)
    if n == 0 or len(code_values) == 0:
        return out_sum.squeeze(0), out_count.squeeze(0)

    thresh_t = torch.tensor([positive_acctbal], dtype=torch.float64, device=c_acctbal.device)
    c0, c1, c2, c3, c4, c5, c6, c7 = _code_args(code_values)
    grid = (triton.cdiv(n, _BLOCK_SIZE),)
    _get_kernels()._q22_avg_kernel[grid](
        cntrycode,
        c_acctbal,
        thresh_t,
        out_sum,
        out_count,
        n,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        NUM_CODES=len(code_values),
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=8,
    )
    return out_sum.squeeze(0), out_count.squeeze(0)


def _query_core_main(
    cntrycode: torch.Tensor,
    c_acctbal: torch.Tensor,
    code_values: tuple[int, ...],
    avg_acctbal: float,
) -> torch.Tensor:
    """
    Runs on GPU tensors within a cuDF partition. Triton emits only the final
    keep mask for country-code membership and the average-balance predicate,
    reducing temporary HBM traffic versus eager PyTorch masking.
    """
    n = int(c_acctbal.numel())
    mask_out = torch.empty(n, dtype=torch.bool, device=c_acctbal.device)
    if n == 0:
        return mask_out
    if len(code_values) == 0:
        mask_out.fill_(False)
        return mask_out

    avg_t = torch.tensor([avg_acctbal], dtype=torch.float64, device=c_acctbal.device)
    c0, c1, c2, c3, c4, c5, c6, c7 = _code_args(code_values)
    grid = (triton.cdiv(n, _BLOCK_SIZE),)
    _get_kernels()._q22_mask_kernel[grid](
        cntrycode,
        c_acctbal,
        avg_t,
        mask_out,
        n,
        c0,
        c1,
        c2,
        c3,
        c4,
        c5,
        c6,
        c7,
        NUM_CODES=len(code_values),
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=8,
    )
    return mask_out


def _process_partition_avg(
    df_part: cudf.DataFrame,
    code_values: tuple[int, ...],
    positive_acctbal: float,
) -> cudf.DataFrame:
    """
    Partition cuDF wrapper for the AVG subquery. cuDF performs the string prefix
    extraction; tensors then flow to one Triton reduction kernel.
    """
    cntrycode_s = df_part["c_phone"].str.slice(0, 2).astype("int16")
    cntrycode_t = torch.as_tensor(cntrycode_s.to_cupy(), dtype=torch.int16)
    c_acctbal_t = torch.as_tensor(df_part["c_acctbal"].to_cupy(), dtype=torch.float64)

    acctbal_sum_t, acctbal_count_t = _query_core_avg(
        cntrycode_t,
        c_acctbal_t,
        code_values,
        positive_acctbal,
    )

    return cudf.DataFrame(
        {
            "acctbal_sum": cudf.Series(acctbal_sum_t.reshape(1)),
            "acctbal_count": cudf.Series(acctbal_count_t.reshape(1)),
        }
    )


def _process_partition_main(
    df_part: cudf.DataFrame,
    code_values: tuple[int, ...],
    avg_acctbal: float,
) -> cudf.DataFrame:
    """
    Partition cuDF wrapper for the main customer scan. cuDF extracts phone
    prefixes and compacts selected rows; Triton fuses predicate evaluation into
    a single mask-producing kernel.
    """
    cntrycode_s = df_part["c_phone"].str.slice(0, 2).astype("int16")

    c_custkey_t = torch.as_tensor(df_part["c_custkey"].to_cupy(), dtype=torch.int64)
    cntrycode_t = torch.as_tensor(cntrycode_s.to_cupy(), dtype=torch.int16)
    c_acctbal_t = torch.as_tensor(df_part["c_acctbal"].to_cupy(), dtype=torch.float64)

    keep_t = _query_core_main(
        cntrycode_t,
        c_acctbal_t,
        code_values,
        avg_acctbal,
    )

    out = cudf.DataFrame(
        {
            "c_custkey": cudf.Series(c_custkey_t),
            "cntrycode": cudf.Series(cntrycode_t),
            "c_acctbal": cudf.Series(c_acctbal_t),
        }
    )
    return out[cudf.Series(keep_t)].reset_index(drop=True)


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
        dask-cuDF orchestrates lazy customer scans. Within each customer
        partition, cuDF performs the unavoidable phone-prefix extraction, while
        Triton handles the hot predicate/reduction work: first a fused AVG
        SUM/COUNT scan and then a fused main keep-mask scan. After candidate
        compaction, the single-GPU full plan materializes the reduced candidate
        set and applies cuDF's hash-based Series.isin anti-filter against
        o_custkey, avoiding the reference plan's explicit orders
        drop_duplicates plus left-join materialization. The final small GROUP BY
        and ordering run in cuDF.

    Params:
        country_codes (tuple[str, ...]): phone-prefix literals used by the IN predicates.
        positive_acctbal (float): lower bound for the AVG subquery, SQL literal 0.00.
    """
    code_values = _normalize_codes(country_codes)
    if len(code_values) == 0:
        return _empty_result()

    df_customer = tables["customer"]
    df_orders = tables["orders"]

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

    main_meta = cudf.DataFrame(
        {
            "c_custkey": cudf.Series([], dtype="int64"),
            "cntrycode": cudf.Series([], dtype="int16"),
            "c_acctbal": cudf.Series([], dtype="float64"),
        }
    )

    candidate_customers_ddf = df_customer[["c_custkey", "c_phone", "c_acctbal"]].map_partitions(
        _process_partition_main,
        code_values,
        avg_acctbal,
        meta=main_meta,
    )

    candidate_customers = candidate_customers_ddf.compute()
    if len(candidate_customers) == 0:
        return _empty_result()

    order_keys = df_orders[["o_custkey"]].compute()["o_custkey"]
    no_order_customers = candidate_customers[
        ~candidate_customers["c_custkey"].isin(order_keys)
    ][["cntrycode", "c_acctbal"]]

    if len(no_order_customers) == 0:
        return _empty_result()

    no_order_customers = no_order_customers.assign(numcust=1)
    out = no_order_customers.groupby("cntrycode").agg(
        {
            "numcust": "sum",
            "c_acctbal": "sum",
        }
    ).reset_index()

    out = out.rename(columns={"c_acctbal": "totacctbal"})
    out = out.sort_values("cntrycode").reset_index(drop=True)
    out["cntrycode"] = out["cntrycode"].astype("str").str.zfill(2)
    out = out[["cntrycode", "numcust", "totacctbal"]]
    return out

