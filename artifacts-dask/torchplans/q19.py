import torch
import cudf
import dask_cudf


def _query_core_main(
    l_partkey: torch.Tensor,
    l_quantity: torch.Tensor,
    l_extendedprice: torch.Tensor,
    l_discount: torch.Tensor,
    part_branch_mask: torch.Tensor,
    q1_lo: float,
    q1_hi: float,
    q2_lo: float,
    q2_hi: float,
    q3_lo: float,
    q3_hi: float,
) -> torch.Tensor:
    if part_branch_mask.numel() == 0 or l_partkey.numel() == 0:
        return torch.zeros((), dtype=torch.float64, device=l_extendedprice.device)

    valid_key = (l_partkey >= 0) & (l_partkey < part_branch_mask.shape[0])
    safe_key = torch.clamp(l_partkey, min=0, max=int(part_branch_mask.shape[0]) - 1)

    bits = torch.where(
        valid_key,
        part_branch_mask[safe_key].to(torch.int64),
        torch.zeros_like(l_partkey, dtype=torch.int64),
    )

    branch1 = ((bits & 1) != 0) & (l_quantity >= q1_lo) & (l_quantity <= q1_hi)
    branch2 = ((bits & 2) != 0) & (l_quantity >= q2_lo) & (l_quantity <= q2_hi)
    branch3 = ((bits & 4) != 0) & (l_quantity >= q3_lo) & (l_quantity <= q3_hi)

    keep = branch1 | branch2 | branch3
    revenue = l_extendedprice * (1.0 - l_discount)

    return torch.sum(torch.where(keep, revenue, torch.zeros_like(revenue)))


def _process_partition_main(
    df_part: cudf.DataFrame,
    part_branch_mask_host: bytes,
    q1_lo: float,
    q1_hi: float,
    q2_lo: float,
    q2_hi: float,
    q3_lo: float,
    q3_hi: float,
) -> float:
    if df_part.shape[0] == 0 or len(part_branch_mask_host) == 0:
        return 0.0

    l_partkey = torch.as_tensor(df_part["l_partkey"].to_cupy(), dtype=torch.int64)
    part_branch_mask = torch.frombuffer(
        part_branch_mask_host,
        dtype=torch.uint8,
    ).to(device=l_partkey.device)

    result = _query_core_main(
        l_partkey,
        torch.as_tensor(df_part["l_quantity"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_extendedprice"].to_cupy(), dtype=torch.float64),
        torch.as_tensor(df_part["l_discount"].to_cupy(), dtype=torch.float64),
        part_branch_mask,
        q1_lo,
        q1_hi,
        q2_lo,
        q2_hi,
        q3_lo,
        q3_hi,
    )
    return float(result.item())


def _build_part_branch_mask(df_rules: cudf.DataFrame) -> bytes:
    if df_rules.shape[0] == 0:
        return b""

    max_partkey = int(df_rules["p_partkey"].max())
    if max_partkey < 0:
        return b""

    dense = bytearray(max_partkey + 1)

    partkeys = df_rules["p_partkey"].astype("int64").to_pandas().tolist()
    branch_bits = df_rules["branch_bit"].astype("uint8").to_pandas().tolist()

    for partkey, branch_bit in zip(partkeys, branch_bits):
        pk = int(partkey)
        if pk >= 0:
            dense[pk] |= int(branch_bit)

    return bytes(dense)


def run_query(
    tables: dict[str, dask_cudf.DataFrame],
    brand1: str = "Brand#12",
    brand2: str = "Brand#23",
    brand3: str = "Brand#34",
    containers1: tuple[str, ...] = ("SM CASE", "SM BOX", "SM PACK", "SM PKG"),
    containers2: tuple[str, ...] = ("MED BAG", "MED BOX", "MED PKG", "MED PACK"),
    containers3: tuple[str, ...] = ("LG CASE", "LG BOX", "LG PACK", "LG PKG"),
    quantity1_base: float = 1.0,
    quantity2_base: float = 10.0,
    quantity3_base: float = 20.0,
    quantity_window: float = 10.0,
    size_min: int = 1,
    size1_max: int = 5,
    size2_max: int = 10,
    size3_max: int = 15,
    shipmode1: str = "AIR",
    shipmode2: str = "AIR REG",
    shipinstruct: str = "DELIVER IN PERSON",
) -> float:
    """
    SQL:
        SELECT
            sum(l_extendedprice * (1 - l_discount)) AS revenue
        FROM
            lineitem,
            part
        WHERE
            (
                p_partkey = l_partkey
                AND p_brand = 'Brand#12'
                AND p_container IN ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
                AND l_quantity >= 1
                AND l_quantity <= 1 + 10
                AND p_size BETWEEN 1 AND 5
                AND l_shipmode IN ('AIR', 'AIR REG')
                AND l_shipinstruct = 'DELIVER IN PERSON'
            )
            OR (
                p_partkey = l_partkey
                AND p_brand = 'Brand#23'
                AND p_container IN ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
                AND l_quantity >= 10
                AND l_quantity <= 10 + 10
                AND p_size BETWEEN 1 AND 10
                AND l_shipmode IN ('AIR', 'AIR REG')
                AND l_shipinstruct = 'DELIVER IN PERSON'
            )
            OR (
                p_partkey = l_partkey
                AND p_brand = 'Brand#34'
                AND p_container IN ('LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
                AND l_quantity >= 20
                AND l_quantity <= 20 + 10
                AND p_size BETWEEN 1 AND 15
                AND l_shipmode IN ('AIR', 'AIR REG')
                AND l_shipinstruct = 'DELIVER IN PERSON'
            );

    Description:
        Implements the three repeated join branches by building a compact dense part-key
        membership bitmask from the smaller part table, then scans the large lineitem table
        once. Dask-cuDF performs lazy string filters and column pruning; Torch applies the
        part-branch lookup, quantity branch predicates, and revenue aggregation per partition.

    Params:
        brand1/brand2/brand3: brand literals for the three OR branches.
        containers1/containers2/containers3: container IN-list literals per branch.
        quantity1_base/quantity2_base/quantity3_base: lower quantity bounds per branch.
        quantity_window: additive upper-bound literal used in l_quantity <= base + window.
        size_min: shared lower p_size bound.
        size1_max/size2_max/size3_max: upper p_size bounds per branch.
        shipmode1/shipmode2: l_shipmode IN-list literals.
        shipinstruct: l_shipinstruct equality literal.
    """
    q1_lo = float(quantity1_base)
    q2_lo = float(quantity2_base)
    q3_lo = float(quantity3_base)
    q1_hi = float(quantity1_base + quantity_window)
    q2_hi = float(quantity2_base + quantity_window)
    q3_hi = float(quantity3_base + quantity_window)

    df_part = tables["part"][["p_partkey", "p_brand", "p_container", "p_size"]]

    rules1 = df_part[
        (df_part["p_brand"] == brand1)
        & (df_part["p_container"].isin(list(containers1)))
        & (df_part["p_size"] >= size_min)
        & (df_part["p_size"] <= size1_max)
    ][["p_partkey"]].assign(branch_bit=1)

    rules2 = df_part[
        (df_part["p_brand"] == brand2)
        & (df_part["p_container"].isin(list(containers2)))
        & (df_part["p_size"] >= size_min)
        & (df_part["p_size"] <= size2_max)
    ][["p_partkey"]].assign(branch_bit=2)

    rules3 = df_part[
        (df_part["p_brand"] == brand3)
        & (df_part["p_container"].isin(list(containers3)))
        & (df_part["p_size"] >= size_min)
        & (df_part["p_size"] <= size3_max)
    ][["p_partkey"]].assign(branch_bit=4)

    part_rules = dask_cudf.concat([rules1, rules2, rules3]).compute()
    part_branch_mask_host = _build_part_branch_mask(part_rules)

    if len(part_branch_mask_host) == 0:
        return 0.0

    q_min = min(q1_lo, q2_lo, q3_lo)
    q_max = max(q1_hi, q2_hi, q3_hi)

    df_lineitem = tables["lineitem"][
        [
            "l_partkey",
            "l_quantity",
            "l_extendedprice",
            "l_discount",
            "l_shipmode",
            "l_shipinstruct",
        ]
    ]

    df_lineitem = df_lineitem[
        (df_lineitem["l_quantity"] >= q_min)
        & (df_lineitem["l_quantity"] <= q_max)
        & (df_lineitem["l_shipmode"].isin([shipmode1, shipmode2]))
        & (df_lineitem["l_shipinstruct"] == shipinstruct)
    ][["l_partkey", "l_quantity", "l_extendedprice", "l_discount"]]

    partials = df_lineitem.map_partitions(
        _process_partition_main,
        part_branch_mask_host,
        q1_lo,
        q1_hi,
        q2_lo,
        q2_hi,
        q3_lo,
        q3_hi,
        meta=float,
    )

    return float(partials.sum().compute())
