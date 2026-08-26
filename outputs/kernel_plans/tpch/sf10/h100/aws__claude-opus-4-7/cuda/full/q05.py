import os
import tempfile
import torch
import cudf
import pandas as pd
from torch.utils.cpp_extension import load

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define MAX_NATIONS 32

// Fused kernel: for each lineitem row, look up its order's custkey/orderdate,
// filter by date, look up customer's nationkey, check supplier nationkey match
// and that supplier's nation is in the target region, then accumulate revenue
// per nation in shared memory and atomicAdd to global once per block.
__global__ void q5_kernel(
    // lineitem
    const int64_t* __restrict__ l_orderkey,
    const int64_t* __restrict__ l_suppkey,
    const double*  __restrict__ l_extendedprice,
    const double*  __restrict__ l_discount,
    int64_t n_lineitem,
    // orders lookup: indexed by orderkey (orderkey is 1..N but sparse; we use hash via direct map array)
    // We pass two parallel arrays indexed by a dense order index, plus a hash map.
    // Simpler: use orderkey range. TPC-H orderkeys are sparse (skip 4/8). We use a direct array
    // indexed by orderkey value, with sentinel = -1 for missing/filtered-out.
    const int32_t* __restrict__ order_custnation,   // size = max_orderkey+1, -1 if filtered out
    const int32_t* __restrict__ order_keep,         // 1 if order passes date filter and exists
    int64_t max_orderkey,
    // supplier lookup: s_suppkey -> nation_id (-1 if supplier's nation not in region)
    const int32_t* __restrict__ supp_nationid,      // size = max_suppkey+1
    int64_t max_suppkey,
    // output: revenue per nation_id
    double* __restrict__ out_revenue,
    int num_nations
) {
    __shared__ double sh_rev[MAX_NATIONS];
    if (threadIdx.x < num_nations) sh_rev[threadIdx.x] = 0.0;
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_lineitem) {
        int64_t ok = l_orderkey[idx];
        if (ok >= 0 && ok <= max_orderkey && order_keep[ok]) {
            int32_t cust_nation = order_custnation[ok];  // customer's nation
            if (cust_nation >= 0) {
                int64_t sk = l_suppkey[idx];
                if (sk >= 0 && sk <= max_suppkey) {
                    int32_t supp_nation = supp_nationid[sk];
                    // require supplier's nation in region AND match customer's nation
                    if (supp_nation >= 0 && supp_nation == cust_nation) {
                        double price = l_extendedprice[idx];
                        double disc  = l_discount[idx];
                        double rev = price * (1.0 - disc);
                        atomicAdd(&sh_rev[supp_nation], rev);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < num_nations) {
        double v = sh_rev[threadIdx.x];
        if (v != 0.0) atomicAdd(&out_revenue[threadIdx.x], v);
    }
}

torch::Tensor q5_launcher(
    torch::Tensor l_orderkey,
    torch::Tensor l_suppkey,
    torch::Tensor l_extendedprice,
    torch::Tensor l_discount,
    torch::Tensor order_custnation,
    torch::Tensor order_keep,
    int64_t max_orderkey,
    torch::Tensor supp_nationid,
    int64_t max_suppkey,
    int64_t num_nations
) {
    TORCH_CHECK(l_orderkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_suppkey.scalar_type() == torch::kInt64);
    TORCH_CHECK(l_extendedprice.scalar_type() == torch::kFloat64);
    TORCH_CHECK(l_discount.scalar_type() == torch::kFloat64);
    TORCH_CHECK(order_custnation.scalar_type() == torch::kInt32);
    TORCH_CHECK(order_keep.scalar_type() == torch::kInt32);
    TORCH_CHECK(supp_nationid.scalar_type() == torch::kInt32);

    l_orderkey = l_orderkey.contiguous();
    l_suppkey = l_suppkey.contiguous();
    l_extendedprice = l_extendedprice.contiguous();
    l_discount = l_discount.contiguous();
    order_custnation = order_custnation.contiguous();
    order_keep = order_keep.contiguous();
    supp_nationid = supp_nationid.contiguous();

    auto out = torch::zeros({num_nations},
        torch::TensorOptions().dtype(torch::kFloat64).device(l_extendedprice.device()));

    int64_t n = l_orderkey.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks == 0) return out;

    q5_kernel<<<blocks, BLOCK_SIZE>>>(
        l_orderkey.data_ptr<int64_t>(),
        l_suppkey.data_ptr<int64_t>(),
        l_extendedprice.data_ptr<double>(),
        l_discount.data_ptr<double>(),
        n,
        order_custnation.data_ptr<int32_t>(),
        order_keep.data_ptr<int32_t>(),
        max_orderkey,
        supp_nationid.data_ptr<int32_t>(),
        max_suppkey,
        out.data_ptr<double>(),
        (int)num_nations
    );
    return out;
}

// Build order_custnation and order_keep arrays from orders columns.
// For each order: if orderdate in [lo,hi) and customer's nation in region (via cust_nation lookup),
// store cust_nation else -1 / keep=0.
__global__ void build_order_lookup_kernel(
    const int64_t* __restrict__ o_orderkey,
    const int64_t* __restrict__ o_custkey,
    const int32_t* __restrict__ o_orderdate_days,
    int64_t n_orders,
    int32_t date_lo,
    int32_t date_hi,
    const int32_t* __restrict__ cust_nationid,   // size = max_custkey+1, -1 if cust's nation not in region
    int64_t max_custkey,
    int32_t* __restrict__ order_custnation,      // out
    int32_t* __restrict__ order_keep,            // out
    int64_t max_orderkey
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_orders) return;
    int32_t d = o_orderdate_days[idx];
    if (d < date_lo || d >= date_hi) return;
    int64_t ck = o_custkey[idx];
    if (ck < 0 || ck > max_custkey) return;
    int32_t cn = cust_nationid[ck];
    if (cn < 0) return;
    int64_t ok = o_orderkey[idx];
    if (ok < 0 || ok > max_orderkey) return;
    order_custnation[ok] = cn;
    order_keep[ok] = 1;
}

void build_order_lookup(
    torch::Tensor o_orderkey,
    torch::Tensor o_custkey,
    torch::Tensor o_orderdate_days,
    int32_t date_lo,
    int32_t date_hi,
    torch::Tensor cust_nationid,
    int64_t max_custkey,
    torch::Tensor order_custnation,
    torch::Tensor order_keep,
    int64_t max_orderkey
) {
    o_orderkey = o_orderkey.contiguous();
    o_custkey = o_custkey.contiguous();
    o_orderdate_days = o_orderdate_days.contiguous();
    cust_nationid = cust_nationid.contiguous();

    int64_t n = o_orderkey.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks == 0) return;
    build_order_lookup_kernel<<<blocks, BLOCK_SIZE>>>(
        o_orderkey.data_ptr<int64_t>(),
        o_custkey.data_ptr<int64_t>(),
        o_orderdate_days.data_ptr<int32_t>(),
        n, date_lo, date_hi,
        cust_nationid.data_ptr<int32_t>(),
        max_custkey,
        order_custnation.data_ptr<int32_t>(),
        order_keep.data_ptr<int32_t>(),
        max_orderkey
    );
}

// Build cust_nationid: maps custkey -> nation_id (-1 if cust's nation not in region set).
// Inputs:
//   c_custkey, c_nationkey
//   nation_to_id: size = max_nationkey+1, value = nation_id or -1
__global__ void build_cust_lookup_kernel(
    const int64_t* __restrict__ c_custkey,
    const int64_t* __restrict__ c_nationkey,
    int64_t n_cust,
    const int32_t* __restrict__ nation_to_id,
    int64_t max_nationkey,
    int32_t* __restrict__ cust_nationid,
    int64_t max_custkey
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cust) return;
    int64_t nk = c_nationkey[idx];
    if (nk < 0 || nk > max_nationkey) return;
    int32_t nid = nation_to_id[nk];
    if (nid < 0) return;
    int64_t ck = c_custkey[idx];
    if (ck < 0 || ck > max_custkey) return;
    cust_nationid[ck] = nid;
}

void build_cust_lookup(
    torch::Tensor c_custkey,
    torch::Tensor c_nationkey,
    torch::Tensor nation_to_id,
    int64_t max_nationkey,
    torch::Tensor cust_nationid,
    int64_t max_custkey
) {
    c_custkey = c_custkey.contiguous();
    c_nationkey = c_nationkey.contiguous();
    nation_to_id = nation_to_id.contiguous();
    int64_t n = c_custkey.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks == 0) return;
    build_cust_lookup_kernel<<<blocks, BLOCK_SIZE>>>(
        c_custkey.data_ptr<int64_t>(),
        c_nationkey.data_ptr<int64_t>(),
        n,
        nation_to_id.data_ptr<int32_t>(),
        max_nationkey,
        cust_nationid.data_ptr<int32_t>(),
        max_custkey
    );
}

// Build supp_nationid: maps suppkey -> nation_id (-1 if not in region)
__global__ void build_supp_lookup_kernel(
    const int64_t* __restrict__ s_suppkey,
    const int64_t* __restrict__ s_nationkey,
    int64_t n_supp,
    const int32_t* __restrict__ nation_to_id,
    int64_t max_nationkey,
    int32_t* __restrict__ supp_nationid,
    int64_t max_suppkey
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_supp) return;
    int64_t nk = s_nationkey[idx];
    if (nk < 0 || nk > max_nationkey) return;
    int32_t nid = nation_to_id[nk];
    if (nid < 0) return;
    int64_t sk = s_suppkey[idx];
    if (sk < 0 || sk > max_suppkey) return;
    supp_nationid[sk] = nid;
}

void build_supp_lookup(
    torch::Tensor s_suppkey,
    torch::Tensor s_nationkey,
    torch::Tensor nation_to_id,
    int64_t max_nationkey,
    torch::Tensor supp_nationid,
    int64_t max_suppkey
) {
    s_suppkey = s_suppkey.contiguous();
    s_nationkey = s_nationkey.contiguous();
    nation_to_id = nation_to_id.contiguous();
    int64_t n = s_suppkey.numel();
    int blocks = (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (blocks == 0) return;
    build_supp_lookup_kernel<<<blocks, BLOCK_SIZE>>>(
        s_suppkey.data_ptr<int64_t>(),
        s_nationkey.data_ptr<int64_t>(),
        n,
        nation_to_id.data_ptr<int32_t>(),
        max_nationkey,
        supp_nationid.data_ptr<int32_t>(),
        max_suppkey
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("q5_launcher", &q5_launcher, "TPC-H Q5 fused aggregate");
    m.def("build_order_lookup", &build_order_lookup, "Build order lookup tables");
    m.def("build_cust_lookup", &build_cust_lookup, "Build customer lookup");
    m.def("build_supp_lookup", &build_supp_lookup, "Build supplier lookup");
}
'''


def _load_cuda():
    tmpdir = tempfile.mkdtemp(prefix="q5_cuda_")
    cu_path = os.path.join(tmpdir, "_q5_kernels.cu")
    build_dir = os.path.join(tmpdir, "build")
    os.makedirs(build_dir, exist_ok=True)
    with open(cu_path, "w") as f:
        f.write(_CUDA_SOURCE)
    return load(
        name="q5_cuda_ext",
        sources=[cu_path],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-arch=sm_90", "--use_fast_math"],
        with_cuda=True,
        build_directory=build_dir,
    )


_EXT = _load_cuda()


def run_query(
    tables: dict[str, cudf.DataFrame],
    region_name: str = "ASIA",
    orderdate_lo: str = "1994-01-01",
    orderdate_hi: str = "1995-01-01",
) -> cudf.DataFrame:
    """
    SQL: TPC-H Q5 — Local supplier volume.
    Description:
      cuDF: tiny region/nation tables — pick nations in target region, build
            nation_to_id lookup tensor (size max_nationkey+1).
      CUDA: 4 fused kernels build direct-lookup arrays:
        (1) cust_nationid[c_custkey] = nation_id or -1
        (2) supp_nationid[s_suppkey] = nation_id or -1
        (3) order_custnation[orderkey], order_keep[orderkey] from orders+date filter
            using cust_nationid (filters out customers not in region).
        (4) Main fused pass over lineitem: lookup order -> cust_nation, lookup
            supplier -> supp_nation, require equality and supp_nation>=0,
            multiply price*(1-discount), shared-memory reduce per nation,
            single atomicAdd per block per nation to global revenue.
      All joins replaced by O(1) array lookups. Single pass over lineitem.
    Params:
      region_name (str): region name to filter on.
      orderdate_lo (str): inclusive lower bound on order date.
      orderdate_hi (str): exclusive upper bound on order date.
    """
    df_customer = tables["customer"]
    df_orders = tables["orders"]
    df_lineitem = tables["lineitem"]
    df_supplier = tables["supplier"]
    df_nation = tables["nation"]
    df_region = tables["region"]

    lo_days = int(pd.to_datetime(orderdate_lo).timestamp() // 86400)
    hi_days = int(pd.to_datetime(orderdate_hi).timestamp() // 86400)

    # --- cuDF: filter region, get nations in region ---
    region_f = df_region[df_region["r_name"] == region_name]
    nation_f = df_nation.merge(
        region_f[["r_regionkey"]], left_on="n_regionkey", right_on="r_regionkey"
    )
    nations_unique = (
        nation_f[["n_nationkey", "n_name"]]
        .drop_duplicates()
        .sort_values("n_nationkey")
        .reset_index(drop=True)
    )
    num_nations = int(len(nations_unique))
    if num_nations == 0:
        return cudf.DataFrame({
            "n_name": cudf.Series([], dtype="object"),
            "revenue": cudf.Series([], dtype="float64"),
        })

    # Build nation_to_id lookup (size = max_nationkey+1)
    nation_keys_host = nations_unique["n_nationkey"].to_pandas().tolist()
    max_nationkey = int(df_nation["n_nationkey"].max())
    nation_to_id_cpu = torch.full((max_nationkey + 1,), -1, dtype=torch.int32)
    for i, k in enumerate(nation_keys_host):
        nation_to_id_cpu[int(k)] = i
    device = torch.device("cuda")
    nation_to_id = nation_to_id_cpu.to(device)

    # --- Pull tensors ---
    c_custkey = torch.as_tensor(df_customer["c_custkey"].to_cupy(), dtype=torch.int64)
    c_nationkey = torch.as_tensor(df_customer["c_nationkey"].to_cupy(), dtype=torch.int64)

    s_suppkey = torch.as_tensor(df_supplier["s_suppkey"].to_cupy(), dtype=torch.int64)
    s_nationkey = torch.as_tensor(df_supplier["s_nationkey"].to_cupy(), dtype=torch.int64)

    o_orderkey = torch.as_tensor(df_orders["o_orderkey"].to_cupy(), dtype=torch.int64)
    o_custkey = torch.as_tensor(df_orders["o_custkey"].to_cupy(), dtype=torch.int64)
    o_orderdate_days = torch.as_tensor(
        ((df_orders["o_orderdate"].astype("int64") // 86400).astype("int32")).to_cupy()
    )

    l_orderkey = torch.as_tensor(df_lineitem["l_orderkey"].to_cupy(), dtype=torch.int64)
    l_suppkey = torch.as_tensor(df_lineitem["l_suppkey"].to_cupy(), dtype=torch.int64)
    l_extendedprice = torch.as_tensor(df_lineitem["l_extendedprice"].to_cupy(), dtype=torch.float64)
    l_discount = torch.as_tensor(df_lineitem["l_discount"].to_cupy(), dtype=torch.float64)

    # max keys (use dataframe maxes; lineitem keys are within these)
    max_custkey = int(df_customer["c_custkey"].max())
    max_suppkey = int(df_supplier["s_suppkey"].max())
    max_orderkey = int(df_orders["o_orderkey"].max())

    # Build cust_nationid (size max_custkey+1)
    cust_nationid = torch.full((max_custkey + 1,), -1, dtype=torch.int32, device=device)
    _EXT.build_cust_lookup(
        c_custkey, c_nationkey, nation_to_id, max_nationkey,
        cust_nationid, max_custkey,
    )

    # Build supp_nationid (size max_suppkey+1)
    supp_nationid = torch.full((max_suppkey + 1,), -1, dtype=torch.int32, device=device)
    _EXT.build_supp_lookup(
        s_suppkey, s_nationkey, nation_to_id, max_nationkey,
        supp_nationid, max_suppkey,
    )

    # Build order_custnation, order_keep (size max_orderkey+1)
    order_custnation = torch.full((max_orderkey + 1,), -1, dtype=torch.int32, device=device)
    order_keep = torch.zeros((max_orderkey + 1,), dtype=torch.int32, device=device)
    _EXT.build_order_lookup(
        o_orderkey, o_custkey, o_orderdate_days,
        lo_days, hi_days,
        cust_nationid, max_custkey,
        order_custnation, order_keep, max_orderkey,
    )

    # Main fused pass over lineitem
    revenue = _EXT.q5_launcher(
        l_orderkey, l_suppkey, l_extendedprice, l_discount,
        order_custnation, order_keep, max_orderkey,
        supp_nationid, max_suppkey,
        num_nations,
    )

    # Sort by revenue desc, map back to n_name
    rev_cpu = revenue.cpu().tolist()
    names = nations_unique["n_name"].to_pandas().tolist()
    pairs = sorted(zip(names, rev_cpu), key=lambda x: x[1], reverse=True)
    out_names = [p[0] for p in pairs]
    out_rev = [p[1] for p in pairs]

    return cudf.DataFrame({
        "n_name": cudf.Series(out_names, dtype="object"),
        "revenue": cudf.Series(out_rev, dtype="float64"),
    })
