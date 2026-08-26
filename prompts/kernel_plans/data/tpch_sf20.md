<DATA_CHARACTERISTICS>

**Benchmark:** `tpch`  
**Table count:** 8  
**Tables:** `customer`, `lineitem`, `nation`, `orders`, `part`, `partsupp`, `region`, `supplier`

### Column dtypes
- **datetime64[s]:** `lineitem.l_shipdate`, `lineitem.l_commitdate`, `lineitem.l_receiptdate`, `orders.o_orderdate`
- **float64:** `customer.c_acctbal`, `lineitem.l_quantity`, `lineitem.l_extendedprice`, `lineitem.l_discount`, `lineitem.l_tax`, `orders.o_totalprice`, `part.p_retailprice`, `partsupp.ps_supplycost`, `supplier.s_acctbal`
- **int64:** `customer.c_custkey`, `customer.c_nationkey`, `lineitem.l_orderkey`, `lineitem.l_partkey`, `lineitem.l_suppkey`, `lineitem.l_linenumber`, `nation.n_nationkey`, `nation.n_regionkey`, `orders.o_orderkey`, `orders.o_custkey`, `orders.o_shippriority`, `part.p_partkey`, `part.p_size`, `partsupp.ps_partkey`, `partsupp.ps_suppkey`, `partsupp.ps_availqty`, `region.r_regionkey`, `supplier.s_suppkey`, `supplier.s_nationkey`
- **object:** `customer.c_name`, `customer.c_address`, `customer.c_phone`, `customer.c_mktsegment`, `customer.c_comment`, `lineitem.l_returnflag`, `lineitem.l_linestatus`, `lineitem.l_shipinstruct`, `lineitem.l_shipmode`, `lineitem.l_comment`, `nation.n_name`, `nation.n_comment`, `orders.o_orderstatus`, `orders.o_orderpriority`, `orders.o_clerk`, `orders.o_comment`, `part.p_name`, `part.p_mfgr`, `part.p_brand`, `part.p_type`, `part.p_container`, `part.p_comment`, `partsupp.ps_comment`, `region.r_name`, `region.r_comment`, `supplier.s_name`, `supplier.s_address`, `supplier.s_phone`, `supplier.s_comment`

**Scale factor:** 20  
**Approx. in-memory size:** ~25 GB (all tables as loaded for `run_query`; compare to GPU HBM)

### Row counts
| table | rows |
|-------|------|
| `customer` | 3,000,000 |
| `lineitem` | 119,994,608 |
| `nation` | 25 |
| `orders` | 30,000,000 |
| `part` | 4,000,000 |
| `partsupp` | 16,000,000 |
| `region` | 5 |
| `supplier` | 200,000 |
| **total** | 173,194,638 |

</DATA_CHARACTERISTICS>
