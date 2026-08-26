```python
import torch
import cudf
from typing import Tuple

_FZ = "24128,76232,65084,87816,83926,77556,20548,26231,43848,15126,91137,61265,98294,25782,17920,18426,98235,40081,84093,28577,55565,17183,54601,67897,22752,86284,18376,38607,45200,21756,29741,96765,23932,89360,29839,25989,28898,91068,72550,10390,18845,47770,82636,41367,76638,86198,81312,37126,39192,88424,72175,81426,53672,10445,42666,66864,66708,41248,48583,82276,18842,78890,49448,14089,38122,34425,79077,19849,43285,39861,66162,77610,13695,99543,83444,83041,12305,57665,68341,25003,57834,62878,49130,81096,18840,27700,23470,50412,21195,16021,76107,71954,68309,18119,98359,64544,10336,86379,27068,39736,98569,28915,24206,56529,57647,54917,42961,91110,63981,14922,36420,23006,67467,32754,30903,20260,31671,51798,72325,85816,68621,13955,36446,41766,68806,16725,15146,22744,35850,88086,51649,18270,52867,39972,96976,63792,11376,94898,13595,10516,90225,58943,39371,94945,28587,96576,57855,28488,26105,83933,25858,34322,44438,73171,30122,34102,22685,71256,78451,54364,13354,45375,40558,56458,28286,45266,47305,69399,83921,26233,11101,15371,69913,35942,15882,25631,24610,44165,99076,33786,70738,26653,14328,72305,62496,22152,10144,64147,48425,14663,21076,18799,30450,63089,81019,68893,24996,51200,51211,45692,92712,70466,79994,22437,25280,38935,71791,73134,56571,14060,19505,72425,56575,74351,68786,51650,20004,18383,76614,11634,18906,15765,41368,73241,76698,78567,97189,28545,76231,75691,22246,51061,90578,56691,68014,51103,94167,57047,14867,73520,15734,63435,25733,35474,24676,94627,53535,17879,15559,53268,59166,11928,59402,33282,45721,43933,68101,33515,36634,71286,19736,58058,55253,67473,41918,19515,36495,19430,22351,77191,91393,49156,50298,87501,18652,53179,18767,63193,23968,65164,68880,21286,72823,58470,67301,13394,31016,70372,67030,40604,24317,45748,39127,26065,77721,31029,31880,60576,24671,45549,13376,50016,33123,19769,22927,97789,46081,72151,15723,46136,51949,68100,96888,64528,14171,79777,28709,11489,25103,32213,78668,22245,15798,27156,37930,62971,21337,51622,67853,10567,38415,15455,58263,42029,60279,37125,56240,88190,50308,26859,64457,89091,82136,62377,36233,63837,58078,17043,30010,60099,28810,98025,29178,87343,73273,30469,64034,39516,86057,21309,90257,67875,40162,11356,73650,61810,72013,30431,22461,19512,13375,55307,30625,83849,68908,26689,96451,38193,46820,88885,84935,69035,83144,47537,56616,94983,48033,69952,25486,61547,27385,61860,58048,56910,16807,17871,35258,31387,35458,35576"
_FIXED_ZIPS = _FZ.split(",")


def _query_core(ss_store_sk: torch.Tensor, ss_sold_date_sk: torch.Tensor, ss_net_profit: torch.Tensor, d_date_sk: torch.Tensor, s_store_sk: torch.Tensor, s_store_name_id: torch.Tensor, s_zip2_id: torch.Tensor, valid_zip2_id: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    zm = torch.isin(s_zip2_id, valid_zip2_id)
    s_sk_f = s_store_sk[zm]
    s_name_f = s_store_name_id[zm]
    dm = torch.isin(ss_sold_date_sk, d_date_sk)
    ss_sk_f = ss_store_sk[dm]
    ss_np_f = ss_net_profit[dm]
    if s_sk_f.numel() == 0 or ss_sk_f.numel() == 0:
        return (torch.empty(0, dtype=torch.int32, device=ss_net_profit.device), torch.empty(0, dtype=ss_net_profit.dtype, device=ss_net_profit.device))
    si = torch.argsort(s_sk_f)
    sk_sorted = s_sk_f[si]
    name_sorted = s_name_f[si]
    pos = torch.searchsorted(sk_sorted, ss_sk_f)
    pc = torch.clamp(pos, max=sk_sorted.numel() - 1)
    found = sk_sorted[pc] == ss_sk_f
    mp = pc[found]
    profit = ss_np_f[found]
    name_id = name_sorted[mp]
    if name_id.numel() == 0:
        return (torch.empty(0, dtype=torch.int32, device=ss_net_profit.device), torch.empty(0, dtype=ss_net_profit.dtype, device=ss_net_profit.device))
    uniq, inv = torch.unique(name_id, return_inverse=True)
    sums = torch.zeros(uniq.numel(), dtype=profit.dtype, device=profit.device)
    sums.scatter_add_(0, inv, profit)
    return uniq.to(torch.int32), sums


def run_query(tables: dict[str, cudf.DataFrame], d_year_val: int = 1998, d_qoy_val: int = 2, pref_flag: str = "Y", cnt_threshold: int = 10, top_n: int = 100) -> cudf.DataFrame:
    """
    SQL: TPC-DS Q8 - SELECT s_store_name, sum(ss_net_profit) FROM store_sales, date_dim, store, V1
         WHERE ss_store_sk=s_store_sk AND ss_sold_date_sk=d_date_sk AND d_qoy=2 AND d_year=1998
         AND SUBSTR(s_zip,1,2)=SUBSTR(V1.ca_zip,1,2) GROUP BY s_store_name ORDER BY s_store_name LIMIT 100;
    Description: TPC-DS Query 8 implementation.
    Params:
        d_year_val (int): year filter.
        d_qoy_val (int): qoy filter.
        pref_flag (str): preferred-customer flag.
        cnt_threshold (int): HAVING count(*) > threshold.
        top_n (int): LIMIT.
    """
    df_store_sales = tables["store_sales"]
    df_date_dim = tables["date_dim"]
    df_store = tables["store"]
    df_customer_address = tables["customer_address"]
    df_customer = tables["customer"]

    fixed_zips_series = cudf.Series(_FIXED_ZIPS, dtype="object")
    ca_zip_full = df_customer_address["ca_zip"].fillna("")
    ca_zip5 = ca_zip_full.str.slice(0, 5)
    ca_addr_sk = df_customer_address["ca_address_sk"]

    side_a_mask = ca_zip5.isin(fixed_zips_series)
    side_a_zip5 = ca_zip5[side_a_mask].dropna().drop_duplicates()

    pref_cust = df_customer[df_customer["c_preferred_cust_flag"] == pref_flag][["c_current_addr_sk"]]
    ca_for_join = cudf.DataFrame({"ca_address_sk": ca_addr_sk, "ca_zip5": ca_zip5})
    joined_b = ca_for_join.merge(pref_cust, left_on="ca_address_sk", right_on="c_current_addr_sk")
    grp = joined_b.groupby("ca_zip5").size().reset_index()
    grp.columns = ["ca_zip5", "cnt"]
    side_b_zip5 = grp[grp["cnt"] > cnt_threshold]["ca_zip5"]

    a_df = cudf.DataFrame({"zip5": side_a_zip5}).drop_duplicates()
    b_df = cudf.DataFrame({"zip5": side_b_zip5}).drop_duplicates()
    valid_zip5_df = a_df.merge(b_df, on="zip5")
    valid_zip2 = valid_zip5_df["zip5"].str.slice(0, 2).drop_duplicates().reset_index(drop=True)

    dd_mask = (df_date_dim["d_year"] == d_year_val) & (df_date_dim["d_qoy"] == d_qoy_val)
    d_date_sk_series = df_date_dim[dd_mask]["d_date_sk"]

    s_zip2 = df_store["s_zip"].fillna("").str.slice(0, 2)
    s_store_name = df_store["s_store_name"].fillna("")

    zip2_vocab = cudf.concat([s_zip2, valid_zip2]).drop_duplicates().reset_index(drop=True)
    zip2_map = cudf.DataFrame({"zip2": zip2_vocab, "zip2_id": cudf.Series(range(len(zip2_vocab)), dtype="int32")})

    store_df = cudf.DataFrame({"s_store_sk": df_store["s_store_sk"], "s_store_name": s_store_name, "s_zip2": s_zip2})
    store_df = store_df.merge(zip2_map, left_on="s_zip2", right_on="zip2", how="left")

    valid_zip2_df = cudf.DataFrame({"zip2": valid_zip2}).merge(zip2_map, on="zip2", how="left")

    name_vocab = s_store_name.drop_duplicates().reset_index(drop=True)
    name_map = cudf.DataFrame({"s_store_name": name_vocab, "name_id": cudf.Series(range(len(name_vocab)), dtype="int32")})
    store_df = store_df.merge(name_map, on="s_store_name", how="left")

    ss_store_sk_t = torch.as_tensor(df_store_sales["ss_store_sk"].fillna(-1).astype("int64").to_cupy())
    ss_sold_date_sk_t = torch.as_tensor(df_store_sales["ss_sold_date_sk"].fillna(-1).astype("int64").to_cupy())
    ss_net_profit_t = torch.as_tensor(df_store_sales["ss_net_profit"].fillna(0).astype("float64").to_cupy(), dtype=torch.float64)
    d_date_sk_t = torch.as_tensor(d_date_sk_series.astype("int64").to_cupy())
    s_store_sk_t = torch.as_tensor(store_df["s_store_sk"].astype("int64").to_cupy())
    s_store_name_id_t = torch.as_tensor(store_df["name_id"].fillna(-1).astype("int32").to_cupy())
    s_zip2_id_t = torch.as_tensor(store_df["zip2_id"].fillna(-1).astype("int32").to_cupy())
    valid_zip2_id_t = torch.as_tensor(valid_zip2_df["zip2_id"].fillna(-1).astype("int32").to_cupy())

    name_ids_t, sums_t = _query_core(ss_store_sk_t, ss_sold_date_sk_t, ss_net_profit_t, d_date_sk_t, s
