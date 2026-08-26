import os
import tempfile
import numpy as np
import torch
from torch.utils.cpp_extension import load
import cudf

_CUDA_SOURCE = r'''
#include <torch/extension.h>
#define BLOCK_SIZE 1024
__global__ void q7_kernel(const int32_t* g, const double* v, double* out, long n) {
    __shared__ double sh[BLOCK_SIZE];
    long i = blockIdx.x*BLOCK_SIZE + threadIdx.x;
    double my = 0.0;
    if(i<n){ int32_t gg=g[i]; if(gg>=0&&gg<8) my=v[i]; }
    sh[threadIdx.x]=my;
    for(int s=BLOCK_SIZE/2;s>0;s>>=1){ __syncthreads(); if(threadIdx.x<s) sh[threadIdx.x]+=sh[threadIdx.x+s]; }
    if(threadIdx.x==0) atomicAdd(out+blockIdx.x*8, sh[0]+sh[1]+sh[2]+sh[3]+sh[4]+sh[5]+sh[6]+sh[7]);
}
torch::Tensor q7_launcher(torch::Tensor g, torch::Tensor v){
    TORCH_CHECK(g.is_cuda()&&v.is_cuda()); TORCH_CHECK(g.scalar_type()==torch::kInt32); TORCH_CHECK(v.scalar_type()==torch::kFloat64);
    g=g.contiguous(); v=v.contiguous(); long n=g.numel(); auto out=torch::zeros({8},v.options());
    int B=(n+BLOCK_SIZE-1)/BLOCK_SIZE; int tB=BLOCK_SIZE/8;
    q7_kernel<<<B,tB>>>(g.data_ptr<int32_t>(),v.data_ptr<double>(),out.data_ptr<double>(),n);
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){ m.def("q7_launcher",&q7_launcher,"Q7 agg"); }
'''

def _load_cuda():
    d=tempfile.mkdtemp(prefix="q7_"); p=os.path.join(d,"k.cu"); os.makedirs(os.path.join(d,"b"),exist_ok=True)
    with open(p,"w") as f: f.write(_CUDA_SOURCE)
    return load(name="q7_cuda",sources=[p],extra_cflags=["-O3"],extra_cuda_cflags=["-O3","-arch=sm_90"],with_cuda=True,build_directory=os.path.join(d,"b"))
_EXT=_load_cuda()

def run_query(tables:dict, nation_a:str="FRANCE", nation_b:str="GERMANY", shipdate_lo:str="1995-01-01", shipdate_hi:str="1996-12-31")->cudf.DataFrame:
    """SQL Q7: shipping revenue between two nations by year."""
    import pandas as pd
    df_sup, df_li, df_ord, df_cust, df_nat = tables["supplier"], tables["lineitem"], tables["orders"], tables["customer"], tables["nation"]
    ns=df_nat[df_nat["n_name"].isin([nation_a,nation_b])][["n_nationkey","n_name"]]
    sup=df_sup[["s_suppkey","s_nationkey"]].merge(ns.rename(columns={"n_nationkey":"s_nationkey","n_name":"supp_nation"}),on="s_nationkey")
    cust=df_cust[["c_custkey","c_nationkey"]].merge(ns.rename(columns={"n_nationkey":"c_nationkey","n_name":"cust_nation"}),on="c_nationkey")
    li=df_li[["l_orderkey","l_suppkey","l_shipdate","l_extendedprice","l_discount"]].merge(sup[["s_suppkey","supp_nation"]],left_on="l_suppkey",right_on="s_suppkey")
    oc=df_ord[["o_orderkey","o_custkey"]].merge(cust[["c_custkey","cust_nation"]],left_on="o_custkey",right_on="c_custkey")
    j=li.merge(oc[["o_orderkey","cust_nation"]],left_on="l_orderkey",right_on="o_orderkey")
    j=j[((j["supp_nation"]==nation_a)&(j["cust_nation"]==nation_b))|((j["supp_nation"]==nation_b)&(j["cust_nation"]==nation_a))]
    supp_c=(j["supp_nation"]==nation_b).astype("int32"); cust_c=(j["cust_nation"]==nation_b).astype("int32")
    ship_d=((j["l_shipdate"].astype("int64")//86400).astype("int32"))
    lo_d=int(pd.to_datetime(shipdate_lo).timestamp()//86400); hi_d=int(pd.to_datetime(shipdate_hi).timestamp()//86400)
    g=(ship_d>=lo_d)&(ship_d<=hi_d)
    supp_c = supp_c[g].reset_index(drop=True)
    cust_c = cust_c[g].reset_index(drop=True)
    ship_d = ship_d[g].reset_index(drop=True)
    price = (j["l_extendedprice"][g] * (1.0 - j["l_discount"][g])).astype("float64").reset_index(drop=True)
    supp_np = supp_c.to_cupy().get()
    cust_np = cust_c.to_cupy().get()
    ship_np = ship_d.to_cupy().get()
    price_np = price.to_cupy().get()
    days=torch.as_tensor(ship_np, dtype=torch.int64, device="cuda")
    era=torch.where(days>=0,days,days-146096)//146097
    doe=(days-era*146097).to(torch.int64)
    yoe=(doe-doe//1460+doe//36524-doe//146096)//365
    y=yoe+era*400
    doy=doe-(365*yoe+yoe//4-yoe//100)
    mp=(5*doy+2)//153
    m=torch.where(mp<10,mp+3,mp-9)
    yr=torch.where(m<=2,y+1,y).to(torch.int32)
    key=supp_np.astype(np.int64)*4 + cust_np.astype(np.int64)*2 + (yr.cpu().numpy()-1995)
    key_t=torch.as_tensor(key, dtype=torch.int32, device="cuda")
    vol_t=torch.as_tensor(price_np, dtype=torch.float64, device="cuda")
    res=_EXT.q7_launcher(key_t,vol_t).cpu()
    out_supp=torch.tensor([0,0,1,1,0,0,1,1], dtype=torch.int32)
    out_cust=torch.tensor([1,1,0,0,1,1,0,0], dtype=torch.int32)
    out_yr=torch.tensor([1995,1996,1995,1996,1995,1996,1995,1996], dtype=torch.int32)
    valid=((out_supp==0)&(out_cust==1))|((out_supp==1)&(out_cust==0))
    valid&=res>0
    sn=[nation_a if v==0 else nation_b for v in out_supp[valid].numpy()]
    cn=[nation_a if v==0 else nation_b for v in out_cust[valid].numpy()]
    return cudf.DataFrame({"supp_nation":cudf.Series(sn),"cust_nation":cudf.Series(cn),"l_year":cudf.Series(out_yr[valid].numpy()),"revenue":cudf.Series(res[valid].numpy())})
