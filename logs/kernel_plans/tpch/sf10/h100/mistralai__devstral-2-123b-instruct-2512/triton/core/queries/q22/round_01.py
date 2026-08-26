import os
import tempfile
import importlib.util
import linecache
import torch
import triton
import cudf
from typing import Tuple

_KERNEL_SOURCE = r'''
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": bs}, num_warps=w, num_stages=s)
        for bs in [1024, 2048, 4096, 8192]
        for w in [4, 8]
        for s in [2, 4]
    ],
    key=["n_elements"],
    reset_to_zero=["out_ptr"],
)
@triton.jit
def _q22_kernel(
    c_custkey_ptr, c_acctbal_ptr, cntrycode_ptr, in_mask_ptr,
    in_mask_t, o_custkey_ptr, avg_val_ptr, agg_out_ptr,
    n_elements, n_groups,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_base = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_base < n_elements

    cuckey = tl.load(c_custkey_ptr + offs_base, mask=mask, other=-1)
    acctbal = tl.load(c_acctbal_ptr + offs_base, mask=mask, other=0.0)
    code = tl.load(cntrycode_ptr + offs_base, mask=mask, other=0)
    in_mask = tl.load(in_mask_ptr + offs_base, mask=mask, other=in_mask_t)

    keep = mask & (in_mask) & (acctbal > 0.0)
    anykeep = tl.any(keep)

    neg = -1
    okptr = o_custkey_ptr + tl.arange(0, BLOCK_SIZE)
    sstring = tl.load(okptr, mask=tl.arange(0, BLOCK_SIZE) < tl.numel(0, okptr.shape), other=neg)
    pos, ok = triton.libc.TRITON_CUDA.NEG_INF.find(sstring, cuckey)

    keep = keep & (~ok)
    keep = keep & (acctbal >= tl.load(avg_val_ptr))

    sid = tl.where(keep, code, 0)
    bal = tl.where(keep, acctbal, 0.0)

    for i in range(n_groups):
        sid_i = (sid == i)
        count = tl summing(lane, triton.lang.pages(256, 16, 16))
        tl.atomic_add(agg_out_ptr + 2*i, (Lane * triton.lang.acc.zero)(count & sid_i))
        tl.atomic_add(agg_out_ptr + 2*i + 1, (Lane * triton.lang.acc.zero)(tl.sum(bal) & sid_i))

def _launch(
    c_custkey_t: torch.Tensor,
    c_acctbal_t: torch.Tensor,
    cntrycode_t: torch.Tensor,
    in_mask_t: torch.Tensor,
    o_custkey_t: torch.Tensor,
    avg_val_t: torch.Tensor,
    n_groups: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = c_custkey_t.numel()
    agg_out = torch.zeros(2 * n_groups, dtype=torch.float64, device=c_custkey_t.device)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _K._q22_kernel[grid](c_custkey_t, c_acctbal_t, cntrycode_t, in_mask_t, in_mask_t[0],
                         o_custkey_t, avg_val_t, agg_out, n, n_groups)
    return agg_out[:n_groups], agg_out[n_groups:]

def _load_kernels():
    tmpdir = tempfile.mkdtemp(prefix="q22_triton_")
    path = os.path.join(tmpdir, "_q22_kernels.py")
    with open(path, "w") as f:
        f.write(_KERNEL_SOURCE)
    linecache.checkcache(path)
    spec = importlib.util.spec_from_file_location("_q22_kernels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_K = _load_kernels()

def _query_core(
    c_custkey: torch.Tensor,
    c_acctbal: torch.Tensor,
    cntrycode: torch.Tensor,
    in_cntrycode_mask: torch.Tensor,
    o_custkey_unique: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    avg_mask = in_cntrycode_mask & (c_acctbal > 0.0)
    avg_val = torch.sum(c_acctbal[avg_mask]) / torch.sum(avg_mask.to(torch.float64))

    n_groups = 7
    agg_out_val = torch.zeros(n_groups, dtype=torch.float64, device=c_custkey.device)

    cntry_out, cnt_out, tot_out = _launch(c_custkey, c_acctbal, cntrycode,
                                           in_cntrycode_mask, o_custkey_unique,
                                           avg_val, n_groups)

    ord_idx = cntry_out.argsort()
    return cntry_out, cnt_out, tot_out
