#!/usr/bin/env python3
"""Summarize kernel-plan vs baseline differences for the speedup rebuttal.

Paired comparison of GPT-5.5 CUDA full vs Torch baselines on TPC-H SF10 H100,
plus Sirius / choke-point context. Regenerates short rebuttal markdown.

Usage:
    python scripts/speedup_plan_analysis.py
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

QUERIES = [f"q{i:02d}" for i in range(1, 23)]
TOP_MODEL = "azure/gpt-5.5"
TOP_TAG = "azure__gpt-5.5"

# Post-submission Fig. 3: queries by #tables referenced.
FIG3_BY_N_TABLES = {
    1: ["q01", "q06"],
    2: ["q04", "q12", "q13", "q14", "q15", "q17", "q19", "q22"],
    3: ["q03", "q11", "q18"],
    4: ["q10", "q16", "q21"],
    5: ["q02", "q07", "q20"],
    6: ["q05", "q09"],
    7: ["q08"],
}


def geo_mean(vals: pd.Series) -> float:
    vals = vals.astype(float)
    vals = vals[vals > 0]
    return float(np.exp(np.log(vals).mean())) if len(vals) else float("nan")


def merge_count(path: Path) -> int:
    return path.read_text().count(".merge(")


def has_unique_scatter(text: str) -> bool:
    return bool(re.search(r"torch\.unique|scatter_add_", text))


def is_hybrid_string_cuda(text: str) -> bool:
    """cuDF retains some host/DataFrame work; numeric hot path is custom CUDA."""
    m = re.search(r"Description:\s*(.*?)\n\s*Params:", text, re.S)
    d = (m.group(1) if m else text).lower()
    if "cudf" not in d:
        return False
    if not re.search(r"cuda|hand-written", d):
        return False
    # Exclude pure column-access + CUDA scan (e.g. Q6).
    if re.search(r"cudf is used only for column access", d):
        return False
    return True


def load_chokepoint_signs(path: Path) -> tuple[int, int, bool]:
    """Return (#LLMs, #LLMs with negative rho, Sirius positive?)."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    llms = [r for r in rows if r["kind"] == "llm"]
    sirius = next(r for r in rows if r["kind"] == "sirius")
    n_neg = sum(1 for r in llms if float(r["spearman_rho"]) < 0)
    return len(llms), n_neg, float(sirius["spearman_rho"]) > 0


def write_markdown(
    timing_csv: Path,
    kernel_root: Path,
    baseline_dir: Path,
    chokepoint_csv: Path,
    out: Path,
) -> None:
    df = pd.read_csv(timing_csv)
    h = df[(df["scale_factor"] == 10.0) & (df["gpu"] == "h100")].copy()

    g = h[
        (h["model"] == TOP_MODEL)
        & (h["framework"] == "cuda")
        & (h["level"] == "full")
        & (h["functional_correctness_pass"] == True)  # noqa: E712
    ].set_index("query_id")
    bc = h[h["model"] == "baseline_torch_compile"].set_index("query_id")
    si = h[h["model"] == "sirius"].set_index("query_id")
    su = g["speedup_vs_torch_compile"]

    # Paired pattern counts over all 22 queries
    n_hybrid = 0
    n_drop_unique = 0
    for q in QUERIES:
        bt = (baseline_dir / f"{q}.py").read_text()
        kt = (kernel_root / TOP_TAG / "cuda" / "full" / f"{q}.py").read_text()
        if is_hybrid_string_cuda(kt):
            n_hybrid += 1
        if has_unique_scatter(bt) and not has_unique_scatter(kt):
            n_drop_unique += 1

    # Q14 peer contrast
    peer_tags = {
        "aws__claude-opus-4-7": "aws/claude-opus-4-7",
        "aws__claude-sonnet-4-6": "aws/claude-sonnet-4-6",
    }
    q14_peer_sus = []
    for tag, model in peer_tags.items():
        p = kernel_root / tag / "cuda" / "full" / "q14.py"
        row = h[
            (h["model"] == model)
            & (h["framework"] == "cuda")
            & (h["level"] == "full")
            & (h["query_id"] == "q14")
        ]
        if not p.exists() or row.empty or not bool(row.iloc[0]["functional_correctness_pass"]):
            continue
        if merge_count(p) > 0:
            q14_peer_sus.append(float(row.iloc[0]["speedup_vs_torch_compile"]))
    peer_mean = float(np.mean(q14_peer_sus)) if q14_peer_sus else float("nan")

    # Fig. 3 wins vs Sirius
    le3 = [q for n, qs in FIG3_BY_N_TABLES.items() if n <= 3 for q in qs]
    gt3 = [q for n, qs in FIG3_BY_N_TABLES.items() if n > 3 for q in qs]
    win = lambda qs: sum(1 for q in qs if g.loc[q, "time_median_ms"] < si.loc[q, "time_median_ms"])
    win_le3, win_gt3 = win(le3), win(gt3)

    n_llm, n_neg, sirius_pos = load_chokepoint_signs(chokepoint_csv)
    sirius_dir = "positive" if sirius_pos else "negative"

    lines = [
        "# Speedup / plan analysis (rebuttal)",
        "",
        "We compared the **GPT-5.5 CUDA-full implementations** with their compiled "
        f"**TorchPlan baselines** across all 22 TPC-H queries on H100 at SF10 "
        f"(geo **{geo_mean(su):.2f}×** vs torch.compile).",
        "Regenerate: `python scripts/speedup_plan_analysis.py`",
        "",
        "**1.** **Kernel fusion.** A recurring source of speedup is combining "
        "filtering, projection, and aggregation into one or a few coalesced GPU "
        "passes, avoiding the TorchPlan’s intermediate masks, gathers, and "
        "temporary tensors.",
        "",
        f"**2.** **Query execution strategy.** The largest gains involve changes "
        f"beyond individual kernels. On **Q14**, instead of joining `lineitem` with "
        f"`part`, GPT-5.5 precomputes the small part-side promo flags and probes "
        f"them while scanning `lineitem`, avoiding a materialized join; this reaches "
        f"**{su.loc['q14']:.1f}×**. Other CUDA-full implementations that retain the "
        f"cuDF merge remain near **{peer_mean:.2f}×**.",
        "",
        f"**3.** **Hybrid cuDF/CUDA execution.** In **{n_hybrid}/22** implementations, "
        f"cuDF handles string or DataFrame operations, while generated CUDA kernels "
        f"optimize the numeric hot path. This suggests that the strongest plans "
        f"specialize suitable operations rather than replacing the entire "
        f"data-processing stack.",
        "",
        f"**4.** **Aggregation strategy.** In **{n_drop_unique}/22** queries, the "
        f"generated implementation replaces the TorchPlan’s `torch.unique` / "
        f"`scatter_add` group-by path with a fused CUDA aggregation, providing "
        f"another recurring source of improvement.",
        "",
        f"**5.** **Query complexity.** GPT-5.5 is faster than Sirius on "
        f"**{win_le3}/{len(le3)}** queries referencing at most three tables, but only "
        f"**{win_gt3}/{len(gt3)}** queries referencing more than three tables, "
        f"although GPT-5.5 remains faster overall "
        f"(**{g['time_median_ms'].mean():.0f}** vs **{si['time_median_ms'].mean():.0f}** vs "
        f"Torch compile **{bc['time_median_ms'].mean():.0f}** ms). "
        f"Appendix C shows a consistent pattern: all **{n_llm} LLMs** have a "
        f"**negative** Spearman correlation between choke-point coverage and "
        f"speedup, while Sirius has a **{sirius_dir}** correlation. Thus, generated "
        f"kernels are strongest on narrower query structures, whereas Sirius becomes "
        f"relatively more competitive as relational complexity increases.",
        "",
        "## Supporting counts",
        f"- Geo speedup vs torch.compile: {geo_mean(su):.2f}×",
        f"- Hybrid cuDF/CUDA: {n_hybrid}/22",
        f"- Drop unique/scatter: {n_drop_unique}/22",
        f"- Q14 peers keeping merge: mean {peer_mean:.2f}×",
        f"- Fig. 3: ≤3 tables {win_le3}/{len(le3)}; >3 tables {win_gt3}/{len(gt3)}",
        f"- Choke-point: {n_neg}/{n_llm} LLMs negative; Sirius {sirius_dir}",
        "",
    ]
    out.write_text("\n".join(lines))
    print(f"Wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timing", type=Path, default=Path("results/query_timing_tpch.csv"))
    p.add_argument(
        "--kernel-root",
        type=Path,
        default=Path("outputs/kernel_plans/tpch/sf10/h100"),
    )
    p.add_argument("--baseline", type=Path, default=Path("outputs/baseline/tpch"))
    p.add_argument(
        "--chokepoint",
        type=Path,
        default=Path(
            "results/analysis/chokepoint_coverage_correlation_tpch_sf10_h100.csv"
        ),
    )
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    out = args.out or args.kernel_root / "speedup_plan_analysis.md"
    write_markdown(
        args.timing, args.kernel_root, args.baseline, args.chokepoint, out
    )


if __name__ == "__main__":
    main()
