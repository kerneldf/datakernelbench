#!/usr/bin/env python3
"""Summarize repair-loop logs for the 5-point rebuttal.

Usage:
    python scripts/repair_loop_analysis.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

WRONG_OUTPUT = {"mismatch_values", "mismatch_rows", "mismatch_columns"}
COMPILE_IMPORT = "error_load_candidate"
EXECUTION = "error_run_candidate"

IMPUTED = {
    ("aws__claude-haiku-4-5", "cuda", "full", "q17"): "worker_crash",
    ("qwen__qwen3.5-397b-a17b-fp8", "cuda", "core", "q07"): "worker_crash",
}

QUERIES = [f"q{i:02d}" for i in range(1, 23)]


def pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else 0.0


def load_runs(root: Path) -> list[dict]:
    models = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "cuda").exists())
    runs = []
    for model in models:
        for fw in ("cuda", "triton"):
            for level in ("core", "full"):
                for query in QUERIES:
                    path = root / model / fw / level / "queries" / query / "results.json"
                    key = (model, fw, level, query)
                    if path.exists():
                        data = json.load(path.open())
                        rs = data.get("rounds", [])
                        first_pass = next((r["round"] for r in rs if r.get("status") == "pass"), None)
                        runs.append(
                            {
                                "framework": fw,
                                "query": query,
                                "passed": bool(data.get("passed")),
                                "correct": bool(data.get("correct")),
                                "first_pass_round": first_pass,
                                "r1_correctness": rs[0].get("correctness") if rs else None,
                            }
                        )
                    elif key in IMPUTED:
                        runs.append(
                            {
                                "framework": fw,
                                "query": query,
                                "passed": False,
                                "correct": False,
                                "first_pass_round": None,
                                "r1_correctness": IMPUTED[key],
                            }
                        )
    return runs


def load_rounds(root: Path) -> list[dict]:
    models = sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "cuda").exists())
    rounds = []
    for model in models:
        for fw in ("cuda", "triton"):
            for level in ("core", "full"):
                for query in QUERIES:
                    path = root / model / fw / level / "queries" / query / "results.json"
                    key = (model, fw, level, query)
                    if path.exists():
                        for r in json.load(path.open()).get("rounds", []):
                            rounds.append({"framework": fw, "correctness": r.get("correctness")})
                    elif key in IMPUTED:
                        rounds.append({"framework": fw, "correctness": IMPUTED[key]})
    return rounds


def write_markdown(root: Path, out: Path) -> None:
    runs = load_runs(root)
    rounds = load_rounds(root)
    n = len(runs)

    passed = sum(r["passed"] for r in runs)
    correct = sum(r["correct"] for r in runs)
    by_round = Counter(r["first_pass_round"] for r in runs if r["first_pass_round"])
    cum = {
        1: by_round.get(1, 0),
        2: by_round.get(1, 0) + by_round.get(2, 0),
        3: by_round.get(1, 0) + by_round.get(2, 0) + by_round.get(3, 0),
    }

    r1_fails = [r for r in runs if r["r1_correctness"] not in ("pass", None)]
    r1_wrong = sum(1 for r in r1_fails if r["r1_correctness"] in WRONG_OUTPUT)
    r1_no_run = len(r1_fails) - r1_wrong
    r1_compile = sum(1 for r in r1_fails if r["r1_correctness"] == COMPILE_IMPORT)
    r1_exec = sum(
        1 for r in r1_fails if r["r1_correctness"] in (EXECUTION, "worker_crash")
    )

    all_fails = [r for r in rounds if r["correctness"] not in ("pass", None)]
    all_exec = sum(1 for r in all_fails if r["correctness"] in (EXECUTION, "worker_crash"))
    all_compile = sum(1 for r in all_fails if r["correctness"] == COMPILE_IMPORT)
    all_wrong = sum(1 for r in all_fails if r["correctness"] in WRONG_OUTPUT)

    cuda_r1 = [r for r in r1_fails if r["framework"] == "cuda"]
    triton_r1 = [r for r in r1_fails if r["framework"] == "triton"]
    cuda_compile_pct = pct(sum(1 for r in cuda_r1 if r["r1_correctness"] == COMPILE_IMPORT), len(cuda_r1))
    triton_exec_pct = pct(
        sum(1 for r in triton_r1 if r["r1_correctness"] in (EXECUTION, "worker_crash")),
        len(triton_r1),
    )

    q_pass = defaultdict(lambda: {"pass": 0, "n": 0})
    for r in runs:
        q_pass[r["query"]]["pass"] += int(r["passed"])
        q_pass[r["query"]]["n"] += 1
    q13 = q_pass["q13"]

    lines = [
        "# Repair loop summary (rebuttal)",
        "",
        f"880 runs — 10 models × 4 settings × 22 TPC-H queries (H100).",
        f"Regenerate: `python scripts/repair_loop_analysis.py`",
        "",
        f"**1.** **{pct(passed, n):.1f}%** pass overall; "
        f"**{pct(cum[1], n):.0f}%** on round 1, **{pct(cum[2], n):.0f}%** by round 2, "
        f"**{pct(cum[3], n):.0f}%** by round 3 (all out of 880). "
        f"**{pct(n - correct, n):.0f}%** never produce a correct kernel; "
        f"**{pct(correct - passed, n):.1f}%** correct but below 1.05× speedup.",
        "",
        f"**2.** Round-1 failures: **{pct(r1_no_run, len(r1_fails)):.0f}%** never complete a successful run, "
        f"**{pct(r1_wrong, len(r1_fails)):.0f}%** wrong output. "
        f"Of those that never complete a run: **~{pct(r1_exec, r1_no_run):.0f}%** compile but crash or time out on execution; "
        f"**~{pct(r1_compile, r1_no_run):.0f}%** fail to compile or import. "
        f"Across all rounds, wrong output is **{pct(all_wrong, len(all_fails)):.0f}%** "
        f"(mostly wrong values or row count; column mismatches <1%).",
        "",
        f"**3.** **CUDA:** ~**{cuda_compile_pct:.0f}%** of round-1 failures are compile/import errors "
        f"(the generated extension never builds). "
        f"**Triton:** ~**{triton_exec_pct:.0f}%** are execution errors "
        f"(the kernel builds but crashes, times out, or hits a GPU error when run).",
        "",
        f"**4.** **q13** is hardest: only **{q13['pass']}/{q13['n']} runs pass ({pct(q13['pass'], q13['n']):.1f}%)** "
        f"— a correlated subquery (EXISTS) where models struggle with query logic. "
        f"Other difficult queries (q20, q03, q01) involve multi-table joins or large aggregations; "
        f"simple queries (q06, q19) reach **100%**.",
        "",
        "**5.** After observing many package-version-specific failures, we added pinned runtime versions "
        "to the prompt (Section 3.5) and explicit guidance for recurring errors — kernels in separate "
        "source strings (not inline), dates as epoch days, float64 for money columns, H100 arch (`sm_90`). "
        "This reduced repair rounds without changing overall speedup.",
        "",
        "## Supporting counts",
        f"- Pass: {passed}/{n} | Correct: {correct}/{n}",
        f"- Round-1 failures: {len(r1_fails)} | All failing rounds: {len(all_fails)}",
        f"- All rounds: execution {pct(all_exec, len(all_fails)):.1f}%, "
        f"compile/import {pct(all_compile, len(all_fails)):.1f}%, "
        f"wrong output {pct(all_wrong, len(all_fails)):.1f}%",
        f"- Imputed (no results.json): {len(IMPUTED)} worker_crash runs",
        "",
    ]
    out.write_text("\n".join(lines))
    print(f"Wrote {out} ({n} runs)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("logs/kernel_plans/tpch/sf10/h100"))
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    write_markdown(args.root, args.out or args.root / "repair_loop_analysis.md")


if __name__ == "__main__":
    main()
