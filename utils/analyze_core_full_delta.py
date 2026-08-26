"""
Compute full − core suite speedup delta per model and framework.

Model order follows the compact main leaderboard (best config ranking).
Reads full leaderboard for both levels.

Run from repo root::

    poetry run python utils/analyze_core_full_delta.py
    poetry run python utils/analyze_core_full_delta.py --benchmark tpch --gpu h100 --scale-factor 10

Writes per-model CSV plus a transposed summary CSV under ``results/ablation/``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kernel_plans.utils import sf_tag

FRAMEWORKS = ("cuda", "triton")
METRIC = "overall_speedup_vs_torch_compile"
TOP_N = 5

OUTPUT_COLUMNS = [
    "rank",
    "model",
    "model_type",
    "best_framework",
    "best_level",
    "best_overall_speedup_vs_torch_compile",
    "cuda_core",
    "cuda_full",
    "cuda_delta_full_minus_core",
    "triton_core",
    "triton_full",
    "triton_delta_full_minus_core",
]

SUMMARY_COLUMNS = [
    "tier",
    "cuda_mean_delta_full_minus_core",
    "triton_mean_delta_full_minus_core",
]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def parse_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def lookup(
    index: dict[tuple[str, str, str], dict],
    model: str,
    framework: str,
    level: str,
) -> dict | None:
    return index.get((model, framework, level))


def compute_delta(full: float | None, core: float | None) -> float | None:
    if full is None or core is None:
        return None
    return round(full - core, 3)


def analyze_core_full_delta(
    *,
    benchmark: str,
    gpu: str,
    scale_factor: float,
    results_dir: Path,
) -> Path:
    sf = sf_tag(scale_factor)
    compact_path = results_dir / "leaderboards-compact" / f"{benchmark}_{sf}_{gpu}.csv"
    full_path = results_dir / "leaderboards" / f"{benchmark}_{sf}_{gpu}.csv"

    compact_rows = read_csv(compact_path)
    full_rows = read_csv(full_path)

    index = {
        (r["model"], r["framework"], r["level"]): r
        for r in full_rows
        if r.get("run_kind") == "model"
    }

    out_rows: list[dict] = []
    for compact in compact_rows:
        model = compact["model"]
        row: dict = {
            "rank": compact["rank"],
            "model": model,
            "model_type": compact.get("model_type", ""),
            "best_framework": compact["framework"],
            "best_level": compact["level"],
            "best_overall_speedup_vs_torch_compile": compact[METRIC],
        }

        for fw in FRAMEWORKS:
            core_row = lookup(index, model, fw, "core")
            full_row = lookup(index, model, fw, "full")
            core = parse_float(core_row[METRIC] if core_row else None)
            full = parse_float(full_row[METRIC] if full_row else None)
            delta = compute_delta(full, core)

            row[f"{fw}_core"] = "" if core is None else core
            row[f"{fw}_full"] = "" if full is None else full
            row[f"{fw}_delta_full_minus_core"] = "" if delta is None else delta

        out_rows.append(row)

    out_path = results_dir / "ablation" / f"core_full_delta_{benchmark}_{gpu}_{sf}.csv"
    write_csv(out_path, out_rows)
    return out_path


def mean_delta(rows: list[dict], framework: str) -> float | None:
    key = f"{framework}_delta_full_minus_core"
    values = [float(r[key]) for r in rows if r.get(key) not in (None, "")]
    if not values:
        return None
    return round(sum(values) / len(values), 3)


def summarize_tiers(rows: list[dict], *, top_n: int = TOP_N) -> list[dict]:
    tiers = (
        ("top5", rows[:top_n]),
        ("bottom5", rows[top_n:]),
    )
    summary: list[dict] = []
    for tier_name, tier_rows in tiers:
        summary.append(
            {
                "tier": tier_name,
                "cuda_mean_delta_full_minus_core": mean_delta(tier_rows, "cuda"),
                "triton_mean_delta_full_minus_core": mean_delta(tier_rows, "triton"),
            }
        )
    return summary


def write_summary_csv(path: Path, summary: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary)


def print_summary_table(summary: list[dict]) -> None:
    print()
    print("| Tier | CUDA mean Δ | Triton mean Δ |")
    print("| --- | ---: | ---: |")
    for r in summary:
        cuda = r["cuda_mean_delta_full_minus_core"]
        triton = r["triton_mean_delta_full_minus_core"]
        cuda_s = f"{float(cuda):+.2f}" if cuda not in (None, "") else "—"
        triton_s = f"{float(triton):+.2f}" if triton not in (None, "") else "—"
        print(f"| {r['tier']} | {cuda_s} | {triton_s} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="tpch")
    parser.add_argument("--gpu", default="h100")
    parser.add_argument("--scale-factor", type=float, default=10.0)
    parser.add_argument("--results-dir", type=Path, default=_ROOT / "results")
    args = parser.parse_args()

    out_path = analyze_core_full_delta(
        benchmark=args.benchmark,
        gpu=args.gpu,
        scale_factor=args.scale_factor,
        results_dir=args.results_dir,
    )
    rows = read_csv(out_path)
    summary = summarize_tiers(rows)
    summary_csv_path = out_path.with_name(out_path.stem + "_summary.csv")
    write_summary_csv(summary_csv_path, summary)
    print(f"Wrote {out_path}")
    print(f"Wrote {summary_csv_path}")
    print_summary_table(summary)


if __name__ == "__main__":
    main()
