"""
Analyze input/output token usage for CUDA vs Triton kernel synthesis.

Reads per-query token counts from ``results/query_timing_<benchmark>.csv``,
compares distributions by framework (optionally filtered by level).

Run from repo root::

    poetry run python utils/analyze_token_distribution.py
    poetry run python utils/analyze_token_distribution.py --benchmark tpch --gpu h100 --scale-factor 10 --level full
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from statistics import mean, median

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kernel_plans.utils import sf_tag

FRAMEWORKS = ("cuda", "triton")

PER_QUERY_COLUMNS = [
    "benchmark",
    "scale_factor",
    "gpu",
    "model",
    "framework",
    "level",
    "query_id",
    "num_rounds",
    "total_input_tokens",
    "total_output_tokens",
    "total_tokens",
    "functional_correctness_pass",
    "speedup_vs_torch_compile",
]

PER_MODEL_COLUMNS = [
    "rank",
    "model",
    "framework",
    "level",
    "query_count",
    "mean_input_tokens",
    "median_input_tokens",
    "mean_output_tokens",
    "median_output_tokens",
    "mean_total_tokens",
    "median_total_tokens",
    "mean_input_tokens_k",
    "mean_output_tokens_k",
]

SUMMARY_COLUMNS = [
    "metric",
    "cuda",
    "triton",
    "delta_triton_minus_cuda",
]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_int(value: str | None) -> int | None:
    if value in (None, ""):
        return None
    return int(float(value))


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct / 100.0
    lower = int(idx)
    upper = min(lower + 1, len(ordered) - 1)
    weight = idx - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def scale_factor_values(scale_factor: float) -> set[str]:
    tagged = sf_tag(scale_factor)
    values = {tagged, str(scale_factor), str(float(scale_factor))}
    if tagged.startswith("sf"):
        values.add(tagged[2:])
    return values


def load_query_rows(
    *,
    results_dir: Path,
    benchmark: str,
    gpu: str,
    scale_factor: float,
    level: str | None,
) -> list[dict]:
    timing_path = results_dir / f"query_timing_{benchmark}.csv"
    sf_values = scale_factor_values(scale_factor)
    rows: list[dict] = []
    for row in read_csv(timing_path):
        if row.get("benchmark") != benchmark:
            continue
        if row.get("gpu") != gpu:
            continue
        if row.get("scale_factor") not in sf_values:
            continue
        if row.get("run_kind") != "model":
            continue
        if row.get("framework") not in FRAMEWORKS:
            continue
        if level is not None and row.get("level") != level:
            continue
        if parse_int(row.get("total_input_tokens")) is None:
            continue
        rows.append(row)
    return rows


def compact_model_order(
    *,
    results_dir: Path,
    benchmark: str,
    gpu: str,
    scale_factor: float,
) -> list[str]:
    sf = sf_tag(scale_factor)
    compact_path = results_dir / "leaderboards-compact" / f"{benchmark}_{sf}_{gpu}.csv"
    if not compact_path.is_file():
        return []
    return [row["model"] for row in read_csv(compact_path)]


def build_per_query_rows(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        input_tokens = parse_int(row.get("total_input_tokens")) or 0
        output_tokens = parse_int(row.get("total_output_tokens")) or 0
        out.append(
            {
                "benchmark": row["benchmark"],
                "scale_factor": row["scale_factor"],
                "gpu": row["gpu"],
                "model": row["model"],
                "framework": row["framework"],
                "level": row["level"],
                "query_id": row["query_id"],
                "num_rounds": row.get("num_rounds", ""),
                "total_input_tokens": input_tokens,
                "total_output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "functional_correctness_pass": row.get("functional_correctness_pass", ""),
                "speedup_vs_torch_compile": row.get("speedup_vs_torch_compile", ""),
            }
        )
    return out


def stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {
            "count": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "p25": float("nan"),
            "p75": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "count": len(values),
        "mean": mean(values),
        "median": median(values),
        "p25": percentile(values, 25),
        "p75": percentile(values, 75),
        "min": min(values),
        "max": max(values),
    }


def build_per_model_rows(
    rows: list[dict],
    *,
    model_order: list[str],
    level: str | None,
) -> list[dict]:
    rank_by_model = {model: idx + 1 for idx, model in enumerate(model_order)}
    out: list[dict] = []

    models = model_order or sorted({row["model"] for row in rows})
    levels = [level] if level is not None else sorted({row["level"] for row in rows})

    for model in models:
        for framework in FRAMEWORKS:
            for lvl in levels:
                subset = [
                    row
                    for row in rows
                    if row["model"] == model and row["framework"] == framework and row["level"] == lvl
                ]
                if not subset:
                    continue
                input_vals = [float(r["total_input_tokens"]) for r in subset]
                output_vals = [float(r["total_output_tokens"]) for r in subset]
                total_vals = [float(r["total_tokens"]) for r in subset]
                in_stats = stats(input_vals)
                out_stats = stats(output_vals)
                total_stats = stats(total_vals)
                out.append(
                    {
                        "rank": rank_by_model.get(model, ""),
                        "model": model,
                        "framework": framework,
                        "level": lvl,
                        "query_count": len(subset),
                        "mean_input_tokens": round(in_stats["mean"], 1),
                        "median_input_tokens": round(in_stats["median"], 1),
                        "mean_output_tokens": round(out_stats["mean"], 1),
                        "median_output_tokens": round(out_stats["median"], 1),
                        "mean_total_tokens": round(total_stats["mean"], 1),
                        "median_total_tokens": round(total_stats["median"], 1),
                        "mean_input_tokens_k": round(in_stats["mean"] / 1000.0, 3),
                        "mean_output_tokens_k": round(out_stats["mean"] / 1000.0, 3),
                    }
                )
    return out


def framework_values(rows: list[dict], framework: str, field: str) -> list[float]:
    return [float(row[field]) for row in rows if row["framework"] == framework]


def build_summary_rows(rows: list[dict]) -> list[dict]:
    metrics = [
        ("mean_input_tokens_k", "total_input_tokens", lambda v: v / 1000.0),
        ("median_input_tokens_k", "total_input_tokens", lambda v: v / 1000.0),
        ("mean_output_tokens_k", "total_output_tokens", lambda v: v / 1000.0),
        ("median_output_tokens_k", "total_output_tokens", lambda v: v / 1000.0),
        ("mean_total_tokens_k", "total_tokens", lambda v: v / 1000.0),
        ("query_count", "total_tokens", lambda v: v),
    ]

    summary: list[dict] = []
    for metric_name, field, transform in metrics:
        cuda_vals = framework_values(rows, "cuda", field)
        triton_vals = framework_values(rows, "triton", field)

        if metric_name == "query_count":
            cuda_val = len(cuda_vals)
            triton_val = len(triton_vals)
        elif metric_name.startswith("median"):
            cuda_val = transform(median(cuda_vals)) if cuda_vals else float("nan")
            triton_val = transform(median(triton_vals)) if triton_vals else float("nan")
        else:
            cuda_val = transform(mean(cuda_vals)) if cuda_vals else float("nan")
            triton_val = transform(mean(triton_vals)) if triton_vals else float("nan")

        delta = (
            round(triton_val - cuda_val, 3)
            if cuda_val == cuda_val and triton_val == triton_val  # noqa: PLW0177
            else ""
        )
        summary.append(
            {
                "metric": metric_name,
                "cuda": round(cuda_val, 3) if metric_name != "query_count" else cuda_val,
                "triton": round(triton_val, 3) if metric_name != "query_count" else triton_val,
                "delta_triton_minus_cuda": delta,
            }
        )

    for stat_name, stat_fn in [
        ("p25_input_tokens_k", lambda vals: percentile(vals, 25) / 1000.0),
        ("p75_input_tokens_k", lambda vals: percentile(vals, 75) / 1000.0),
        ("p25_output_tokens_k", lambda vals: percentile(vals, 25) / 1000.0),
        ("p75_output_tokens_k", lambda vals: percentile(vals, 75) / 1000.0),
    ]:
        cuda_vals = framework_values(rows, "cuda", "total_input_tokens" if "input" in stat_name else "total_output_tokens")
        triton_vals = framework_values(rows, "triton", "total_input_tokens" if "input" in stat_name else "total_output_tokens")
        cuda_val = round(stat_fn(cuda_vals), 3) if cuda_vals else float("nan")
        triton_val = round(stat_fn(triton_vals), 3) if triton_vals else float("nan")
        delta = round(triton_val - cuda_val, 3) if cuda_vals and triton_vals else ""
        summary.append(
            {
                "metric": stat_name,
                "cuda": cuda_val,
                "triton": triton_val,
                "delta_triton_minus_cuda": delta,
            }
        )

    return summary


def print_summary_table(summary: list[dict]) -> None:
    print()
    print("| Metric | CUDA | Triton | Δ (Triton−CUDA) |")
    print("| --- | ---: | ---: | ---: |")
    for row in summary:
        cuda = row["cuda"]
        triton = row["triton"]
        delta = row["delta_triton_minus_cuda"]
        cuda_s = f"{cuda}" if cuda != "" else "—"
        triton_s = f"{triton}" if triton != "" else "—"
        if delta == "":
            delta_s = "—"
        elif isinstance(delta, (int, float)):
            delta_s = f"{float(delta):+.3f}"
        else:
            delta_s = str(delta)
        print(f"| {row['metric']} | {cuda_s} | {triton_s} | {delta_s} |")


def analyze_token_distribution(
    *,
    benchmark: str,
    gpu: str,
    scale_factor: float,
    results_dir: Path,
    level: str | None = "full",
) -> tuple[Path, Path, Path]:
    sf = sf_tag(scale_factor)
    stem = f"token_distribution_{benchmark}_{gpu}_{sf}"
    if level:
        stem += f"_{level}"

    raw_rows = load_query_rows(
        results_dir=results_dir,
        benchmark=benchmark,
        gpu=gpu,
        scale_factor=scale_factor,
        level=level,
    )
    per_query = build_per_query_rows(raw_rows)
    model_order = compact_model_order(
        results_dir=results_dir,
        benchmark=benchmark,
        gpu=gpu,
        scale_factor=scale_factor,
    )
    per_model = build_per_model_rows(per_query, model_order=model_order, level=level)
    summary = build_summary_rows(per_query)

    out_dir = results_dir / "ablation"
    per_query_path = out_dir / f"{stem}_per_query.csv"
    per_model_path = out_dir / f"{stem}_per_model.csv"
    summary_path = out_dir / f"{stem}_summary.csv"

    write_csv(per_query_path, per_query, PER_QUERY_COLUMNS)
    write_csv(per_model_path, per_model, PER_MODEL_COLUMNS)
    write_csv(summary_path, summary, SUMMARY_COLUMNS)

    return per_query_path, per_model_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="tpch")
    parser.add_argument("--gpu", default="h100")
    parser.add_argument("--scale-factor", type=float, default=10.0)
    parser.add_argument(
        "--level",
        default="full",
        help="Filter to one level (default: full). Use 'all' for every level.",
    )
    parser.add_argument("--results-dir", type=Path, default=_ROOT / "results")
    args = parser.parse_args()

    level = None if args.level == "all" else args.level
    per_query_path, per_model_path, summary_path = analyze_token_distribution(
        benchmark=args.benchmark,
        gpu=args.gpu,
        scale_factor=args.scale_factor,
        results_dir=args.results_dir,
        level=level,
    )
    summary = read_csv(summary_path)
    print(f"Wrote {per_query_path}")
    print(f"Wrote {per_model_path}")
    print(f"Wrote {summary_path}")
    print_summary_table(summary)


if __name__ == "__main__":
    main()
