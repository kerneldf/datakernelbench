"""
Spearman correlation between Boncz choke-point coverage and per-query speedup.

For each LLM, uses the mean per-query speedup across all four framework×level
combinations (cuda/triton × core/full). Sirius uses the gpu_processing baseline.
Coverage counts distinct top-level choke-point categories (CP1–CP5) explicitly
associated with each TPC-H query in ``boncz_chokepoints.json``.

Run from repo root::

    poetry run python utils/analyze_chokepoint_coverage_correlation.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import hydra
from omegaconf import DictConfig

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline_db.sirius.utils import SIRIUS_BASELINE_MODEL
from utils.analyze_query_table_correlation import (
    _effective_speedup,
    _load_query_timing,
    _query_speedup,
    _rows_for_slice,
    _spearman_rho,
)
from kernel_plans.prepare_results import _compile_times
from kernel_plans.utils import sf_tag

FIG_SIZE = (4.8, 3.9)
SIRIUS_BAR_COLOR = "#2e7d32"
POOLED_BAR_COLOR = "#757575"
ZERO_LINE_COLOR = "#222222"
GRID_COLOR = "#dddddd"
BAR_LABEL_FONTSIZE = 6.5
BAR_LABEL_COLOR = "#000000"
LABEL_OUTSIDE_PAD = 0.018
RHO_VALUE_FONTSIZE = 6.5
RHO_VALUE_PAD = 0.012
LEGEND_FONTSIZE = 6.5
LEGEND_TITLE_FONTSIZE = 6.5
TYPE_LEGEND_MARKERSIZE = 4.0
FRAMEWORKS = ("cuda", "triton")
LEVELS = ("core", "full")
FRAMEWORK_LEVEL_COMBOS = [(framework, level) for framework in FRAMEWORKS for level in LEVELS]

MODEL_LABELS = {
    "azure/gpt-5.5": "GPT-5.5",
    "aws/claude-sonnet-4-6": "Claude Sonnet 4.6",
    "aws/claude-opus-4-7": "Claude Opus 4.7",
    "gcp/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "aws/claude-haiku-4-5": "Claude Haiku 4.5",
    "Qwen/Qwen3.5-397B-A17B-FP8": "Qwen3.5-397B",
    "openai/gpt-oss-120b": "GPT-OSS-120B",
    "deepseek-ai/DeepSeek-V4-Flash": "DeepSeek V4",
    "MiniMaxAI/MiniMax-M2.5": "MiniMax-M2.5",
    "mistralai/Devstral-2-123B-Instruct-2512": "Devstral-2-123B",
}

MODEL_TYPE_STYLE = {
    "proprietary": {"color": "#5e35b1", "marker": "o", "label": "Proprietary"},
    "openweight": {"color": "#c62828", "marker": "o", "label": "Open-weight"},
}


@dataclass(frozen=True)
class CorrelationResult:
    system: str
    label: str
    kind: str
    model_type: str
    rho: float | None
    p_value: float | None
    n: int


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def _model_short_label(model: str) -> str:
    return model.split("/")[-1] if "/" in model else model


def _display_label(model: str) -> str:
    return MODEL_LABELS.get(model, _model_short_label(model))


def _bar_color(kind: str, model_type: str) -> str:
    if kind == "sirius":
        return SIRIUS_BAR_COLOR
    if kind == "pooled":
        return POOLED_BAR_COLOR
    return MODEL_TYPE_STYLE.get(model_type, MODEL_TYPE_STYLE["openweight"])["color"]


def _load_compact_model_info(compact_path: Path) -> dict[str, str]:
    if not compact_path.is_file():
        raise FileNotFoundError(f"Missing compact leaderboard: {compact_path}")
    info: dict[str, str] = {}
    for row in _read_csv(compact_path):
        if row.get("run_kind") != "model":
            continue
        model = row.get("model", "")
        if model and model not in info:
            info[model] = row.get("model_type", "openweight")
    return info


def _load_chokepoints(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing choke-point taxonomy: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def compute_query_coverage(chokepoints: dict) -> dict[str, int]:
    """Map ``q01``..``q22`` to count of distinct top-level choke-point categories."""
    sub_to_queries = chokepoints["subcheckpoint_to_queries"]
    sub_to_cat = chokepoints["subcheckpoint_to_top_category"]
    query_cats: dict[int, set[str]] = defaultdict(set)
    for sub_cp, query_nums in sub_to_queries.items():
        cat = sub_to_cat.get(sub_cp)
        if not cat:
            continue
        for qnum in query_nums:
            query_cats[int(qnum)].add(cat)
    return {f"q{qnum:02d}": len(cats) for qnum, cats in query_cats.items()}


def _spearman_with_pvalue(x: list[float], y: list[float]) -> tuple[float | None, float | None, int]:
    n = min(len(x), len(y))
    if n < 2:
        return None, None, n
    try:
        from scipy.stats import spearmanr

        result = spearmanr(x, y)
        rho = float(result.statistic)
        p_value = float(result.pvalue)
        return round(rho, 4), p_value, n
    except Exception:
        rho = _spearman_rho(x, y)
        return rho, None, n


def _mean_speedups_across_combos(
    rows: list[dict],
    *,
    gpu: str,
    compile_ms: dict[str, float],
    query_ids: list[str],
    model: str,
) -> dict[str, float]:
    combo_by_q = {
        (framework, level): _rows_for_slice(
            rows,
            gpu=gpu,
            model=model,
            framework=framework,
            level=level,
        )
        for framework, level in FRAMEWORK_LEVEL_COMBOS
    }
    out: dict[str, float] = {}
    for query_id in query_ids:
        tc = compile_ms[query_id]
        vals: list[float] = []
        for by_q in combo_by_q.values():
            row = by_q.get(query_id)
            if not row:
                continue
            speedup = _effective_speedup(row, tc)
            if speedup is not None:
                vals.append(float(speedup))
        if vals:
            out[query_id] = sum(vals) / len(vals)
    return out


def _correlate_coverage_speedup(
    coverage: dict[str, int],
    speedups: dict[str, float],
) -> tuple[float | None, float | None, int]:
    xs: list[float] = []
    ys: list[float] = []
    for query_id, cov in coverage.items():
        sp = speedups.get(query_id)
        if sp is None:
            continue
        xs.append(float(cov))
        ys.append(float(sp))
    return _spearman_with_pvalue(xs, ys)


def _print_correlation_table(title: str, rows: list[CorrelationResult]) -> None:
    print(title)
    print(f"{'system':<42} {'kind':<8} {'rho':>8} {'p_value':>12} {'n':>4}")
    print("-" * 78)
    for row in sorted(
        rows,
        key=lambda item: (item.rho is None, -(item.rho if item.rho is not None else 0.0)),
    ):
        rho_str = f"{row.rho:+.4f}" if row.rho is not None else "n/a"
        if row.p_value is None:
            p_str = "n/a"
        elif row.p_value < 0.0001:
            p_str = f"{row.p_value:.2e}"
        else:
            p_str = f"{row.p_value:.4f}"
        print(f"{row.label:<42} {row.kind:<8} {rho_str:>8} {p_str:>12} {row.n:>4}")
    print()


def _type_legend_handles() -> tuple[list, list[str]]:
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=MODEL_TYPE_STYLE["proprietary"]["marker"],
            markersize=TYPE_LEGEND_MARKERSIZE,
            markerfacecolor=MODEL_TYPE_STYLE["proprietary"]["color"],
            markeredgecolor="white",
            markeredgewidth=0.5,
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker=MODEL_TYPE_STYLE["openweight"]["marker"],
            markersize=TYPE_LEGEND_MARKERSIZE,
            markerfacecolor=MODEL_TYPE_STYLE["openweight"]["color"],
            markeredgecolor="white",
            markeredgewidth=0.5,
        ),
    ]
    labels = [
        MODEL_TYPE_STYLE["proprietary"]["label"],
        MODEL_TYPE_STYLE["openweight"]["label"],
    ]
    return handles, labels


def _styled_legend(
    ax,
    handles,
    labels,
    *,
    title: str,
    bbox: tuple[float, float],
) -> None:
    legend = ax.legend(
        handles,
        labels,
        loc="lower right",
        bbox_to_anchor=bbox,
        bbox_transform=ax.transAxes,
        ncol=1,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="#bbbbbb",
        facecolor="white",
        fontsize=LEGEND_FONTSIZE,
        title=title,
        title_fontsize=LEGEND_TITLE_FONTSIZE,
        handlelength=1.8,
        handletextpad=0.4,
        labelspacing=0.28,
        borderpad=0.35,
        borderaxespad=0.0,
    )
    legend.get_title().set_fontweight("bold")
    legend.get_frame().set_linewidth(0.6)


def plot_chokepoint_correlation(
    results: list[CorrelationResult],
    *,
    output: Path,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white", context="paper", font_scale=0.95)
    plt.rcParams.update(
        {
            "axes.labelsize": 9,
            "axes.labelweight": "bold",
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )

    plot_rows = [
        row for row in results if row.rho is not None and row.kind in {"llm", "sirius", "pooled"}
    ]
    plot_rows.sort(key=lambda row: row.rho, reverse=True)

    rhos = [row.rho for row in plot_rows]
    colors = [_bar_color(row.kind, row.model_type) for row in plot_rows]

    y_pos = list(range(len(plot_rows)))

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.grid(False)
    ax.barh(y_pos, rhos, color=colors, height=0.72, zorder=3)
    ax.axvline(0.0, color=ZERO_LINE_COLOR, linewidth=0.9, zorder=2)

    x_min = min(min(rhos), 0.0)
    x_max = max(max(rhos), 0.0)
    pad = max(0.14, (x_max - x_min) * 0.18)
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel("Spearman ρ (coverage vs speedup)")
    ax.xaxis.grid(True, color=GRID_COLOR, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, left=False)

    for i, row in enumerate(plot_rows):
        rho = row.rho
        if row.kind == "sirius":
            ax.text(
                -LABEL_OUTSIDE_PAD,
                i,
                row.label,
                va="center",
                ha="right",
                fontsize=BAR_LABEL_FONTSIZE,
                fontweight="bold",
                color=BAR_LABEL_COLOR,
                zorder=4,
                clip_on=False,
            )
            ax.text(
                rho + RHO_VALUE_PAD,
                i,
                f"{rho:+.3f}",
                va="center",
                ha="left",
                fontsize=RHO_VALUE_FONTSIZE,
                fontweight="bold",
                color=BAR_LABEL_COLOR,
                zorder=4,
                clip_on=False,
            )
        else:
            ax.text(
                LABEL_OUTSIDE_PAD,
                i,
                row.label,
                va="center",
                ha="left",
                fontsize=BAR_LABEL_FONTSIZE,
                fontweight="bold",
                color=BAR_LABEL_COLOR,
                zorder=4,
                clip_on=False,
            )
            ax.text(
                rho - RHO_VALUE_PAD,
                i,
                f"{rho:+.3f}",
                va="center",
                ha="right",
                fontsize=RHO_VALUE_FONTSIZE,
                fontweight="bold",
                color=BAR_LABEL_COLOR,
                zorder=4,
                clip_on=False,
            )

    type_handles, type_labels = _type_legend_handles()
    _styled_legend(ax, type_handles, type_labels, title="Type", bbox=(1.0, 0.01))

    fig.subplots_adjust(left=0.10, right=0.97, top=0.97, bottom=0.14)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def analyze_chokepoint_coverage_correlation(
    *,
    benchmark: str,
    scale_factor: float,
    gpu: str,
    results_dir: Path,
    chokepoints_json: Path,
    leaderboard_compact: Path,
    output_csv: Path,
    output_figure: Path,
) -> tuple[Path, Path]:
    chokepoints = _load_chokepoints(chokepoints_json)
    coverage = compute_query_coverage(chokepoints)

    rows = _load_query_timing(benchmark, scale_factor, gpu, results_dir)
    gpu_rows = [r for r in rows if r.get("gpu") == gpu]
    compile_ms = _compile_times(gpu_rows)
    if not compile_ms:
        raise RuntimeError(f"No torch.compile baseline rows for {benchmark} sf={scale_factor} gpu={gpu}")

    model_types = _load_compact_model_info(leaderboard_compact)
    query_ids = sorted(q for q in compile_ms if q.startswith("q") and q in coverage)

    per_system_speedups: dict[str, dict[str, float]] = {}
    correlation_rows: list[CorrelationResult] = []

    for model in sorted(model_types):
        speedups = _mean_speedups_across_combos(
            gpu_rows,
            gpu=gpu,
            compile_ms=compile_ms,
            query_ids=query_ids,
            model=model,
        )
        per_system_speedups[model] = speedups
        rho, p_value, n = _correlate_coverage_speedup(coverage, speedups)
        correlation_rows.append(
            CorrelationResult(
                system=model,
                label=_display_label(model),
                kind="llm",
                model_type=model_types[model],
                rho=rho,
                p_value=p_value,
                n=n,
            )
        )

    sirius_by_q = _rows_for_slice(rows, gpu=gpu, model=SIRIUS_BASELINE_MODEL)
    sirius_speedups: dict[str, float] = {}
    for query_id in query_ids:
        row = sirius_by_q.get(query_id)
        if not row:
            continue
        speedup = _query_speedup(row, compile_ms[query_id])
        if speedup is not None:
            sirius_speedups[query_id] = float(speedup)
    per_system_speedups[SIRIUS_BASELINE_MODEL] = sirius_speedups
    sirius_rho, sirius_p, sirius_n = _correlate_coverage_speedup(coverage, sirius_speedups)
    correlation_rows.append(
        CorrelationResult(
            system=SIRIUS_BASELINE_MODEL,
            label="Sirius",
            kind="sirius",
            model_type="sirius",
            rho=sirius_rho,
            p_value=sirius_p,
            n=sirius_n,
        )
    )

    pooled_x: list[float] = []
    pooled_y: list[float] = []
    for model in model_types:
        for query_id in query_ids:
            sp = per_system_speedups[model].get(query_id)
            if sp is None:
                continue
            pooled_x.append(float(coverage[query_id]))
            pooled_y.append(float(sp))
    pooled_rho, pooled_p, pooled_n = _spearman_with_pvalue(pooled_x, pooled_y)
    correlation_rows.append(
        CorrelationResult(
            system="all_llms_pooled",
            label="All LLMs (pooled)",
            kind="pooled",
            model_type="pooled",
            rho=pooled_rho,
            p_value=pooled_p,
            n=pooled_n,
        )
    )

    detail_rows: list[dict] = []
    for query_id in query_ids:
        row: dict = {
            "benchmark": benchmark,
            "scale_factor": sf_tag(scale_factor),
            "gpu": gpu,
            "query_id": query_id,
            "coverage": coverage.get(query_id, 0),
        }
        for model in sorted(model_types):
            slug = _slug(_model_short_label(model))
            row[f"{slug}_mean_speedup_vs_tc"] = per_system_speedups[model].get(query_id, "")
        row["sirius_speedup_vs_tc"] = sirius_speedups.get(query_id, "")
        detail_rows.append(row)

    corr_csv_rows = [
        {
            "benchmark": benchmark,
            "scale_factor": sf_tag(scale_factor),
            "gpu": gpu,
            "system": row.system,
            "label": row.label,
            "kind": row.kind,
            "spearman_rho": "" if row.rho is None else row.rho,
            "p_value": "" if row.p_value is None else row.p_value,
            "n": row.n,
        }
        for row in correlation_rows
    ]

    detail_fieldnames = [
        "benchmark",
        "scale_factor",
        "gpu",
        "query_id",
        "coverage",
        *[
            f"{_slug(_model_short_label(model))}_mean_speedup_vs_tc"
            for model in sorted(model_types)
        ],
        "sirius_speedup_vs_tc",
    ]
    corr_fieldnames = [
        "benchmark",
        "scale_factor",
        "gpu",
        "system",
        "label",
        "kind",
        "spearman_rho",
        "p_value",
        "n",
    ]

    _write_csv(output_csv.with_name(output_csv.stem + "_detail.csv"), detail_rows, detail_fieldnames)
    _write_csv(output_csv, corr_csv_rows, corr_fieldnames)

    _print_correlation_table(
        "Spearman ρ — choke-point coverage vs per-query speedup "
        "(mean across cuda/triton × core/full):",
        correlation_rows,
    )

    plot_chokepoint_correlation(correlation_rows, output=output_figure)
    print(f"Wrote {output_csv.with_name(output_csv.stem + '_detail.csv')}")
    print(f"Wrote {output_csv}")
    print(f"Wrote {output_figure}")

    return output_csv, output_figure


@hydra.main(
    version_base=None,
    config_path="conf",
    config_name="analyze_chokepoint_coverage_correlation",
)
def main(cfg: DictConfig) -> None:
    analyze_chokepoint_coverage_correlation(
        benchmark=str(cfg.benchmark),
        scale_factor=float(cfg.scale_factor),
        gpu=str(cfg.gpu),
        results_dir=_ROOT / str(cfg.results_dir),
        chokepoints_json=_ROOT / str(cfg.chokepoints_json),
        leaderboard_compact=_ROOT / str(cfg.leaderboard_compact),
        output_csv=_ROOT / str(cfg.output_csv),
        output_figure=_ROOT / str(cfg.output_figure),
    )


if __name__ == "__main__":
    main()
