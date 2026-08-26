"""
Compare CUDA vs Triton at full level for each model on the compact leaderboard.

For each model, computes CUDA minus Triton on:
  - suite speedup vs torch.compile
  - mean input tokens (k)
  - mean output tokens (k)

The scatter figure shades regions by a single tradeoff parameter **λ** (k-tokens
willing to spend **per 1% speedup**). We map ``0.01`` on the Δspeedup axis to 1%::

    P = λ · (100 · Δspeedup) − Δtokens_k

CUDA is preferred when ``P > 0``; Triton when ``P < 0``. Default ``λ = 10`` (10k
tokens per 1% speedup).

Run from repo root::

    poetry run python utils/analyze_cuda_triton_delta.py
    poetry run python utils/analyze_cuda_triton_delta.py --benchmark tpch --gpu h100 --scale-factor 10
Writes CSV to ``results/ablation/`` and a scatter figure to ``results/figures/``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kernel_plans.utils import sf_tag

LEVEL = "full"
SPEEDUP_DRAW_THRESHOLD = 0.05
TOKEN_DRAW_THRESHOLD_K = 5.0  # 5k tokens (inputs are in thousands)
AXIS_GUIDE_FONTSIZE = 9

MODEL_LABEL_FONTSIZE = 6
TRADEOFF_CAPTION_FONTSIZE = 8
FIG_SIZE = (5.0, 5.0)
# 0.01 on the Δspeedup axis = 1% suite speedup gain.
PCT_SCALE = 100.0
# λ (k-tokens) willing to spend per 1% speedup (default 10 → 10k tokens per 1%).
DEFAULT_TOKENS_PER_PCT_K = 10.0

REGION_STYLE = {
    "cuda": {"face": "#e0f7fa", "edge": "#00838f", "label": "#006064"},
    "triton": {"face": "#fff8e1", "edge": "#f9a825", "label": "#f57f17"},
}

MODEL_LABELS = {
    "azure/gpt-5.5": "GPT-5.5",
    "aws/claude-sonnet-4-6": "Claude Sonnet 4.6",
    "aws/claude-opus-4-7": "Claude Opus 4.7",
    "gcp/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "aws/claude-haiku-4-5": "Claude Haiku 4.5",
    "Qwen/Qwen3.5-397B-A17B-FP8": "Qwen3.5-397B",
    "openai/gpt-oss-120b": "GPT-OSS-120B",
    "deepseek-ai/DeepSeek-V4-Flash": "DeepSeek-V4-Flash",
    "MiniMaxAI/MiniMax-M2.5": "MiniMax-M2.5",
    "mistralai/Devstral-2-123B-Instruct-2512": "Devstral-2-123B",
}

DEFAULT_LABEL_OFFSET = (6, 0)
MODEL_LABEL_OFFSETS: dict[str, tuple[float, float]] = {
    "gcp/gemini-3.1-pro-preview": (-6, 0),
}
MODEL_LABEL_HA: dict[str, str] = {
    "gcp/gemini-3.1-pro-preview": "right",
}

MODEL_TYPE_STYLE = {
    "proprietary": {
        "color": "#5e35b1",
        "marker": "o",
        "size": 18,
        "label": "Proprietary",
    },
    "openweight": {
        "color": "#c62828",
        "marker": "o",
        "size": 18,
        "label": "Open-weight",
    },
}


@dataclass(frozen=True)
class TradeoffParams:
    """λ: k-tokens willing to spend per 1% Δspeedup (0.01 on the x-axis)."""

    tokens_per_pct_k: float

    @property
    def slope(self) -> float:
        return self.tokens_per_pct_k * PCT_SCALE

    def speedup_pct(self, delta_speedup: float) -> float:
        return PCT_SCALE * delta_speedup

    def preference_score(self, delta_speedup: float, delta_tokens_k: float) -> float:
        if self.tokens_per_pct_k <= 0:
            return 0.0
        return self.tokens_per_pct_k * self.speedup_pct(delta_speedup) - delta_tokens_k

    def boundary_y(self, delta_speedup):
        return delta_speedup * self.slope

    def caption_lines(self) -> tuple[str, str]:
        lam = self.tokens_per_pct_k
        return (
            f"λ = {lam:g}  (k-tokens per 1% speedup)",
            "P = λ·(100·Δspeedup) − Δtokens_k",
        )


def default_tradeoff(_rows: list[dict] | None = None) -> TradeoffParams:
    return TradeoffParams(tokens_per_pct_k=DEFAULT_TOKENS_PER_PCT_K)


def resolve_tradeoff(
    _rows: list[dict],
    *,
    tokens_per_pct_k: float | None,
) -> TradeoffParams:
    lam = tokens_per_pct_k if tokens_per_pct_k is not None else DEFAULT_TOKENS_PER_PCT_K
    if lam <= 0:
        raise ValueError("tokens per 1% speedup must be positive")
    return TradeoffParams(tokens_per_pct_k=lam)


def _annotate_model_labels(ax, labeled_points: list[dict]) -> None:
    for item in labeled_points:
        model = item["model"]
        dx, dy = MODEL_LABEL_OFFSETS.get(model, DEFAULT_LABEL_OFFSET)
        ha = MODEL_LABEL_HA.get(model, "left")
        ax.annotate(
            item["name"],
            xy=(item["x"], item["y"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=MODEL_LABEL_FONTSIZE,
            fontweight="bold",
            ha=ha,
            va="center",
            color="black",
            zorder=6,
            annotation_clip=False,
        )


OUTPUT_COLUMNS = [
    "rank",
    "model",
    "model_type",
    "best_framework",
    "cuda_speedup_vs_tc",
    "triton_speedup_vs_tc",
    "delta_speedup_cuda_minus_triton",
    "cuda_mean_input_tokens_k",
    "triton_mean_input_tokens_k",
    "delta_input_tokens_k_cuda_minus_triton",
    "cuda_mean_output_tokens_k",
    "triton_mean_output_tokens_k",
    "delta_output_tokens_k_cuda_minus_triton",
    "cuda_mean_total_tokens_k",
    "triton_mean_total_tokens_k",
    "delta_total_tokens_k_cuda_minus_triton",
    "speedup_winner",
    "token_winner",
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


def compute_delta(cuda: float | None, triton: float | None, *, precision: int = 3) -> float | None:
    if cuda is None or triton is None:
        return None
    return round(cuda - triton, precision)


def pick_speedup_winner(delta: float | None, *, threshold: float = SPEEDUP_DRAW_THRESHOLD) -> str:
    if delta is None:
        return ""
    if abs(delta) <= threshold:
        return "draw"
    return "cuda" if delta > 0 else "triton"


def pick_token_winner(delta_total_k: float | None, *, threshold_k: float = TOKEN_DRAW_THRESHOLD_K) -> str:
    if delta_total_k is None:
        return ""
    if abs(delta_total_k) <= threshold_k:
        return "draw"
    # Lower total token usage wins; positive delta means CUDA used more.
    return "triton" if delta_total_k > 0 else "cuda"


def analyze_cuda_triton_delta(
    *,
    benchmark: str,
    gpu: str,
    scale_factor: float,
    results_dir: Path,
    level: str = LEVEL,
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
        cuda = index.get((model, "cuda", level))
        triton = index.get((model, "triton", level))
        if cuda is None or triton is None:
            continue

        cuda_speedup = parse_float(cuda["overall_speedup_vs_torch_compile"])
        triton_speedup = parse_float(triton["overall_speedup_vs_torch_compile"])
        cuda_in = parse_float(cuda["mean_total_input_tokens_k"])
        triton_in = parse_float(triton["mean_total_input_tokens_k"])
        cuda_out = parse_float(cuda["mean_total_output_tokens_k"])
        triton_out = parse_float(triton["mean_total_output_tokens_k"])
        cuda_total = round(cuda_in + cuda_out, 3) if cuda_in is not None and cuda_out is not None else None
        triton_total = round(triton_in + triton_out, 3) if triton_in is not None and triton_out is not None else None
        delta_speedup = compute_delta(cuda_speedup, triton_speedup)
        delta_total = compute_delta(cuda_total, triton_total)

        out_rows.append(
            {
                "rank": compact["rank"],
                "model": model,
                "model_type": compact.get("model_type", ""),
                "best_framework": compact["framework"],
                "cuda_speedup_vs_tc": cuda_speedup,
                "triton_speedup_vs_tc": triton_speedup,
                "delta_speedup_cuda_minus_triton": delta_speedup,
                "cuda_mean_input_tokens_k": cuda_in,
                "triton_mean_input_tokens_k": triton_in,
                "delta_input_tokens_k_cuda_minus_triton": compute_delta(cuda_in, triton_in),
                "cuda_mean_output_tokens_k": cuda_out,
                "triton_mean_output_tokens_k": triton_out,
                "delta_output_tokens_k_cuda_minus_triton": compute_delta(cuda_out, triton_out),
                "cuda_mean_total_tokens_k": cuda_total,
                "triton_mean_total_tokens_k": triton_total,
                "delta_total_tokens_k_cuda_minus_triton": delta_total,
                "speedup_winner": pick_speedup_winner(delta_speedup),
                "token_winner": pick_token_winner(delta_total),
            }
        )

    out_path = results_dir / "ablation" / f"cuda_triton_delta_{benchmark}_{gpu}_{sf}_{level}.csv"
    write_csv(out_path, out_rows)
    return out_path


def display_model(model: str) -> str:
    return MODEL_LABELS.get(model, model.split("/")[-1])


def figure_path(
    *,
    results_dir: Path,
    benchmark: str,
    gpu: str,
    scale_factor: float,
    level: str,
) -> Path:
    sf = sf_tag(scale_factor)
    return results_dir / "figures" / f"cuda_triton_delta_{benchmark}_{gpu}_{sf}_{level}.png"


def cuda_preference_score(
    delta_speedup: float,
    delta_tokens_k: float,
    tradeoff: TradeoffParams,
) -> float:
    """See ``TradeoffParams.preference_score``."""
    return tradeoff.preference_score(delta_speedup, delta_tokens_k)


def _draw_preference_regions(ax, *, tradeoff: TradeoffParams, x_radius: float, y_radius: float) -> None:
    import numpy as np

    xs = np.linspace(-x_radius, x_radius, 200)
    boundary = tradeoff.boundary_y(xs)
    y_top = y_radius * 1.12
    y_bot = -y_radius * 1.12
    triton = REGION_STYLE["triton"]
    cuda = REGION_STYLE["cuda"]

    ax.fill_between(
        xs,
        boundary,
        y_top,
        facecolor=triton["face"],
        alpha=0.95,
        edgecolor="none",
        zorder=0,
    )
    ax.fill_between(
        xs,
        y_bot,
        boundary,
        facecolor=cuda["face"],
        alpha=0.95,
        edgecolor="none",
        zorder=0,
    )


def _outside_legend(fig, ax) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    cuda = REGION_STYLE["cuda"]
    triton = REGION_STYLE["triton"]
    region_handles = [
        Patch(
            facecolor=cuda["face"],
            edgecolor=cuda["edge"],
            linewidth=1.2,
            label="CUDA preferred (P > 0)",
        ),
        Patch(
            facecolor=triton["face"],
            edgecolor=triton["edge"],
            linewidth=1.2,
            label="Triton preferred (P < 0)",
        ),
    ]
    model_handles = [
        Line2D(
            [0],
            [0],
            marker=MODEL_TYPE_STYLE["proprietary"]["marker"],
            color="w",
            markerfacecolor=MODEL_TYPE_STYLE["proprietary"]["color"],
            markeredgecolor="white",
            markeredgewidth=0.5,
            markersize=4.5,
            label="Proprietary",
            linestyle="None",
        ),
        Line2D(
            [0],
            [0],
            marker=MODEL_TYPE_STYLE["openweight"]["marker"],
            color="w",
            markerfacecolor=MODEL_TYPE_STYLE["openweight"]["color"],
            markeredgecolor="white",
            markeredgewidth=0.5,
            markersize=4.5,
            label="Open-weight",
            linestyle="None",
        ),
    ]
    legend_kw = {"frameon": False, "fontsize": 8, "handletextpad": 0.4, "borderpad": 0.15, "labelspacing": 0.25}
    pos = ax.get_position()
    legend_y = pos.y1 - 0.004
    region_legend = fig.legend(
        handles=region_handles,
        loc="lower left",
        bbox_to_anchor=(pos.x0, legend_y),
        ncol=1,
        title="Framework",
        title_fontsize=8,
        **legend_kw,
    )
    region_legend.get_title().set_fontweight("bold")
    fig.add_artist(region_legend)
    model_legend = fig.legend(
        handles=model_handles,
        loc="lower right",
        bbox_to_anchor=(pos.x1, legend_y),
        ncol=1,
        title="Type",
        title_fontsize=8,
        **legend_kw,
    )
    model_legend.get_title().set_fontweight("bold")


def _axis_guide(
    ax,
    *,
    x: float,
    y: float,
    text: str,
    ha: str,
    va: str,
    color: str = "#444444",
    rotation: float = 0,
    transform=None,
    fontweight: str = "normal",
) -> None:
    ax.text(
        x,
        y,
        text,
        transform=transform or ax.transAxes,
        ha=ha,
        va=va,
        rotation=rotation,
        fontsize=AXIS_GUIDE_FONTSIZE,
        fontweight=fontweight,
        color=color,
        clip_on=False,
    )


def plot_cuda_triton_delta(
    rows: list[dict],
    *,
    output: Path,
    tradeoff: TradeoffParams | None = None,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="white", context="paper", font_scale=1.0)
    plt.rcParams.update({"axes.labelweight": "bold"})

    params = tradeoff or default_tradeoff(rows)
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.grid(False)

    xs = [float(row["delta_speedup_cuda_minus_triton"]) for row in rows]
    ys = [float(row["delta_total_tokens_k_cuda_minus_triton"]) for row in rows]
    x_radius = max(abs(v) for v in xs) * 1.2
    y_radius = max(abs(v) for v in ys) * 1.12
    ax.set_xlim(-x_radius, x_radius)
    ax.set_ylim(-y_radius, y_radius)
    ax.set_box_aspect(1)

    _draw_preference_regions(ax, tradeoff=params, x_radius=x_radius, y_radius=y_radius)

    ax.axhline(0, color="#aaaaaa", linewidth=0.8, linestyle="--", zorder=1)
    ax.axvline(0, color="#aaaaaa", linewidth=0.8, linestyle="--", zorder=1)
    sns.despine(ax=ax)

    labeled_points: list[dict] = []
    for row in rows:
        model_type = row.get("model_type", "")
        style = MODEL_TYPE_STYLE.get(model_type, MODEL_TYPE_STYLE["openweight"])
        x = float(row["delta_speedup_cuda_minus_triton"])
        y = float(row["delta_total_tokens_k_cuda_minus_triton"])
        scatter_kw: dict = {
            "s": style["size"],
            "c": style["color"],
            "marker": style["marker"],
            "edgecolors": "white",
            "linewidths": 0.5,
            "alpha": 1.0,
            "zorder": 4,
        }
        ax.scatter(x, y, **scatter_kw)
        labeled_points.append(
            {
                "model": row["model"],
                "x": x,
                "y": y,
                "name": display_model(row["model"]),
            }
        )

    _annotate_model_labels(ax, labeled_points)

    ax.set_xlabel("Δ speedup", fontweight="bold", labelpad=1)
    ax.set_ylabel("Δ tokens (k)", labelpad=-3, fontweight="bold")

    cuda_c = REGION_STYLE["cuda"]["label"]
    triton_c = REGION_STYLE["triton"]["label"]

    _axis_guide(
        ax,
        x=0.97,
        y=0.03,
        text="Δ = CUDA − Triton",
        ha="right",
        va="bottom",
        color="#000000",
        fontweight="bold",
    )

    _axis_guide(
        ax,
        x=-0.12,
        y=0.85,
        text="→ Triton efficient",
        ha="center",
        va="center",
        rotation=90,
        color=triton_c,
    )
    _axis_guide(
        ax,
        x=-0.12,
        y=0.15,
        text="CUDA efficient ←",
        ha="center",
        va="center",
        rotation=90,
        color=cuda_c,
    )

    _axis_guide(ax, x=0.01, y=-0.08, text="Triton faster ←", ha="left", va="top", color=triton_c)
    _axis_guide(ax, x=0.99, y=-0.08, text="→ CUDA faster", ha="right", va="top", color=cuda_c)
    define_line, formula_line = params.caption_lines()
    ax.text(
        0.5,
        -0.28,
        define_line,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=TRADEOFF_CAPTION_FONTSIZE,
        color="#444444",
        fontstyle="italic",
        fontweight="normal",
    )
    ax.text(
        0.5,
        -0.36,
        formula_line,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=TRADEOFF_CAPTION_FONTSIZE,
        color="#444444",
        fontstyle="italic",
        fontweight="normal",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.28, right=0.92, bottom=0.22, top=0.88)
    _outside_legend(fig, ax)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def fmt_delta(value: str | float | None) -> str:
    if value in (None, ""):
        return "—"
    return f"{float(value):+.3f}"


def print_table(rows: list[dict]) -> None:
    print()
    print("| Rank | Model | Δ speedup | Δ total (k) | Speedup | Tokens |")
    print("| ---: | --- | ---: | ---: | --- | --- |")
    for row in rows:
        print(
            f"| {row['rank']} | {display_model(row['model'])} | "
            f"{fmt_delta(row['delta_speedup_cuda_minus_triton'])} | "
            f"{fmt_delta(row['delta_total_tokens_k_cuda_minus_triton'])} | "
            f"{row['speedup_winner']} | {row['token_winner']} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default="tpch")
    parser.add_argument("--gpu", default="h100")
    parser.add_argument("--scale-factor", type=float, default=10.0)
    parser.add_argument("--level", default=LEVEL)
    parser.add_argument("--results-dir", type=Path, default=_ROOT / "results")
    parser.add_argument("--no-plot", action="store_true", help="Skip figure generation.")
    parser.add_argument(
        "--tokens-per-pct-k",
        type=float,
        default=None,
        help="λ: k-tokens willing to spend per 1%% speedup (default: 10 = 10k per 1%%).",
    )
    args = parser.parse_args()

    out_path = analyze_cuda_triton_delta(
        benchmark=args.benchmark,
        gpu=args.gpu,
        scale_factor=args.scale_factor,
        results_dir=args.results_dir,
        level=args.level,
    )
    rows = read_csv(out_path)
    print(f"Wrote {out_path}")
    print_table(rows)

    if not args.no_plot:
        fig_path = figure_path(
            results_dir=args.results_dir,
            benchmark=args.benchmark,
            gpu=args.gpu,
            scale_factor=args.scale_factor,
            level=args.level,
        )
        tradeoff = resolve_tradeoff(
            rows,
            tokens_per_pct_k=args.tokens_per_pct_k,
        )
        plot_cuda_triton_delta(rows, output=fig_path, tradeoff=tradeoff)
        print(f"Wrote {fig_path}")
        d, f = tradeoff.caption_lines()
        print(f"Tradeoff: {d}; {f}")


if __name__ == "__main__":
    main()
