"""
Pass rate vs speedup scatter for the compact leaderboard (paper Figure 1 teaser).

Marker area encodes mean LLM refinement rounds per query. Sirius is labeled
on its vertical reference line; Type and Repair loop legends sit inside the
plot at the lower right.

Run from repo root::

    poetry run python utils/plot_leaderboard_teaser.py
    poetry run python utils/plot_leaderboard_teaser.py --benchmark tpch --gpu h100 --scale-factor 10
    poetry run python utils/plot_leaderboard_teaser.py --output results/figures/my_teaser.png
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

_DEFAULT_BENCHMARK = "tpch"
_DEFAULT_GPU = "h100"
_DEFAULT_SCALE_FACTOR = 10.0

FIG_SIZE = (3.8, 3.6)
MODEL_LABEL_FONTSIZE = 5.5
LEGEND_FONTSIZE = 6.5
LEGEND_TITLE_FONTSIZE = 6.5
BASELINE_LABEL_FONTSIZE = 6.5
# area(1)=16, area(5)=70 — smaller 1-round markers, unchanged 5-round max.
ROUND_MARKER_BASE = 2.0
ROUND_MARKER_SCALE = 13.6

MODEL_LABELS = {
    "azure/gpt-5.5": "GPT-5.5",
    "aws/claude-sonnet-4-6": "Sonnet 4.6",
    "aws/claude-opus-4-7": "Opus 4.7",
    "gcp/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "aws/claude-haiku-4-5": "Haiku 4.5",
    "Qwen/Qwen3.5-397B-A17B-FP8": "Qwen3.5-397B",
    "openai/gpt-oss-120b": "GPT-OSS-120B",
    "deepseek-ai/DeepSeek-V4-Flash": "DeepSeek V4",
    "MiniMaxAI/MiniMax-M2.5": "MiniMax-M2.5",
    "mistralai/Devstral-2-123B-Instruct-2512": "Devstral-2-123B",
}

# Per-model label offset in points (dx, dy) from marker.
DEFAULT_LABEL_OFFSET = (4, 0)
MODEL_LABEL_OFFSETS: dict[str, tuple[float, float]] = {
    "azure/gpt-5.5": (4, 0),
    "aws/claude-sonnet-4-6": (4, 0),
    "aws/claude-opus-4-7": (-4, 0),
    "gcp/gemini-3.1-pro-preview": (4, 0),
    "aws/claude-haiku-4-5": (-4, 0),
    "Qwen/Qwen3.5-397B-A17B-FP8": (-4, 0),
    "openai/gpt-oss-120b": (-4, 0),
    "deepseek-ai/DeepSeek-V4-Flash": (-4, 0),
    "MiniMaxAI/MiniMax-M2.5": (-4, 0),
    "mistralai/Devstral-2-123B-Instruct-2512": (4, 0),
}

MODEL_LABEL_HA: dict[str, str] = {
    "aws/claude-opus-4-7": "right",
    "Qwen/Qwen3.5-397B-A17B-FP8": "right",
    "aws/claude-haiku-4-5": "right",
    "openai/gpt-oss-120b": "right",
    "deepseek-ai/DeepSeek-V4-Flash": "right",
    "MiniMaxAI/MiniMax-M2.5": "right",
}

# Match utils/analyze_cuda_triton_delta.py model-type colors; both use filled circles here.
MODEL_TYPE_STYLE = {
    "proprietary": {"color": "#5e35b1", "marker": "o", "label": "Proprietary"},
    "openweight": {"color": "#c62828", "marker": "o", "label": "Open-weight"},
}

BASELINE_LINES = {
    "sirius": {
        "color": "#2e7d32",
        "label": "Sirius",
    },
}

SIRIUS_LABEL_Y = 70.0
SIRIUS_LABEL_X_OFFSET = 0.022

SIZE_LEGEND_ROUNDS = (1.0, 3.0, 5.0)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def display_model(model: str) -> str:
    return MODEL_LABELS.get(model, model.split("/")[-1])


def marker_area_for_rounds(rounds: float) -> float:
    return ROUND_MARKER_BASE + ROUND_MARKER_SCALE * rounds


def legend_markersize_for_rounds(rounds: float) -> float:
    """Match scatter ``s=`` area to Line2D marker diameter in points."""
    return marker_area_for_rounds(rounds) ** 0.5


def compact_leaderboard_path(results_dir: Path, benchmark: str, gpu: str, scale_factor: float) -> Path:
    sf = sf_tag(scale_factor)
    return results_dir / "leaderboards-compact" / f"{benchmark}_{sf}_{gpu}.csv"


def full_leaderboard_path(results_dir: Path, benchmark: str, gpu: str, scale_factor: float) -> Path:
    sf = sf_tag(scale_factor)
    return results_dir / "leaderboards" / f"{benchmark}_{sf}_{gpu}.csv"


def default_output_path(results_dir: Path, benchmark: str, gpu: str, scale_factor: float) -> Path:
    sf = sf_tag(scale_factor)
    return results_dir / "figures" / f"leaderboard_teaser_{benchmark}_{gpu}_{sf}.png"


def load_model_points(compact_path: Path) -> list[dict]:
    rows = read_csv(compact_path)
    points: list[dict] = []
    for row in rows:
        if row.get("run_kind") != "model":
            continue
        speedup = parse_float(row.get("overall_speedup_vs_torch_compile"))
        pass_rate = parse_float(row.get("functional_correctness_pass_rate"))
        rounds = parse_float(row.get("mean_num_rounds"))
        if speedup is None or pass_rate is None or rounds is None:
            continue
        points.append(
            {
                "model": row["model"],
                "name": display_model(row["model"]),
                "speedup": speedup,
                "pass_rate": pass_rate,
                "rounds": rounds,
                "model_type": row.get("model_type", ""),
            }
        )
    return points


def load_baseline_speedups(full_path: Path, *, include: tuple[str, ...]) -> dict[str, float]:
    rows = read_csv(full_path)
    speedups: dict[str, float] = {}
    for model in include:
        row = next((r for r in rows if r.get("model") == model and r.get("run_kind") == "baseline"), None)
        if row is None:
            continue
        speedup = parse_float(row.get("overall_speedup_vs_torch_compile"))
        if speedup is not None:
            speedups[model] = speedup
    return speedups


def _scatter_model_points(ax, model_points: list[dict]) -> None:
    for model_type, style in MODEL_TYPE_STYLE.items():
        subset = [p for p in model_points if p["model_type"] == model_type]
        if not subset:
            continue
        ax.scatter(
            [p["speedup"] for p in subset],
            [p["pass_rate"] for p in subset],
            s=[marker_area_for_rounds(p["rounds"]) for p in subset],
            c=style["color"],
            marker=style["marker"],
            edgecolors="white",
            linewidths=0.5,
            alpha=0.95,
            zorder=4,
        )


def _draw_baseline_vlines(ax, baseline_speedups: dict[str, float]) -> None:
    for model, speedup in baseline_speedups.items():
        style = BASELINE_LINES[model]
        color = style["color"]
        ax.axvline(speedup, color=color, linewidth=1.0, linestyle="--", zorder=1)
        ax.text(
            speedup + SIRIUS_LABEL_X_OFFSET,
            SIRIUS_LABEL_Y,
            style["label"],
            rotation=90,
            va="center",
            ha="left",
            fontsize=BASELINE_LABEL_FONTSIZE,
            color=color,
            fontweight="bold",
            clip_on=False,
            zorder=2,
        )


def _annotate_model_labels(ax, model_points: list[dict]) -> None:
    for point in model_points:
        model = point["model"]
        dx, dy = MODEL_LABEL_OFFSETS.get(model, DEFAULT_LABEL_OFFSET)
        ha = MODEL_LABEL_HA.get(model, "left")
        ax.annotate(
            point["name"],
            xy=(point["speedup"], point["pass_rate"]),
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


def _rounds_legend_handles() -> tuple[list, list[str]]:
    from matplotlib.lines import Line2D

    handles: list = []
    labels: list[str] = []
    for rounds in SIZE_LEGEND_ROUNDS:
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=legend_markersize_for_rounds(rounds),
                markerfacecolor="#dddddd",
                markeredgecolor="#444444",
                markeredgewidth=0.5,
            )
        )
        label = f"{rounds:g} round" if rounds == 1.0 else f"{rounds:g} rounds"
        labels.append(label)
    return handles, labels


def _type_legend_handles() -> tuple[list, list[str]]:
    from matplotlib.lines import Line2D

    ref_size = legend_markersize_for_rounds(1.0)
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=MODEL_TYPE_STYLE["proprietary"]["marker"],
            markersize=ref_size,
            markerfacecolor=MODEL_TYPE_STYLE["proprietary"]["color"],
            markeredgecolor="white",
            markeredgewidth=0.5,
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker=MODEL_TYPE_STYLE["openweight"]["marker"],
            markersize=ref_size,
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
    return legend


def _draw_inset_legends(ax) -> None:
    type_handles, type_labels = _type_legend_handles()
    rounds_handles, rounds_labels = _rounds_legend_handles()

    type_legend = _styled_legend(ax, type_handles, type_labels, title="Type", bbox=(1, 0.01))
    ax.add_artist(type_legend)
    _styled_legend(ax, rounds_handles, rounds_labels, title="Repair loop", bbox=(1, 0.15))


def plot_leaderboard_teaser(
    model_points: list[dict],
    baseline_speedups: dict[str, float],
    *,
    output: Path,
    benchmark: str,
    gpu: str,
    scale_factor: float,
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

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.grid(False)

    ax.set_xlabel("Speedup vs. TorchPlan", labelpad=1)
    ax.set_ylabel("Pass rate (%)", labelpad=-2)
    ax.set_xlim(0.95, 2.35)
    ax.set_ylim(38, 102)
    ax.set_xticks([1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2])
    ax.set_yticks([40, 50, 60, 70, 80, 90, 100])

    _draw_baseline_vlines(ax, baseline_speedups)
    _scatter_model_points(ax, model_points)
    _annotate_model_labels(ax, model_points)

    _draw_inset_legends(ax)

    sns.despine(ax=ax)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.16)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default=_DEFAULT_BENCHMARK)
    parser.add_argument("--gpu", default=_DEFAULT_GPU)
    parser.add_argument("--scale-factor", type=float, default=_DEFAULT_SCALE_FACTOR)
    parser.add_argument("--results-dir", type=Path, default=_ROOT / "results")
    parser.add_argument("--output", type=Path, default=None, help="Output PNG path.")
    parser.add_argument(
        "--no-baselines",
        action="store_true",
        help="Omit Sirius reference line.",
    )
    args = parser.parse_args()

    compact_path = compact_leaderboard_path(args.results_dir, args.benchmark, args.gpu, args.scale_factor)
    if not compact_path.is_file():
        raise FileNotFoundError(f"Missing compact leaderboard: {compact_path}")

    model_points = load_model_points(compact_path)
    if not model_points:
        raise ValueError(f"No model rows in {compact_path}")

    baseline_speedups: dict[str, float] = {}
    if not args.no_baselines:
        full_path = full_leaderboard_path(args.results_dir, args.benchmark, args.gpu, args.scale_factor)
        if not full_path.is_file():
            raise FileNotFoundError(f"Missing full leaderboard for baselines: {full_path}")
        baseline_speedups = load_baseline_speedups(full_path, include=("sirius",))

    output = args.output or default_output_path(
        args.results_dir, args.benchmark, args.gpu, args.scale_factor
    )
    plot_leaderboard_teaser(
        model_points,
        baseline_speedups,
        output=output,
        benchmark=args.benchmark,
        gpu=args.gpu,
        scale_factor=args.scale_factor,
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
