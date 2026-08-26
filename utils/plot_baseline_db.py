"""
Grouped bar chart of TPC-H query runtimes from a baseline_db wide CSV.

Run from repo root::

    poetry run python utils/plot_baseline_db.py

Writes two figures: default query order (Q1–Q22) and a table-count variant
(sorted with bracket annotations).
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.transforms import blended_transform_factory
from omegaconf import DictConfig

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.analyze_query_table_correlation import _table_counts

_DEFAULT_INPUT = _ROOT / "results/baseline_db/baseline_db_tpch_h100_sf10.csv"
_DEFAULT_OUTPUT = _ROOT / "results/figures/tpch_runtime_h100_sf10.png"
_DEFAULT_OUTPUT_WITH_TABLES = _ROOT / "results/figures/tpch_runtime_h100_sf10_tables.png"
_DEFAULT_SQL_DIR = _ROOT / "benchmarks/tpch/sql_queries"

# Legacy toggle; both variants are always written by default.
SHOW_TABLES_REFERENCED = True

_Y_MAX_MS = 120.0
_FIG_WIDTH = 7.2
_FIG_HEIGHT = 3.2
_FIG_HEIGHT_WITH_TABLES = 4.6
_BAR_WIDTH = 0.2
_GROUP_GAP = 0.28
_GRID_COLOR = "#dddddd"
_Y_LABEL_PAD = 0
_X_TICK_PAD = 0
_Y_TICK_PAD = 0
_Y_LABEL_COORDS_X = -0.045
_LEFT_MARGIN = 0.085
_TABLE_MARKER_COLOR = "#c62828"
# Table-count group bracket layout (axes coords; tune to shift brackets/labels).
_TABLE_GROUP_TICK_Y = -0.16
_TABLE_GROUP_LINE_Y = -0.22
_TABLE_GROUP_COUNT_Y = -0.24
_TABLE_GROUP_LINEWIDTH = 1.0
_TABLE_GROUP_BOTTOM_MARGIN = 0.30
_TABLE_LEGEND_LABEL = "# of tables referenced"

_QUERY_RE = re.compile(r"^q(\d+)$", re.IGNORECASE)

SYSTEMS = [
    ("sirius_ms", "Sirius"),
    ("torch_compile_ms", "TorchPlan (compile)"),
    ("azure_gpt_5_5_cuda_full_ms", "GPT-5.5"),
]

PALETTE = {
    "Sirius": "#2e7d32",
    "TorchPlan (compile)": "#d5d5d5",
    "GPT-5.5": "#5e35b1",
}

# X-axis label colors match the fastest system; TorchPlan uses darker gray for readability.
LABEL_PALETTE = {
    "Sirius": PALETTE["Sirius"],
    "TorchPlan (compile)": "#757575",
    "GPT-5.5": PALETTE["GPT-5.5"],
}


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _query_label(query_id: str) -> str:
    m = _QUERY_RE.match(query_id)
    if m:
        return f"Q{int(m.group(1))}"
    if query_id.lower() == "mean":
        return "Mean"
    return query_id


def _query_id_from_label(label: str) -> str | None:
    if label.lower() == "mean":
        return None
    m = re.match(r"^Q(\d+)$", label, re.IGNORECASE)
    if not m:
        return None
    return f"q{int(m.group(1)):02d}"


def _reorder_queries_by_table_count(
    df: pd.DataFrame,
    table_counts: dict[str, int],
) -> pd.DataFrame:
    query_order = list(df["query"].cat.categories)
    mean_label = "Mean"
    query_labels = [q for q in query_order if q != mean_label]

    def sort_key(label: str) -> tuple[int, int]:
        query_id = _query_id_from_label(label)
        count = table_counts.get(query_id, 0) if query_id else 0
        m = re.match(r"^Q(\d+)$", label, re.IGNORECASE)
        query_num = int(m.group(1)) if m else 999
        return (count, query_num)

    query_labels.sort(key=sort_key)
    if mean_label in query_order:
        query_labels.append(mean_label)

    df = df.copy()
    df["query"] = pd.Categorical(df["query"], categories=query_labels, ordered=True)
    return df


def _table_count_groups(
    query_order: list[str],
    table_counts: dict[str, int],
) -> list[tuple[int, int, int]]:
    """Return (start_idx, end_idx, table_count) for consecutive same-count queries."""
    groups: list[tuple[int, int, int]] = []
    i = 0
    while i < len(query_order):
        query = query_order[i]
        if query == "Mean":
            break
        query_id = _query_id_from_label(query)
        count = table_counts.get(query_id) if query_id else None
        if count is None:
            i += 1
            continue
        start = i
        while i < len(query_order):
            next_query = query_order[i]
            if next_query == "Mean":
                break
            next_id = _query_id_from_label(next_query)
            next_count = table_counts.get(next_id) if next_id else None
            if next_count != count:
                break
            i += 1
        groups.append((start, i - 1, count))
    return groups


def _draw_table_count_group_span(
    ax: plt.Axes,
    x_left: float,
    x_right: float,
    count: int,
    *,
    transform,
) -> None:
    """Draw a bracket span under a query group with the table count centered below."""
    line_kw = {
        "transform": transform,
        "color": _TABLE_MARKER_COLOR,
        "linewidth": _TABLE_GROUP_LINEWIDTH,
        "solid_capstyle": "round",
        "clip_on": False,
        "zorder": 2,
    }
    ax.plot([x_left, x_right], [_TABLE_GROUP_LINE_Y, _TABLE_GROUP_LINE_Y], **line_kw)
    ax.plot([x_left, x_left], [_TABLE_GROUP_TICK_Y, _TABLE_GROUP_LINE_Y], **line_kw)
    ax.plot([x_right, x_right], [_TABLE_GROUP_TICK_Y, _TABLE_GROUP_LINE_Y], **line_kw)
    ax.text(
        (x_left + x_right) / 2,
        _TABLE_GROUP_COUNT_Y,
        str(count),
        transform=transform,
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color=_TABLE_MARKER_COLOR,
        clip_on=False,
        zorder=2,
    )


def load_plot_data(path: Path) -> tuple[pd.DataFrame, str]:
    rows = _read_csv(path)
    benchmark = rows[0].get("benchmark", "tpch") if rows else "tpch"
    query_rows = [r for r in rows if _QUERY_RE.match(r["query_id"])]
    query_rows.sort(key=lambda r: int(_QUERY_RE.match(r["query_id"]).group(1)))

    mean_row = next((r for r in rows if r["query_id"].lower() == "mean"), None)
    if mean_row is not None:
        query_rows.append(mean_row)

    records: list[dict] = []
    for row in query_rows:
        label = _query_label(row["query_id"])
        for col, name in SYSTEMS:
            val = row.get(col, "")
            if val in (None, ""):
                continue
            records.append({"query": label, "system": name, "runtime_ms": float(val)})

    df = pd.DataFrame.from_records(records)
    query_order = [_query_label(r["query_id"]) for r in query_rows]
    df["query"] = pd.Categorical(df["query"], categories=query_order, ordered=True)
    system_order = [name for _, name in SYSTEMS]
    df["system"] = pd.Categorical(df["system"], categories=system_order, ordered=True)
    return df, str(benchmark)


def _leader_system_by_query(df: pd.DataFrame) -> dict[str, str]:
    """Return the fastest plotted system for each query label (including Mean)."""
    leaders: dict[str, str] = {}
    system_order = [name for _, name in SYSTEMS]
    for query in df["query"].cat.categories:
        subset = df[df["query"] == query]
        best_system: str | None = None
        best_time = float("inf")
        for system in system_order:
            rows = subset[subset["system"] == system]
            if rows.empty:
                continue
            runtime = float(rows["runtime_ms"].iloc[0])
            if runtime < best_time:
                best_time = runtime
                best_system = system
        if best_system is not None:
            leaders[str(query)] = best_system
    return leaders


def _color_xticklabels_by_leader(ax: plt.Axes, df: pd.DataFrame) -> None:
    leaders = _leader_system_by_query(df)
    for tick_label in ax.get_xticklabels():
        system = leaders.get(tick_label.get_text())
        if system is not None:
            tick_label.set_color(LABEL_PALETTE[system])


def plot_runtime(
    df: pd.DataFrame,
    *,
    output: Path,
    show_tables_referenced: bool = SHOW_TABLES_REFERENCED,
    table_counts: dict[str, int] | None = None,
) -> None:
    # Sized for a full-width two-column figure (~7 in); large bold text for print.
    plt.rcParams.update(
        {
            "font.size": 13,
            "font.weight": "bold",
            "axes.labelsize": 16,
            "axes.labelweight": "bold",
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "axes.linewidth": 1.2,
        }
    )
    sns.set_theme(style="white", context="paper")

    system_order = [name for _, name in SYSTEMS]
    query_order = list(df["query"].cat.categories)
    n_queries = len(query_order)
    n_systems = len(system_order)
    group_width = _BAR_WIDTH * n_systems
    group_step = group_width + _GROUP_GAP
    x_centers = np.arange(n_queries) * group_step

    table_count_groups: list[tuple[int, int, int]] = []
    if show_tables_referenced and table_counts:
        table_count_groups = _table_count_groups(query_order, table_counts)

    fig_height = _FIG_HEIGHT_WITH_TABLES if table_count_groups else _FIG_HEIGHT
    fig, ax = plt.subplots(figsize=(_FIG_WIDTH, fig_height))
    ax.set_axisbelow(True)
    bar_handles = []
    for hue_idx, system_name in enumerate(system_order):
        subset = df[df["system"] == system_name]
        values = [
            float(subset.loc[subset["query"] == query, "runtime_ms"].iloc[0])
            for query in query_order
        ]
        offsets = (hue_idx - (n_systems - 1) / 2) * _BAR_WIDTH
        bars = ax.bar(
            x_centers + offsets,
            values,
            width=_BAR_WIDTH,
            label=system_name,
            color=PALETTE[system_name],
            edgecolor="white",
            linewidth=0.4,
            align="center",
            zorder=3,
        )
        bar_handles.append(bars)

    ax.set_xticks(x_centers)
    ax.set_xticklabels(query_order)

    ax.set_xlabel("")
    ax.set_ylabel("Runtime (ms)", labelpad=_Y_LABEL_PAD)
    ax.yaxis.set_label_coords(_Y_LABEL_COORDS_X, 0.5)
    ax.tick_params(axis="x", pad=_X_TICK_PAD)
    ax.tick_params(axis="y", pad=_Y_TICK_PAD)
    for label in ax.get_yticklabels():
        label.set_fontweight("bold")
    plt.setp(ax.get_xticklabels(), rotation=90, va="top", ha="center")
    for tick_label in ax.get_xticklabels():
        tick_label.set_fontweight("bold")
    _color_xticklabels_by_leader(ax, df)

    legend_handles = list(bar_handles)
    legend_labels = list(system_order)

    if show_tables_referenced and table_counts:
        from matplotlib.lines import Line2D

        legend_handles.append(
            Line2D(
                [],
                [],
                marker="$N$",
                linestyle="none",
                markersize=9,
                color=_TABLE_MARKER_COLOR,
                markerfacecolor=_TABLE_MARKER_COLOR,
                markeredgecolor=_TABLE_MARKER_COLOR,
            )
        )
        legend_labels.append(_TABLE_LEGEND_LABEL)

    legend = ax.legend(
        legend_handles,
        legend_labels,
        title="",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=len(legend_handles),
        frameon=False,
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")
    if show_tables_referenced and table_counts:
        table_label_trans = blended_transform_factory(ax.transData, ax.transAxes)
        for start, end, count in table_count_groups:
            x_left = x_centers[start] - group_width / 2
            x_right = x_centers[end] + group_width / 2
            _draw_table_count_group_span(
                ax,
                x_left,
                x_right,
                count,
                transform=table_label_trans,
            )
    ax.set_ylim(bottom=0, top=_Y_MAX_MS)
    ax.yaxis.grid(True, color=_GRID_COLOR, linewidth=0.6, zorder=0)
    ax.xaxis.grid(False)
    half_span = group_width / 2 + _GROUP_GAP / 2
    ax.set_xlim(-half_span, x_centers[-1] + half_span)
    sns.despine(ax=ax)
    ax.spines["top"].set_visible(False)

    output.parent.mkdir(parents=True, exist_ok=True)
    bottom_margin = _TABLE_GROUP_BOTTOM_MARGIN if table_count_groups else 0.16
    fig.subplots_adjust(left=_LEFT_MARGIN, bottom=bottom_margin, right=0.97, top=0.72)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def run_plot_baseline_db(
    *,
    input_csv: Path,
    output_figure: Path,
    sql_queries_dir: Path,
    show_tables_referenced: bool = SHOW_TABLES_REFERENCED,
) -> Path:
    if not input_csv.is_file():
        raise FileNotFoundError(f"Missing {input_csv}")

    df, benchmark = load_plot_data(input_csv)
    if df.empty:
        raise ValueError(f"No plottable rows in {input_csv}")

    table_counts = (
        _table_counts(benchmark, sql_queries_dir) if show_tables_referenced else None
    )
    plot_df = df
    if show_tables_referenced and table_counts:
        plot_df = _reorder_queries_by_table_count(df, table_counts)
    plot_runtime(
        plot_df,
        output=output_figure,
        show_tables_referenced=show_tables_referenced,
        table_counts=table_counts,
    )
    print(f"Wrote {output_figure}")
    return output_figure


def run_plot_baseline_db_both(
    *,
    input_csv: Path,
    output_figure: Path,
    output_figure_with_tables: Path,
    sql_queries_dir: Path,
) -> tuple[Path, Path]:
    if not input_csv.is_file():
        raise FileNotFoundError(f"Missing {input_csv}")

    df, benchmark = load_plot_data(input_csv)
    if df.empty:
        raise ValueError(f"No plottable rows in {input_csv}")

    table_counts = _table_counts(benchmark, sql_queries_dir)
    plot_runtime(
        df,
        output=output_figure,
        show_tables_referenced=False,
        table_counts=None,
    )
    print(f"Wrote {output_figure}")

    plot_runtime(
        _reorder_queries_by_table_count(df, table_counts),
        output=output_figure_with_tables,
        show_tables_referenced=True,
        table_counts=table_counts,
    )
    print(f"Wrote {output_figure_with_tables}")
    return output_figure, output_figure_with_tables


@hydra.main(version_base=None, config_path="conf", config_name="plot_baseline_db")
def main(cfg: DictConfig) -> None:
    run_plot_baseline_db_both(
        input_csv=_ROOT / str(cfg.input_csv),
        output_figure=_ROOT / str(cfg.output_figure),
        output_figure_with_tables=_ROOT / str(cfg.output_figure_with_tables),
        sql_queries_dir=_ROOT / str(cfg.sql_queries_dir),
    )


if __name__ == "__main__":
    main()
