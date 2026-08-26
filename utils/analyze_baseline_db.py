"""
Query-wise timing comparison: LLM kernel-plan combos vs DuckDB and Sirius baselines.

Reads model/framework/level timings from ``results/query_timing_<benchmark>.csv`` and
DuckDB / Sirius medians from ``logs/baseline_db`` JSON artifacts. Writes a wide CSV
(queries as rows, each combo + duckdb + sirius as columns).

Run from repo root::

    poetry run python utils/analyze_baseline_db.py
    poetry run python utils/analyze_baseline_db.py benchmark=tpch scale_factor=10
    poetry run python utils/analyze_baseline_db.py \\
        'combinations=[{model: azure/gpt-5.5, framework: cuda, level: full}]'
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kernel_plans.utils import sf_tag
from results.paths import DUCKDB_BASELINE_JSON_NAME, SIRIUS_BASELINE_JSON_NAME

FIXED_COLUMNS = ("benchmark", "scale_factor", "gpu", "query_id")
DUCKDB_TRACK = "duckdb"
SIRIUS_TRACK = "sirius"
TORCH_EAGER_TRACK = "torch_eager"
TORCH_COMPILE_TRACK = "torch_compile"
TORCH_BASELINE_MODELS = {
    "baseline_torch_eager": TORCH_EAGER_TRACK,
    "baseline_torch_compile": TORCH_COMPILE_TRACK,
}


def _time_col(track: str) -> str:
    return f"{track}_ms"


def _speedup_col(track: str) -> str:
    return f"{track}_vs_tc"


def _speedup_vs_tc(compile_ms: float | None, time_ms: float | None) -> float | str:
    if compile_ms is None or time_ms is None or time_ms <= 0:
        return ""
    return round(compile_ms / time_ms, 3)


def _best_track(row: dict, tracks: list[str], track_labels: dict[str, str]) -> str:
    best_track = ""
    best_ms: float | None = None
    for track in tracks:
        val = row.get(_time_col(track), "")
        if val in (None, ""):
            continue
        ms = float(val)
        if best_ms is None or ms < best_ms:
            best_ms = ms
            best_track = track
    return track_labels.get(best_track, best_track) if best_track else ""


def _aggregate_track_ms(query_rows: list[dict], track: str) -> tuple[float, int]:
    total = 0.0
    count = 0
    for row in query_rows:
        val = row.get(_time_col(track), "")
        if val in (None, ""):
            continue
        total += float(val)
        count += 1
    return total, count


def _sum_track_ms(query_rows: list[dict], track: str) -> float | None:
    total, count = _aggregate_track_ms(query_rows, track)
    return round(total, 3) if count else None


def _mean_track_ms(query_rows: list[dict], track: str) -> float | None:
    total, count = _aggregate_track_ms(query_rows, track)
    return round(total / count, 3) if count else None


def _mean_track_speedup(query_rows: list[dict], track: str) -> float | str:
    total = 0.0
    count = 0
    for row in query_rows:
        val = row.get(_speedup_col(track), "")
        if val in (None, ""):
            continue
        total += float(val)
        count += 1
    return round(total / count, 3) if count else ""


def _overall_summary_row(
    query_rows: list[dict],
    tracks: list[str],
    *,
    benchmark: str,
    sf_label: str,
    gpu: str,
    track_labels: dict[str, str],
) -> dict:
    row: dict = {
        "benchmark": benchmark,
        "scale_factor": sf_label,
        "gpu": gpu,
        "query_id": "overall",
    }
    tc_total = _sum_track_ms(query_rows, TORCH_COMPILE_TRACK)
    for track in tracks:
        track_total = _sum_track_ms(query_rows, track)
        row[_time_col(track)] = track_total if track_total is not None else ""
        if track == TORCH_COMPILE_TRACK:
            row[_speedup_col(track)] = 1.0 if track_total is not None else ""
        else:
            row[_speedup_col(track)] = _speedup_vs_tc(tc_total, track_total)
    row["best"] = _best_track(row, tracks, track_labels)
    return row


def _mean_summary_row(
    query_rows: list[dict],
    tracks: list[str],
    *,
    benchmark: str,
    sf_label: str,
    gpu: str,
    track_labels: dict[str, str],
) -> dict:
    row: dict = {
        "benchmark": benchmark,
        "scale_factor": sf_label,
        "gpu": gpu,
        "query_id": "mean",
    }
    for track in tracks:
        track_mean = _mean_track_ms(query_rows, track)
        row[_time_col(track)] = track_mean if track_mean is not None else ""
        if track == TORCH_COMPILE_TRACK:
            row[_speedup_col(track)] = 1.0 if track_mean is not None else ""
        else:
            row[_speedup_col(track)] = _mean_track_speedup(query_rows, track)
    row["best"] = _best_track(row, tracks, track_labels)
    return row


def _track_columns(tracks: list[str]) -> list[str]:
    return [_time_col(track) for track in tracks] + [_speedup_col(track) for track in tracks]


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sf_label(sf: float) -> str:
    return sf_tag(float(sf))


def _combo_label(model: str, framework: str, level: str) -> str:
    return f"{model} {framework}/{level}"


def _combo_column(model: str, framework: str, level: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", _combo_label(model, framework, level)).strip("_")


def _parse_str_list(value) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _parse_combinations(cfg: DictConfig) -> list[tuple[str, str, str]]:
    raw = cfg.get("combinations")
    if raw not in (None, "", []):
        combos: list[tuple[str, str, str]] = []
        for item in OmegaConf.to_container(raw, resolve=True):
            if isinstance(item, dict):
                combos.append((str(item["model"]), str(item["framework"]), str(item["level"])))
            elif isinstance(item, (list, tuple)) and len(item) == 3:
                combos.append((str(item[0]), str(item[1]), str(item[2])))
            else:
                raise ValueError(f"Invalid combination entry: {item!r}")
        return combos

    models = _parse_str_list(OmegaConf.to_container(cfg.get("models", []), resolve=True))
    frameworks = _parse_str_list(OmegaConf.to_container(cfg.get("frameworks", []), resolve=True))
    levels = _parse_str_list(OmegaConf.to_container(cfg.get("levels", []), resolve=True))
    if not models or not frameworks or not levels:
        raise ValueError("Set combinations or non-empty models, frameworks, and levels")
    return [(m, f, l) for m in models for f in frameworks for l in levels]


def _load_query_timing_rows(
    benchmark: str,
    scale_factor: float,
    gpu: str,
    results_dir: Path,
) -> list[dict]:
    path = results_dir / f"query_timing_{benchmark}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path} (run prepare_results for {benchmark} first)")
    sf = float(scale_factor)
    return [
        row
        for row in _read_csv(path)
        if row.get("benchmark") == benchmark
        and row.get("gpu") == gpu
        and float(row["scale_factor"]) == sf
    ]


def _model_query_times(
    rows: list[dict],
    combinations: list[tuple[str, str, str]],
) -> dict[tuple[str, str, str], dict[str, float]]:
    combo_set = set(combinations)
    out: dict[tuple[str, str, str], dict[str, float]] = {key: {} for key in combinations}
    for row in rows:
        if row.get("run_kind") != "model":
            continue
        key = (row.get("model", ""), row.get("framework", ""), row.get("level", ""))
        if key not in combo_set:
            continue
        median = row.get("time_median_ms")
        if median in (None, ""):
            continue
        out[key][row["query_id"]] = round(float(median), 3)
    return out


def _torch_baseline_times(rows: list[dict]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {track: {} for track in TORCH_BASELINE_MODELS.values()}
    for row in rows:
        if row.get("run_kind") != "baseline":
            continue
        track = TORCH_BASELINE_MODELS.get(row.get("model", ""))
        if track is None:
            continue
        median = row.get("time_median_ms")
        if median in (None, ""):
            continue
        out[track][row["query_id"]] = round(float(median), 3)
    return out


def _load_baseline_json(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing baseline JSON: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    medians: dict[str, float] = {}
    for query_id, timing in sorted((data.get("queries") or {}).items()):
        median = timing.get("median_ms")
        if median not in (None, ""):
            medians[query_id] = round(float(median), 3)
    return medians


def analyze_baseline_db(
    *,
    benchmark: str,
    scale_factor: float,
    gpu: str,
    cpu: str,
    combinations: list[tuple[str, str, str]],
    results_dir: Path,
    baseline_db_logs_dir: Path,
    output_dir: Path,
    include_duckdb: bool = True,
    include_sirius: bool = True,
    include_torch: bool = True,
) -> Path:
    timing_rows = _load_query_timing_rows(benchmark, scale_factor, gpu, results_dir)
    model_times = _model_query_times(timing_rows, combinations)
    torch_times = _torch_baseline_times(timing_rows) if include_torch else {}

    sf_label = _sf_label(scale_factor)
    duckdb_path = (
        baseline_db_logs_dir / benchmark / sf_label / cpu / DUCKDB_BASELINE_JSON_NAME
    )
    sirius_path = (
        baseline_db_logs_dir / benchmark / sf_label / gpu / SIRIUS_BASELINE_JSON_NAME
    )

    duckdb_times: dict[str, float] = {}
    sirius_times: dict[str, float] = {}
    if include_duckdb:
        duckdb_times = _load_baseline_json(duckdb_path)
    if include_sirius:
        sirius_times = _load_baseline_json(sirius_path)

    compile_times: dict[str, float] = {}
    if include_torch:
        compile_times = dict(torch_times.get(TORCH_COMPILE_TRACK, {}))

    tracks: list[str] = []
    if include_torch:
        tracks.extend([TORCH_EAGER_TRACK, TORCH_COMPILE_TRACK])
    combo_tracks = [_combo_column(m, f, l) for m, f, l in combinations]
    tracks.extend(combo_tracks)
    if include_duckdb:
        tracks.append(DUCKDB_TRACK)
    if include_sirius:
        tracks.append(SIRIUS_TRACK)

    track_labels: dict[str, str] = {
        TORCH_EAGER_TRACK: "torch_eager",
        TORCH_COMPILE_TRACK: "torch_compile",
        DUCKDB_TRACK: "duckdb",
        SIRIUS_TRACK: "sirius",
    }
    for (model, framework, level), track in zip(combinations, combo_tracks):
        track_labels[track] = _combo_label(model, framework, level)

    fieldnames = list(FIXED_COLUMNS) + _track_columns(tracks) + ["best"]

    query_ids: set[str] = set()
    for times in model_times.values():
        query_ids.update(times)
    query_ids.update(duckdb_times)
    query_ids.update(sirius_times)
    if include_torch:
        for times in torch_times.values():
            query_ids.update(times)

    def _fill_track(row: dict, track: str, time_ms: float | None, *, is_torch_compile: bool = False) -> None:
        row[_time_col(track)] = time_ms if time_ms is not None else ""
        if is_torch_compile and time_ms is not None:
            row[_speedup_col(track)] = 1.0
        else:
            compile_ms = compile_times.get(query_id)
            row[_speedup_col(track)] = _speedup_vs_tc(compile_ms, time_ms)

    out_rows: list[dict] = []
    for query_id in sorted(query_ids):
        row: dict = {
            "benchmark": benchmark,
            "scale_factor": sf_label,
            "gpu": gpu,
            "query_id": query_id,
        }
        if include_torch:
            _fill_track(row, TORCH_EAGER_TRACK, torch_times.get(TORCH_EAGER_TRACK, {}).get(query_id))
            _fill_track(
                row,
                TORCH_COMPILE_TRACK,
                torch_times.get(TORCH_COMPILE_TRACK, {}).get(query_id),
                is_torch_compile=True,
            )
        for (model, framework, level), track in zip(combinations, combo_tracks):
            _fill_track(row, track, model_times.get((model, framework, level), {}).get(query_id))
        if include_duckdb:
            _fill_track(row, DUCKDB_TRACK, duckdb_times.get(query_id))
        if include_sirius:
            _fill_track(row, SIRIUS_TRACK, sirius_times.get(query_id))
        row["best"] = _best_track(row, tracks, track_labels)
        out_rows.append(row)

    query_rows = list(out_rows)
    out_rows.append(
        _overall_summary_row(
            query_rows,
            tracks,
            benchmark=benchmark,
            sf_label=sf_label,
            gpu=gpu,
            track_labels=track_labels,
        )
    )
    out_rows.append(
        _mean_summary_row(
            query_rows,
            tracks,
            benchmark=benchmark,
            sf_label=sf_label,
            gpu=gpu,
            track_labels=track_labels,
        )
    )

    out_path = output_dir / f"baseline_db_{benchmark}_{gpu}_{sf_label}.csv"
    _write_csv(out_path, out_rows, fieldnames)

    print(f"benchmark: {benchmark}  gpu: {gpu}  scale_factor: {sf_label}  cpu: {cpu}")
    print(f"query_timing: {results_dir / f'query_timing_{benchmark}.csv'}")
    if include_duckdb:
        print(f"duckdb json: {duckdb_path}  ({len(duckdb_times)} queries)")
    if include_sirius:
        print(f"sirius json: {sirius_path}  ({len(sirius_times)} queries)")
    if include_torch:
        print(
            f"torch baselines: eager={len(torch_times.get(TORCH_EAGER_TRACK, {}))} queries"
            f"  compile={len(torch_times.get(TORCH_COMPILE_TRACK, {}))} queries"
        )
    print()
    print(f"Model/framework/level combinations ({len(combinations)}):")
    for model, framework, level in combinations:
        count = len(model_times.get((model, framework, level), {}))
        print(f"  {_combo_label(model, framework, level)}: {count} queries")
    print()
    print(f"Output queries ({len(query_ids)}):")
    print(f"  {', '.join(sorted(query_ids)) if query_ids else '(none)'}")
    overall = out_rows[-2]
    mean = out_rows[-1]
    print()
    print(f"Overall time (ms): tc={overall.get(_time_col(TORCH_COMPILE_TRACK), '')}")
    for track in tracks:
        if track == TORCH_COMPILE_TRACK:
            continue
        label = track_labels.get(track, track)
        print(
            f"  {label}: {overall.get(_time_col(track), '')} ms"
            f"  ({overall.get(_speedup_col(track), '')}x vs tc)"
        )
    print()
    print(f"Mean time (ms): tc={mean.get(_time_col(TORCH_COMPILE_TRACK), '')}")
    for track in tracks:
        if track == TORCH_COMPILE_TRACK:
            continue
        label = track_labels.get(track, track)
        print(
            f"  {label}: {mean.get(_time_col(track), '')} ms"
            f"  ({mean.get(_speedup_col(track), '')}x vs tc)"
        )
    print()
    print(f"Wrote {out_path}")

    return out_path


@hydra.main(version_base=None, config_path="conf", config_name="analyze_baseline_db")
def main(cfg: DictConfig) -> None:
    results_dir = Path(cfg.results_dir)
    if not results_dir.is_absolute():
        results_dir = _ROOT / results_dir
    baseline_db_logs_dir = Path(cfg.baseline_db_logs_dir)
    if not baseline_db_logs_dir.is_absolute():
        baseline_db_logs_dir = _ROOT / baseline_db_logs_dir
    output_dir = Path(cfg.output_dir)
    if not output_dir.is_absolute():
        output_dir = _ROOT / output_dir

    combinations = _parse_combinations(cfg)

    analyze_baseline_db(
        benchmark=str(cfg.benchmark),
        scale_factor=float(cfg.scale_factor),
        gpu=str(cfg.gpu),
        cpu=str(cfg.cpu),
        combinations=combinations,
        results_dir=results_dir,
        baseline_db_logs_dir=baseline_db_logs_dir,
        output_dir=output_dir,
        include_duckdb=bool(cfg.get("include_duckdb", True)),
        include_sirius=bool(cfg.get("include_sirius", True)),
        include_torch=bool(cfg.get("include_torch", True)),
    )


if __name__ == "__main__":
    main()
