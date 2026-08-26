"""
Generate optimized kernel plans with correctness + speedup feedback loop.

Correctness is checked against the baseline torch plan; speedup vs baseline
torch.compile at run_query level (median after warmup).

Run from repo root:

    poetry run python kernel_plans/generate_kernel_plans.py

Override defaults via Hydra (see ``kernel_plans/conf/generate_kernel_plans.yaml``)::

    poetry run python kernel_plans/generate_kernel_plans.py benchmark=tpcds scale_factor=1 limit=5
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig
from tqdm.auto import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kernel_plans.benchmark_kernel_plans import (  # noqa: E402
    benchmark_candidate,
    load_baseline_timing_index,
    load_baseline_validation_index,
    prepare_baseline,
)
from kernel_plans.utils import (  # noqa: E402
    baseline_plan_path,
    bench_had_cuda_error,
    compose_prompt,
    data_path,
    describe_stats,
    format_duration,
    format_llm_conversation,
    llm_client,
    llm_hit_output_limit,
    llm_output,
    llm_responses_create,
    llm_usage,
    load_tables,
    log_df,
    log_dir,
    output_dir,
    parse_python_fence,
    query_had_cuda_error,
    release_gpu_memory,
    recover_after_query,
    reset_run_dir,
    resolve_gpu,
    setup_logging,
    configure_cudf_io_env,
    worker_subprocess_env,
    progress_phase,
    refresh_postfix_from_progress,
    log_timestamp,
    sql_path,
)


def _token_count(tok: dict | None, key: str) -> int | None:
    if not tok:
        return None
    v = tok.get(key)
    return int(v) if v is not None else None


def _nonempty_output_queries(out_dir: Path) -> list[str]:
    return sorted(
        p.stem
        for p in out_dir.glob("q*.py")
        if p.is_file() and p.stat().st_size > 0
    )


_RESUME_TERMINAL_STATUSES = frozenset(
    {"pass", "no_speedup", "fail", "skip", "no_rounds", "error_baseline_invalid"}
)


def _query_run_complete(q: str, out_dir: Path, ldir: Path) -> bool:
    """True when a prior run finished (skip on resume; includes correct no_speedup)."""
    py = out_dir / f"{q}.py"
    if not py.is_file() or py.stat().st_size == 0:
        return False
    rp = ldir / "queries" / q / "results.json"
    if not rp.is_file():
        return False
    try:
        data = json.loads(rp.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if bool(data.get("passed")) or data.get("status") == "pass":
        return True
    final_status = data.get("final_status")
    if final_status in _RESUME_TERMINAL_STATUSES:
        return True
    # Older results.json without final_status
    if data.get("correct") and final_status is None:
        return True
    return False


def queries_needing_work(sql_files: list[Path], out_dir: Path, ldir: Path) -> list[Path]:
    """SQL files whose query still needs a run (incomplete / crashed / no terminal results.json)."""
    return [sf for sf in sql_files if not _query_run_complete(sf.stem, out_dir, ldir)]


def load_saved_summaries(ldir: Path, queries: list[str]) -> dict[str, dict]:
    """Reload per-query state from a prior run (main JSON and/or ``queries/<q>/results.json``)."""
    out: dict[str, dict] = {}
    main_json = ldir / "generate_kernel_plans.json"
    if main_json.is_file():
        try:
            data = json.loads(main_json.read_text(encoding="utf-8"))
            for q, summary in (data.get("queries") or {}).items():
                if q in queries:
                    out[q] = summary
        except json.JSONDecodeError:
            pass
    for q in queries:
        if q in out:
            continue
        rp = ldir / "queries" / q / "results.json"
        if rp.is_file():
            try:
                out[q] = json.loads(rp.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
    return out


def _count_passed_written(
    summaries: dict[str, dict], out_dir: Path, queries: list[str]
) -> tuple[int, int]:
    passed = written = 0
    for q in queries:
        s = summaries.get(q)
        if s is None:
            continue
        py = out_dir / f"{q}.py"
        if py.is_file() and py.stat().st_size > 0:
            written += 1
        if s.get("passed"):
            passed += 1
    return passed, written


def build_query_results(
    summary: dict,
    *,
    q_log_dir: Path,
    out_py: Path | None,
) -> dict:
    """Per-query JSON: round details + token/speedup aggregates."""
    rounds = summary.get("rounds", [])
    total_in = 0
    total_out = 0
    max_speedup: float | None = None
    max_speedup_round: int | None = None
    best_correct_round: int | None = None
    best_correct_ms_val: float | None = None
    best_correct_speedup: float | None = None
    best_ms = summary.get("best_candidate_ms")

    enriched: list[dict] = []
    for r in rounds:
        tok = r.get("tokens") or {}
        tin = _token_count(tok, "input_tokens")
        tout = _token_count(tok, "output_tokens")
        ttot = _token_count(tok, "total_tokens")
        if tin is not None:
            total_in += tin
        if tout is not None:
            total_out += tout

        timing = r.get("timing") or {}
        speedup = timing.get("speedup_vs_compile")
        if speedup is not None and (max_speedup is None or speedup > max_speedup):
            max_speedup = speedup
            max_speedup_round = r["round"]

        cand_ms = timing.get("candidate_ms")
        if r.get("correctness") == "pass" and cand_ms is not None:
            if best_correct_ms_val is None or cand_ms < best_correct_ms_val:
                best_correct_ms_val = cand_ms
                best_correct_round = r["round"]
                best_correct_speedup = speedup

        py_name = f"round_{r['round']:02d}.py"
        entry = {
            "round": r["round"],
            "status": r.get("status"),
            "correctness": r.get("correctness"),
            "extract_ok": r.get("extract_ok"),
            "tokens": {
                "input_tokens": tin,
                "output_tokens": tout,
                "total_tokens": ttot if ttot is not None else (
                    (tin + tout) if tin is not None and tout is not None else None
                ),
            },
            "timing": timing or None,
            "message": r.get("message") or "",
            "py_file": py_name if (q_log_dir / py_name).is_file() else None,
        }
        if r.get("traceback"):
            entry["traceback"] = r["traceback"]
        enriched.append(entry)

    last = rounds[-1] if rounds else {}
    last_tok = last.get("tokens") or {}
    last_tin = _token_count(last_tok, "input_tokens")
    last_tout = _token_count(last_tok, "output_tokens")
    last_ttot = _token_count(last_tok, "total_tokens")

    return {
        "query": summary["query"],
        "passed": summary.get("passed", False),
        "correct": summary.get("correct", False),
        "output_source": summary.get("output_source"),
        "output_round": summary.get("output_round"),
        "final_status": summary.get("final_status"),
        "output_py": str(out_py) if out_py else None,
        "baseline": summary.get("baseline"),
        "rounds": enriched,
        "aggregate": {
            "num_rounds": len(rounds),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_in + total_out,
            "last_round": {
                "round": last.get("round"),
                "status": last.get("status"),
                "input_tokens": last_tin,
                "output_tokens": last_tout,
                "total_tokens": last_ttot if last_ttot is not None else (
                    (last_tin + last_tout)
                    if last_tin is not None and last_tout is not None
                    else None
                ),
            },
            "max_speedup": {
                "value": max_speedup,
                "round": max_speedup_round,
            },
            "best_correct_ms": {
                "value": best_correct_ms_val if best_correct_ms_val is not None else best_ms,
                "round": best_correct_round,
                "speedup_vs_compile": best_correct_speedup,
            },
        },
    }


_DEBUG_SECTION_SEP = "\n" + ("*" * 80) + "\n\n"

_STATUS_EXPLANATIONS = {
    "pass": "Round succeeded — output matches baseline and meets min speedup vs torch.compile.",
    "no_speedup": "Correct output, but candidate run_query is not fast enough vs baseline torch.compile.",
    "error_extract": "Response did not contain a parseable ```python ... ``` code block.",
    "fail": "Round failed — see correctness and message below.",
}

_CORRECTNESS_EXPLANATIONS = {
    "pass": "Candidate output matches the baseline torch plan.",
    "error_find_baseline": "Baseline torch plan file is missing.",
    "error_load_baseline": "Baseline torch plan failed to import/load.",
    "error_baseline_invalid": "Baseline torch plan failed DuckDB validation (reference output incorrect).",
    "error_load_candidate": "Candidate plan failed to import/load.",
    "error_run_baseline": "Baseline run_query raised an error.",
    "error_run_candidate": "Candidate run_query raised an error.",
    "mismatch_columns": "Output column names or order differ from baseline.",
    "mismatch_rows": "Output row count differs from baseline.",
    "mismatch_values": "Output cell values differ from baseline.",
}


def _explain(mapping: dict[str, str], key: str | None) -> str:
    if key is None:
        return "Not evaluated yet."
    return mapping.get(key, f"No description for {key!r}.")


def _format_round_status(round_entry: dict) -> str:
    status = round_entry.get("status")
    correctness = round_entry.get("correctness")
    extract_ok = round_entry.get("extract_ok")

    lines = [
        f"Round: {round_entry.get('round')}",
        "",
        f"Overall status: {status}",
        f"  → {_explain(_STATUS_EXPLANATIONS, status)}",
        "",
        f"Correctness: {correctness}",
        f"  → {_explain(_CORRECTNESS_EXPLANATIONS, correctness)}",
        "",
        f"Code extract: {'ok' if extract_ok else 'failed'}",
        f"  → {'Response contained a ```python ... ``` block.' if extract_ok else 'No valid python fence found in the response.'}",
    ]

    tok = round_entry.get("tokens") or {}
    lines.extend(
        [
            "",
            "Tokens:",
            f"  input:  {tok.get('input_tokens')}",
            f"  output: {tok.get('output_tokens')}",
            f"  total:  {tok.get('total_tokens')}",
        ]
    )

    if round_entry.get("timing"):
        t = round_entry["timing"]
        lines.extend(
            [
                "",
                "Timing (run_query median ms):",
                f"  baseline eager:   {t.get('baseline_eager_ms')}",
                f"  baseline compile: {t.get('baseline_compile_ms')} (reference)",
                f"  candidate:        {t.get('candidate_ms')}",
                f"  speedup vs compile: {t.get('speedup_vs_compile')}x "
                f"(need >= {t.get('min_speedup')}x)",
            ]
        )

    if round_entry.get("message"):
        lines.extend(["", "Message:", round_entry["message"]])
    if round_entry.get("traceback"):
        lines.extend(["", "Traceback:", round_entry["traceback"]])
    return "\n".join(lines)


def _write_round_debug(
    round_log_dir: Path,
    rnum: int,
    *,
    llm_input: str,
    llm_output: str,
    round_entry: dict,
) -> None:
    sections = [
        ("LLM INPUT", llm_input),
        ("LLM OUTPUT", llm_output),
        ("STATUS", _format_round_status(round_entry)),
    ]
    parts = [f"=== {title} ===\n\n{content}" for title, content in sections]
    body = _DEBUG_SECTION_SEP.join(parts)
    (round_log_dir / f"round_{rnum:02d}.debug.txt").write_text(body + "\n", encoding="utf-8")


def _log_round(log, rnd: dict, *, debug: bool) -> None:
    tok = rnd.get("tokens") or {}
    log.info(
        "round {}: status={} correctness={} in={} out={}",
        rnd["round"],
        rnd.get("status"),
        rnd.get("correctness"),
        tok.get("input_tokens"),
        tok.get("output_tokens"),
    )
    if rnd.get("timing"):
        t = rnd["timing"]
        log.info(
            "  compile_ref={}ms candidate={}ms speedup={}x",
            t["baseline_compile_ms"],
            t["candidate_ms"],
            t["speedup_vs_compile"],
        )
    if rnd.get("message") and rnd.get("status") != "pass":
        log.info("  {}", rnd["message"].splitlines()[0])
    if debug and rnd.get("traceback"):
        log.debug("traceback:\n{}", rnd["traceback"])


def _feedback_lines(category: str, message: str, tb: str, timing: dict | None) -> list[str]:
    lines = [f"Validation: {category}"]
    if message:
        lines.extend(f"  {ln}" for ln in message.splitlines())
    if tb:
        lines.append("")
        lines.append("  traceback:")
        lines.extend(f"  {ln}" for ln in tb.rstrip().splitlines())
    if timing:
        lines.extend(
            [
                "",
                "  timing (run_query median ms):",
                f"    baseline eager:   {timing['baseline_eager_ms']}",
                f"    baseline compile: {timing['baseline_compile_ms']} (reference)",
                f"    candidate:        {timing['candidate_ms']}",
                f"    speedup vs compile: {timing['speedup_vs_compile']}x "
                f"(need >= {timing['min_speedup']}x)",
            ]
        )
    lines.append("")
    lines.append(
        "Reply with ONE ```python fence: complete module (imports through run_query). "
        "No text outside the fence. "
        "Triton: all @triton.jit inside _KERNEL_SOURCE + tempfile/importlib loader — "
        "never bare @triton.jit in the host module. "
        "CUDA: all device code inside _CUDA_SOURCE + torch.utils.cpp_extension.load() — "
        "one Python fence only. "
        "Use only the target framework from the prompt."
    )
    return lines


def generate_one(
    query: str,
    *,
    gpu: str,
    framework: str,
    level: str,
    benchmark: str,
    scale_factor: float,
    tables: dict,
    client,
    model: str,
    llm_provider: str = "litellm",
    max_rounds: int,
    max_output_tokens: int,
    min_speedup: float,
    max_diffs: int,
    warmup: int,
    runs: int,
    load_baseline_timing: bool,
    warmup_timeout_coef: float,
    run_timeout_coef: float,
    warmup_timeout_floor_min: float,
    round_log_dir: Path,
    log,
    out_dir: Path | None = None,
    pbar=None,
    progress_path: Path | None = None,
    debug: bool = False,
    drop_data_prompt: bool = False,
    drop_gpu_prompt: bool = False,
) -> tuple[str | None, dict]:
    """Return (best_code, query_summary). best_code is None if all rounds failed."""
    bpath = baseline_plan_path(benchmark, query)
    if not bpath.is_file():
        return None, {"query": query, "status": "skip", "reason": f"missing baseline {bpath}"}

    spath = sql_path(benchmark, query)
    if not spath.is_file():
        return None, {"query": query, "status": "skip", "reason": f"missing sql {spath}"}

    progress_phase(pbar, progress_path=progress_path, query=query, round=0, phase="start")

    def _baseline_phase(phase: str) -> None:
        progress_phase(pbar, progress_path=progress_path, query=query, round=0, phase=phase)

    baseline_ref = prepare_baseline(
        query,
        tables,
        benchmark=benchmark,
        scale_factor=scale_factor,
        gpu=gpu,
        warmup=warmup,
        runs=runs,
        load_baseline_timing=load_baseline_timing,
        on_phase=_baseline_phase,
    )
    if baseline_ref.get("status") != "ok":
        correctness = baseline_ref.get("correctness")
        if correctness == "error_baseline_invalid":
            log.warning("skip {}: {}", query, baseline_ref.get("message", "baseline reference invalid"))
        return None, {
            "query": query,
            "status": "skip",
            "reason": baseline_ref.get("message", "baseline preparation failed"),
            "correctness": correctness,
            "baseline_validation_failure": baseline_ref.get("baseline_validation_failure"),
        }

    prompt = compose_prompt(
        framework=framework,
        level=level,
        gpu=gpu,
        benchmark=benchmark,
        scale_factor=scale_factor,
        reference_plan=bpath.read_text(encoding="utf-8"),
        sql=spath.read_text(encoding="utf-8"),
        drop_data_prompt=drop_data_prompt,
        drop_gpu_prompt=drop_gpu_prompt,
    )

    history: list[dict[str, str]] = []
    rounds: list[dict] = []
    best_correct_code: str | None = None
    best_correct_ms: float | None = None
    best_correct_round: int | None = None
    latest_code: str | None = None
    latest_round: int | None = None

    baseline_summary = {
        "baseline_eager_ms": round(baseline_ref["baseline_eager_ms"], 3),
        "baseline_eager_spread_ms": round(baseline_ref["baseline_eager_spread_ms"], 3),
        "baseline_compile_ms": round(baseline_ref["baseline_compile_ms"], 3),
        "baseline_compile_spread_ms": round(baseline_ref["baseline_compile_spread_ms"], 3),
        "baseline_timing_source": baseline_ref.get("baseline_timing_source"),
    }
    timing_source = baseline_ref.get("baseline_timing_source", "bench")
    if timing_source == "results":
        log.info(
            "baseline eager={:.3f}ms compile={:.3f}ms (from results/, reference for all rounds)",
            baseline_summary["baseline_eager_ms"],
            baseline_summary["baseline_compile_ms"],
        )
    elif baseline_ref.get("baseline_timing_fallback"):
        log.warning(
            "baseline timing fallback: {} — eager={:.3f}ms compile={:.3f}ms (benched)",
            baseline_ref["baseline_timing_fallback"],
            baseline_summary["baseline_eager_ms"],
            baseline_summary["baseline_compile_ms"],
        )
    else:
        log.info(
            "baseline eager={:.3f}ms compile={:.3f}ms (benched, reference for all rounds)",
            baseline_summary["baseline_eager_ms"],
            baseline_summary["baseline_compile_ms"],
        )

    cuda_poisoned = False

    def _snapshot_and_checkpoint() -> None:
        if not rounds or out_dir is None:
            return
        code, snap = _build_query_summary(
            query,
            rounds,
            baseline_summary,
            best_correct_code=best_correct_code,
            best_correct_ms=best_correct_ms,
            best_correct_round=best_correct_round,
            latest_code=latest_code,
            latest_round=latest_round,
            cuda_poisoned=cuda_poisoned,
        )
        _write_results_json(
            query,
            snap,
            q_log_dir=round_log_dir,
            out_dir=out_dir,
            best_code=code,
            incomplete=True,
        )

    for round_idx in range(max_rounds):
        if cuda_poisoned:
            log.warning("CUDA poisoned — skipping remaining rounds for {}", query)
            break
        rnum = round_idx + 1
        if not history:
            api_messages = [{"type": "message", "role": "user", "content": prompt}]
        else:
            api_messages = [
                {"type": "message", "role": m["role"], "content": m["content"]} for m in history
            ]

        progress_phase(pbar, progress_path=progress_path, query=query, round=rnum, phase="llm")

        llm_input = format_llm_conversation(api_messages)
        try:
            resp = llm_responses_create(
                client,
                provider=llm_provider,
                model=model,
                api_messages=api_messages,
                max_output_tokens=max_output_tokens,
            )
            raw = llm_output(resp)
            tokens = llm_usage(resp)
            truncated = llm_hit_output_limit(resp, max_output_tokens)
        except Exception as exc:
            log.exception("LLM call failed for {} round {}", query, rnum)
            rounds.append(
                {
                    "round": rnum,
                    "status": "error_llm",
                    "message": f"{type(exc).__name__}: {exc}",
                    "tokens": {},
                    "extract_ok": False,
                }
            )
            _log_round(log, rounds[-1], debug=debug)
            _snapshot_and_checkpoint()
            break

        if not history:
            history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": raw})

        block = parse_python_fence(raw)
        round_entry: dict = {
            "round": rnum,
            "tokens": tokens,
            "extract_ok": block is not None,
        }

        if block is None:
            round_entry["status"] = "error_extract"
            if truncated:
                round_entry["message"] = (
                    f"Response hit max_output_tokens={max_output_tokens} before a complete "
                    "```python ... ``` block (output truncated)."
                )
            else:
                round_entry["message"] = "No ```python ... ``` code block in the response."
            rounds.append(round_entry)
            _snapshot_and_checkpoint()
            progress_phase(pbar, progress_path=progress_path, query=query, round=rnum, phase="error_extract")
            _log_round(log, round_entry, debug=debug)
            if debug:
                _write_round_debug(round_log_dir, rnum, llm_input=llm_input, llm_output=raw, round_entry=round_entry)
            repair = "\n".join(
                _feedback_lines("error_extract", round_entry["message"], "", None)
            )
            history.append({"role": "user", "content": repair})
            continue

        (round_log_dir / f"round_{rnum:02d}.py").write_text(block + "\n", encoding="utf-8")
        latest_code = block
        latest_round = rnum

        def _bench_phase(phase: str) -> None:
            progress_phase(pbar, progress_path=progress_path, query=query, round=rnum, phase=phase)

        bench = benchmark_candidate(
            query,
            tables,
            baseline_ref,
            candidate_source=block,
            min_speedup=min_speedup,
            warmup=warmup,
            runs=runs,
            max_diffs=max_diffs,
            warmup_timeout_coef=warmup_timeout_coef,
            run_timeout_coef=run_timeout_coef,
            warmup_timeout_floor_min=warmup_timeout_floor_min,
            on_phase=_bench_phase,
        )
        round_entry["correctness"] = bench.get("correctness")
        round_entry["status"] = bench.get("status")
        round_entry["timing"] = bench.get("timing")
        round_entry["message"] = bench.get("message", "")
        if bench.get("traceback"):
            round_entry["traceback"] = bench["traceback"]
        rounds.append(round_entry)
        _snapshot_and_checkpoint()
        progress_phase(
            pbar,
            progress_path=progress_path,
            query=query,
            round=rnum,
            phase=bench.get("status", "done"),
        )
        _log_round(log, round_entry, debug=debug)
        if debug:
            _write_round_debug(round_log_dir, rnum, llm_input=llm_input, llm_output=raw, round_entry=round_entry)

        if bench.get("correctness") == "pass" and bench.get("timing"):
            cand_ms = bench["timing"]["candidate_ms"]
            if best_correct_ms is None or cand_ms < best_correct_ms:
                best_correct_code = block
                best_correct_ms = cand_ms
                best_correct_round = rnum

        if bench["status"] == "pass":
            break

        if bench_had_cuda_error(bench):
            cuda_poisoned = True
            log.warning(
                "CUDA illegal access in round {} — stopping repair loop for {}",
                rnum,
                query,
            )
            break

        if round_idx == max_rounds - 1:
            break

        repair = "\n".join(
            _feedback_lines(
                bench["status"] if bench.get("correctness") == "pass" else bench.get("correctness", "fail"),
                bench.get("message", ""),
                bench.get("traceback", ""),
                bench.get("timing"),
            )
        )
        history.append({"role": "user", "content": repair})

    output_code, summary = _build_query_summary(
        query,
        rounds,
        baseline_summary,
        best_correct_code=best_correct_code,
        best_correct_ms=best_correct_ms,
        best_correct_round=best_correct_round,
        latest_code=latest_code,
        latest_round=latest_round,
        cuda_poisoned=cuda_poisoned,
    )
    return output_code, summary


def _build_query_summary(
    query: str,
    rounds: list[dict],
    baseline_summary: dict,
    *,
    best_correct_code: str | None,
    best_correct_ms: float | None,
    best_correct_round: int | None,
    latest_code: str | None,
    latest_round: int | None,
    cuda_poisoned: bool,
) -> tuple[str | None, dict]:
    if best_correct_code is not None:
        output_code = best_correct_code
        output_round = best_correct_round
        output_source = "best_correct"
    elif latest_code is not None:
        output_code = latest_code
        output_round = latest_round
        output_source = "latest"
    else:
        output_code = None
        output_round = None
        output_source = None

    summary = {
        "query": query,
        "rounds": rounds,
        "baseline": baseline_summary,
        "best_candidate_ms": best_correct_ms,
        "best_correct_round": best_correct_round,
        "output_round": output_round,
        "output_source": output_source,
        "final_status": rounds[-1]["status"] if rounds else "no_rounds",
        "passed": any(r.get("status") == "pass" for r in rounds),
        "correct": any(r.get("correctness") == "pass" for r in rounds),
        "cuda_poisoned": cuda_poisoned or query_had_cuda_error({"rounds": rounds}),
    }
    return output_code, summary


def _write_results_json(
    query: str,
    summary: dict,
    *,
    q_log_dir: Path,
    out_dir: Path,
    best_code: str | None,
    q_timing: dict | None = None,
    incomplete: bool = False,
) -> dict:
    out_py = out_dir / f"{query}.py"
    out_py.parent.mkdir(parents=True, exist_ok=True)
    if best_code:
        out_py.write_text(best_code + "\n", encoding="utf-8")
    query_results = build_query_results(
        summary,
        q_log_dir=q_log_dir,
        out_py=out_py if best_code or out_py.is_file() else None,
    )
    if q_timing is not None:
        query_results["timing"] = q_timing
    if incomplete:
        query_results["incomplete"] = True
    (q_log_dir / "results.json").write_text(
        json.dumps(query_results, indent=2) + "\n",
        encoding="utf-8",
    )
    summary["aggregate"] = query_results["aggregate"]
    return query_results


def _persist_query_result(
    q: str,
    *,
    best_code: str | None,
    summary: dict,
    q_timing: dict,
    q_log_dir: Path,
    out_dir: Path,
    log,
) -> tuple[bool, bool]:
    """Write per-query logs/outputs. Returns (passed, wrote_output_file)."""
    if summary.get("status") == "skip":
        log.warning("skip: {}", summary.get("reason"))
        summary["timing"] = q_timing
        (q_log_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return False, False

    out_py = out_dir / f"{q}.py"
    if best_code:
        out_py.parent.mkdir(parents=True, exist_ok=True)
        out_py.write_text(best_code + "\n", encoding="utf-8")
        wrote = True
    elif out_py.is_file() and out_py.stat().st_size > 0:
        wrote = True
    else:
        out_py.parent.mkdir(parents=True, exist_ok=True)
        out_py.write_text("", encoding="utf-8")
        wrote = True

    query_results = _write_results_json(
        q,
        summary,
        q_log_dir=q_log_dir,
        out_dir=out_dir,
        best_code=best_code,
        q_timing=q_timing,
        incomplete=False,
    )
    summary["timing"] = q_timing

    rnd = summary.get("output_round")
    source = summary.get("output_source")
    if not best_code:
        log.info("wrote empty {}", out_py)
    elif source == "best_correct":
        best = query_results["aggregate"]["best_correct_ms"]
        ms = best.get("value")
        sp = best.get("speedup_vs_compile")
        if ms is not None and sp is not None:
            log.info(
                "wrote {} from round {} ({:.3f}ms, speedup={:.3f}x, best correct)",
                out_py, rnd, ms, sp,
            )
        elif ms is not None:
            log.info("wrote {} from round {} ({:.3f}ms, best correct)", out_py, rnd, ms)
        else:
            log.info("wrote {} from round {} (best correct)", out_py, rnd)
    elif source == "latest":
        log.info("wrote {} from round {} (latest, no correct output)", out_py, rnd)
    else:
        log.info("wrote {} from round {}", out_py, rnd)

    return bool(summary.get("passed")), wrote


def _worker_cmd(
    query: str,
    *,
    gpu: str,
    framework: str,
    level: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    max_rounds: int,
    max_output_tokens: int,
    min_speedup: float,
    max_diffs: int,
    warmup: int,
    runs: int,
    debug: bool,
    load_baseline_timing: bool,
    warmup_timeout_coef: float,
    run_timeout_coef: float,
    warmup_timeout_floor_min: float,
    resume: bool = False,
    llm_provider: str = "litellm",
    drop_data_prompt: bool = False,
    drop_gpu_prompt: bool = False,
) -> list[str]:
    script = str(_ROOT / "kernel_plans" / "generate_kernel_plans.py")
    return [
        sys.executable,
        script,
        f"query={query}",
        f"gpu={gpu}",
        f"framework={framework}",
        f"level={level}",
        f"benchmark={benchmark}",
        f"scale_factor={scale_factor}",
        f"llm_provider={llm_provider}",
        f"model={model}",
        f"max_rounds={max_rounds}",
        f"max_output_tokens={max_output_tokens}",
        f"min_speedup={min_speedup}",
        f"max_diffs={max_diffs}",
        f"warmup={warmup}",
        f"runs={runs}",
        f"load_baseline_timing={str(load_baseline_timing).lower()}",
        f"warmup_timeout_coef={warmup_timeout_coef}",
        f"run_timeout_coef={run_timeout_coef}",
        f"warmup_timeout_floor_min={warmup_timeout_floor_min}",
        f"resume={str(resume).lower()}",
        f"debug={str(debug).lower()}",
        f"drop_data_prompt={str(drop_data_prompt).lower()}",
        f"drop_gpu_prompt={str(drop_gpu_prompt).lower()}",
        "isolate_queries=false",
    ]


def generate_single_query(
    query: str,
    *,
    gpu: str,
    framework: str,
    level: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    max_rounds: int,
    max_output_tokens: int,
    min_speedup: float,
    max_diffs: int,
    warmup: int,
    runs: int,
    load_baseline_timing: bool = True,
    warmup_timeout_coef: float = 20,
    run_timeout_coef: float = 3,
    warmup_timeout_floor_min: float = 1,
    resume: bool = False,
    llm_provider: str = "litellm",
    debug: bool = False,
    drop_data_prompt: bool = False,
    drop_gpu_prompt: bool = False,
) -> int:
    """Run one query in the current process (used by per-query worker subprocesses)."""
    configure_cudf_io_env()
    out_dir = output_dir(
        benchmark, scale_factor, gpu, model, framework, level,
        drop_data_prompt=drop_data_prompt,
        drop_gpu_prompt=drop_gpu_prompt,
    )
    ldir = log_dir(
        benchmark, scale_factor, gpu, model, framework, level,
        drop_data_prompt=drop_data_prompt,
        drop_gpu_prompt=drop_gpu_prompt,
    )
    q_log_dir = ldir / "queries" / query
    q_log_dir.mkdir(parents=True, exist_ok=True)
    query_log_path = q_log_dir / "generate.log"
    progress_path = q_log_dir / ".progress"

    log = setup_logging(query_log_path, debug=debug, append=resume)
    if resume and _query_run_complete(query, out_dir, ldir):
        log.info("---- {} ---- already complete (resume), skipping", query)
        rp = q_log_dir / "results.json"
        if rp.is_file():
            try:
                data = json.loads(rp.read_text(encoding="utf-8"))
                return 0 if data.get("passed") else 1
            except json.JSONDecodeError:
                pass
        return 0

    tables = load_tables(data_path(benchmark, scale_factor))
    client = llm_client(llm_provider, model=model)

    q_started_at = log_timestamp()
    q_start = time.monotonic()
    if resume:
        log.info("---- {} ---- resumed {}", query, q_started_at)

    best_code, summary = generate_one(
        query,
        gpu=gpu,
        framework=framework,
        level=level,
        benchmark=benchmark,
        scale_factor=scale_factor,
        tables=tables,
        client=client,
        model=model,
        llm_provider=llm_provider,
        max_rounds=max_rounds,
        max_output_tokens=max_output_tokens,
        min_speedup=min_speedup,
        max_diffs=max_diffs,
        warmup=warmup,
        runs=runs,
        load_baseline_timing=load_baseline_timing,
        warmup_timeout_coef=warmup_timeout_coef,
        run_timeout_coef=run_timeout_coef,
        warmup_timeout_floor_min=warmup_timeout_floor_min,
        round_log_dir=q_log_dir,
        log=log,
        out_dir=out_dir,
        progress_path=progress_path,
        debug=debug,
        drop_data_prompt=drop_data_prompt,
        drop_gpu_prompt=drop_gpu_prompt,
    )

    q_elapsed = time.monotonic() - q_start
    q_timing = {
        "started_at": q_started_at,
        "finished_at": log_timestamp(),
        "elapsed_seconds": round(q_elapsed, 3),
    }
    progress_path.unlink(missing_ok=True)
    _persist_query_result(
        query,
        best_code=best_code,
        summary=summary,
        q_timing=q_timing,
        q_log_dir=q_log_dir,
        out_dir=out_dir,
        log=log,
    )
    log.info(
        "---- {} ---- finished {} (elapsed {})",
        query,
        q_timing["finished_at"],
        format_duration(q_elapsed),
    )
    log.info("")
    return 0 if summary.get("passed") else 1


def _effective_candidate_ms(summary: dict, compile_ms: float) -> float:
    """Match prepare_results _candidate_time_ms for model runs (passed → candidate ms, else compile)."""
    if summary.get("passed"):
        cand = ((summary.get("aggregate") or {}).get("best_correct_ms") or {}).get("value")
        if cand is not None and cand > 0:
            return float(cand)
    return float(compile_ms)


def _suite_overall_speedup(all_summaries: dict[str, dict], queries: list[str]) -> tuple[float | None, dict]:
    compile_total = effective_total = 0.0
    n = 0
    for q in queries:
        compile_ms = (all_summaries.get(q) or {}).get("baseline", {}).get("baseline_compile_ms")
        if compile_ms is None:
            continue
        compile_ms = float(compile_ms)
        compile_total += compile_ms
        effective_total += _effective_candidate_ms(all_summaries[q], compile_ms)
        n += 1
    overall = round(compile_total / effective_total, 3) if effective_total > 0 and n else None
    timing = {
        "query_count": n,
        "compile_total_ms": round(compile_total, 3),
        "effective_total_ms": round(effective_total, 3),
    }
    return overall, timing


def _run_summary(
    all_summaries: dict[str, dict], *, total: int, queries: list[str]
) -> dict:
    overview: list[dict] = []
    passed: list[str] = []
    correct_only: list[str] = []
    failed: list[str] = []
    speedups: list[float] = []
    for q in sorted(all_summaries):
        s = all_summaries[q]
        agg = s.get("aggregate") or {}
        best = agg.get("best_correct_ms") or {}
        sp = best.get("speedup_vs_compile")
        n_rounds = agg.get("num_rounds") or len(s.get("rounds") or [])
        overview.append(
            {
                "query": q,
                "passed": bool(s.get("passed")),
                "correct": bool(s.get("correct")),
                "rounds": n_rounds,
                "tokens": agg.get("total_tokens", 0),
                "best_speedup": sp,
                "best_ms": best.get("value"),
            }
        )
        if s.get("passed"):
            passed.append(q)
        elif s.get("correct"):
            correct_only.append(q)
        else:
            failed.append(q)
        if sp is not None:
            speedups.append(sp)
    dist = describe_stats(speedups)
    distribution = [{"cohort": "queries with best_speedup", **dist}] if dist else []
    overall_speedup, suite_timing = _suite_overall_speedup(all_summaries, queries)
    return {
        "queries_total": total,
        "passed": len(passed),
        "correct_below_speedup": len(correct_only),
        "failed": len(failed),
        "passed_queries": passed,
        "correct_below_speedup_queries": correct_only,
        "failed_queries": failed,
        "overview": overview,
        "distribution": distribution,
        "overall_speedup_vs_torch_compile": overall_speedup,
        "suite_timing": suite_timing,
    }


def _log_speedup_summary(log, summary: dict) -> None:
    if summary.get("overview"):
        log.info("")
        log.info("per-query overview:")
        log_df(log, pd.DataFrame(summary["overview"]))
    if summary.get("distribution"):
        log.info("")
        log.info("best speedup vs compile — distribution (non-null best_speedup only):")
        dist_df = pd.DataFrame(summary["distribution"])
        log_df(log, dist_df[["cohort", *[c for c in dist_df.columns if c != "cohort"]]])
    overall = summary.get("overall_speedup_vs_torch_compile")
    if overall is not None:
        st = summary.get("suite_timing") or {}
        log.info("")
        log.info(
            "overall_speedup_vs_torch_compile: {:.3f}x ({} queries; "
            "below min speedup or no candidate time → torch.compile baseline)",
            overall,
            st.get("query_count", 0),
        )


def generate_all(
    *,
    gpu: str,
    framework: str,
    level: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    limit: int | None = None,
    max_rounds: int = 10,
    max_output_tokens: int = 16384,
    min_speedup: float = 1.05,
    max_diffs: int = 5,
    warmup: int = 2,
    runs: int = 5,
    load_baseline_timing: bool = True,
    warmup_timeout_coef: float = 20,
    run_timeout_coef: float = 3,
    warmup_timeout_floor_min: float = 1,
    query_wall_timeout_min: float = 15,
    resume: bool = False,
    llm_provider: str = "litellm",
    debug: bool = False,
    isolate_queries: bool = True,
    drop_data_prompt: bool = False,
    drop_gpu_prompt: bool = False,
) -> int:
    out_dir = output_dir(
        benchmark, scale_factor, gpu, model, framework, level,
        drop_data_prompt=drop_data_prompt,
        drop_gpu_prompt=drop_gpu_prompt,
    )
    ldir = log_dir(
        benchmark, scale_factor, gpu, model, framework, level,
        drop_data_prompt=drop_data_prompt,
        drop_gpu_prompt=drop_gpu_prompt,
    )
    if resume:
        out_dir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
    else:
        reset_run_dir(out_dir)
        reset_run_dir(ldir)

    sql_dir = _ROOT / "benchmarks" / benchmark / "sql_queries"
    sql_files = sorted(sql_dir.glob("q*.sql"))
    if limit is not None:
        sql_files = sql_files[:limit]

    log_path = ldir / "generate_kernel_plans.log"
    json_path = log_path.with_suffix(".json")
    run_started_at = log_timestamp()
    run_start = time.monotonic()
    log = setup_logging(log_path, debug=debug, append=resume)
    if resume:
        log.info("")
        log.info("======== resume {} ========", run_started_at)

    if not sql_files:
        log.error("No SQL files in {}", sql_dir)
        return 1

    configure_cudf_io_env()
    if not isolate_queries:
        tables = load_tables(data_path(benchmark, scale_factor))
        client = llm_client(llm_provider, model=model)
    else:
        client = None

    log.info("run started: {} resume={}", run_started_at, resume)
    log.info("gpu={} framework={} level={}", gpu, framework, level)
    log.info("benchmark={} scale_factor={}", benchmark, scale_factor)
    log.info("llm_provider={} model={}", llm_provider, model)
    log.info("max_rounds={} max_output_tokens={} min_speedup={}", max_rounds, max_output_tokens, min_speedup)
    log.info("warmup={} runs={} max_diffs={} limit={} load_baseline_timing={}", warmup, runs, max_diffs, limit, load_baseline_timing)
    if load_baseline_timing:
        timing_index = load_baseline_timing_index(benchmark, scale_factor, gpu)
        validation_index = load_baseline_validation_index(benchmark, scale_factor, gpu)
        if timing_index:
            log.info("baseline timing: using results/ ({} queries)", len(timing_index))
        else:
            log.warning(
                "baseline timing: results/ CSVs not found for {}/{}/{} — benching baseline on demand per query",
                benchmark,
                scale_factor,
                gpu,
            )
        if validation_index:
            n_fail = sum(1 for v in validation_index.values() if not v["pass"])
            log.info(
                "baseline validation: using results/ ({} queries, {} failed references — skip those)",
                len(validation_index),
                n_fail,
            )
    else:
        log.info("baseline timing: load_baseline_timing=false — benching baseline each query")
    if run_timeout_coef >= 0 or warmup_timeout_coef >= 0:
        log.info(
            "candidate timeouts: correctness+warmup={}× compile (floor {}min), "
            "timed={}× compile (-1=off), query_wall_timeout_min={}",
            warmup_timeout_coef,
            warmup_timeout_floor_min,
            run_timeout_coef,
            query_wall_timeout_min,
        )
    log.info("isolate_queries={} (fresh CUDA subprocess per query)", isolate_queries)
    if drop_data_prompt and drop_gpu_prompt:
        abl = "drop_data_and_gpu_prompt"
    elif drop_data_prompt:
        abl = "drop_data_prompt"
    elif drop_gpu_prompt:
        abl = "drop_gpu_prompt"
    else:
        abl = None
    if abl:
        log.info("ablation={} (outputs/logs under ablations/{}/...)", abl, abl)
    if isolate_queries:
        log.info("per-query details: {}/queries/<q>/generate.log", ldir)
    log.info("")

    all_query_ids = [sf.stem for sf in sql_files]
    if resume:
        sql_to_run = queries_needing_work(sql_files, out_dir, ldir)
        complete_ids = [q for q in all_query_ids if q not in {sf.stem for sf in sql_to_run}]
        all_summaries = load_saved_summaries(ldir, all_query_ids)
        passed, written = _count_passed_written(all_summaries, out_dir, all_query_ids)
        log.info(
            "resume: {} complete, {} to run — {}",
            len(complete_ids),
            len(sql_to_run),
            ", ".join(sf.stem for sf in sql_to_run) or "(none)",
        )
        log.info(
            "  (re-run when no results.json, empty output, or no terminal final_status; "
            "skip pass / no_speedup / fail / …)"
        )
        if not sql_to_run:
            log.info("resume: all queries already complete — nothing to run")
            run_elapsed = time.monotonic() - run_start
            summary = _run_summary(all_summaries, total=len(sql_files), queries=all_query_ids)
            json_path.write_text(
                json.dumps(
                    {
                        "gpu": gpu,
                        "framework": framework,
                        "level": level,
                        "benchmark": benchmark,
                        "scale_factor": scale_factor,
                        "llm_provider": llm_provider,
                        "model": model,
                        "resume": resume,
                        "aggregate": {"summary": summary, "passed": passed, "written": written},
                        "queries": all_summaries,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            _log_speedup_summary(log, summary)
            return 0 if passed == len(sql_files) else 1
    else:
        sql_to_run = list(sql_files)
        all_summaries = {}
        written = 0
        passed = 0
    log.info("---- per-query ----")
    log.info("")

    gpu_usable = True
    query_wall_timeout_s = query_wall_timeout_min * 60.0

    pbar = tqdm(sql_to_run, desc=f"{gpu}/{framework}/{level}/{benchmark}")
    for sql_file in pbar:
        if not gpu_usable:
            log.error(
                "Stopping run: GPU context unrecoverable after CUDA error "
                "(restart the process to continue remaining queries)"
            )
            break
        q = sql_file.stem
        q_log_dir = ldir / "queries" / q
        q_log_dir.mkdir(parents=True, exist_ok=True)
        progress_path = q_log_dir / ".progress"
        progress_path.unlink(missing_ok=True)
        progress_phase(pbar, query=q, round=0, phase="pending")

        q_started_at = log_timestamp()
        q_start = time.monotonic()
        log.info("---- {} ---- started {}", q, q_started_at)

        if isolate_queries:
            proc = subprocess.Popen(
                _worker_cmd(
                    q,
                    gpu=gpu,
                    framework=framework,
                    level=level,
                    benchmark=benchmark,
                    scale_factor=scale_factor,
                    model=model,
                    max_rounds=max_rounds,
                    max_output_tokens=max_output_tokens,
                    min_speedup=min_speedup,
                    max_diffs=max_diffs,
                    warmup=warmup,
                    runs=runs,
                    debug=debug,
                    load_baseline_timing=load_baseline_timing,
                    warmup_timeout_coef=warmup_timeout_coef,
                    run_timeout_coef=run_timeout_coef,
                    warmup_timeout_floor_min=warmup_timeout_floor_min,
                    resume=resume,
                    llm_provider=llm_provider,
                    drop_data_prompt=drop_data_prompt,
                    drop_gpu_prompt=drop_gpu_prompt,
                ),
                cwd=str(_ROOT),
                env=worker_subprocess_env(),
            )
            while proc.poll() is None:
                if time.monotonic() - q_start > query_wall_timeout_s:
                    log.warning(
                        "{} exceeded query_wall_timeout_min={} — killing worker",
                        q,
                        query_wall_timeout_min,
                    )
                    proc.kill()
                    proc.wait(timeout=30)
                    break
                refresh_postfix_from_progress(pbar, progress_path, default={"query": q})
                time.sleep(0.25)
            refresh_postfix_from_progress(pbar, progress_path, default={"query": q})
            if proc.returncode != 0:
                log.warning("{} worker exited with code {}", q, proc.returncode)
            results_path = q_log_dir / "results.json"
            if results_path.is_file():
                on_disk = json.loads(results_path.read_text(encoding="utf-8"))
                all_summaries[q] = on_disk
                agg = on_disk.get("aggregate") or {}
                n_rounds = agg.get("num_rounds", len(on_disk.get("rounds") or []))
                if on_disk.get("passed"):
                    passed += 1
                if (out_dir / f"{q}.py").is_file() and (out_dir / f"{q}.py").stat().st_size > 0:
                    written += 1
                log.info(
                    "{} results.json: {} rounds passed={} incomplete={}",
                    q,
                    n_rounds,
                    on_disk.get("passed"),
                    on_disk.get("incomplete", False),
                )
            elif proc.returncode != 0:
                log.warning("{}: no results.json (worker exit {})", q, proc.returncode)
            q_elapsed = time.monotonic() - q_start
            log.info(
                "---- {} ---- parent waited {} (details: {})",
                q,
                format_duration(q_elapsed),
                q_log_dir / "generate.log",
            )
            log.info("")
            continue

        best_code, summary = generate_one(
            q,
            gpu=gpu,
            framework=framework,
            level=level,
            benchmark=benchmark,
            scale_factor=scale_factor,
            tables=tables,
            client=client,
            model=model,
            llm_provider=llm_provider,
            max_rounds=max_rounds,
            max_output_tokens=max_output_tokens,
            min_speedup=min_speedup,
            max_diffs=max_diffs,
            warmup=warmup,
            runs=runs,
            load_baseline_timing=load_baseline_timing,
            warmup_timeout_coef=warmup_timeout_coef,
            run_timeout_coef=run_timeout_coef,
            warmup_timeout_floor_min=warmup_timeout_floor_min,
            round_log_dir=q_log_dir,
            log=log,
            out_dir=out_dir,
            pbar=pbar,
            progress_path=progress_path,
            debug=debug,
            drop_data_prompt=drop_data_prompt,
            drop_gpu_prompt=drop_gpu_prompt,
        )

        q_elapsed = time.monotonic() - q_start
        q_timing = {
            "started_at": q_started_at,
            "finished_at": log_timestamp(),
            "elapsed_seconds": round(q_elapsed, 3),
        }

        q_passed, q_wrote = _persist_query_result(
            q,
            best_code=best_code,
            summary=summary,
            q_timing=q_timing,
            q_log_dir=q_log_dir,
            out_dir=out_dir,
            log=log,
        )
        all_summaries[q] = summary
        if q_passed:
            passed += 1
        if q_wrote:
            written += 1

        log.info(
            "---- {} ---- finished {} (elapsed {})",
            q,
            q_timing["finished_at"],
            format_duration(q_elapsed),
        )
        log.info("")
        if not recover_after_query(
            tables, summary, benchmark=benchmark, scale_factor=scale_factor, log=log
        ):
            gpu_usable = False

    run_elapsed = time.monotonic() - run_start
    run_finished_at = log_timestamp()
    run_timing = {
        "started_at": run_started_at,
        "finished_at": run_finished_at,
        "elapsed_seconds": round(run_elapsed, 3),
    }

    run_totals = {
        "total_input_tokens": sum(
            (s.get("aggregate") or {}).get("total_input_tokens", 0) for s in all_summaries.values()
        ),
        "total_output_tokens": sum(
            (s.get("aggregate") or {}).get("total_output_tokens", 0) for s in all_summaries.values()
        ),
        "passed": passed,
        "written": written,
    }
    run_totals["total_tokens"] = run_totals["total_input_tokens"] + run_totals["total_output_tokens"]
    for sf in sql_files:
        q = sf.stem
        if q not in all_summaries:
            all_summaries[q] = {"query": q, "status": "not_run"}
    summary = _run_summary(all_summaries, total=len(sql_files), queries=all_query_ids)

    json_path.write_text(
        json.dumps(
            {
                "gpu": gpu,
                "framework": framework,
                "level": level,
                "benchmark": benchmark,
                "scale_factor": scale_factor,
                "llm_provider": llm_provider,
                "model": model,
                "max_rounds": max_rounds,
                "max_output_tokens": max_output_tokens,
                "min_speedup": min_speedup,
                "resume": resume,
                "timing": run_timing,
                "aggregate": {**run_totals, "summary": summary},
                "queries": all_summaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    total = len(sql_files)
    log.info("run finished: {} (elapsed {})", run_finished_at, format_duration(run_elapsed))
    log.info("---- summary ----")
    log.info("")
    log.info("queries total: {}", total)
    log.info(
        "passed (correct + speedup): {}/{} — {}",
        summary["passed"],
        total,
        ", ".join(summary["passed_queries"]) or "(none)",
    )
    if summary["correct_below_speedup"]:
        log.info(
            "correct below min speedup: {}/{} — {}",
            summary["correct_below_speedup"],
            total,
            ", ".join(summary["correct_below_speedup_queries"]),
        )
    if summary["failed"]:
        log.info("failed: {}/{} — {}", summary["failed"], total, ", ".join(summary["failed_queries"]))
    else:
        log.info("failed: 0/{}", total)
    log.info("written (best correct, else latest): {}", written)
    log.info("total tokens: {}", run_totals["total_tokens"])
    log.info("")
    log.info("log: {}", log_path)
    log.info("json: {}", json_path)
    log.info("outputs: {}", out_dir)
    _log_speedup_summary(log, summary)
    return 0 if passed == total else 1


@hydra.main(version_base=None, config_path="conf", config_name="generate_kernel_plans")
def main(cfg: DictConfig) -> None:
    gpu = resolve_gpu(cfg.gpu)
    drop_data_prompt = bool(cfg.get("drop_data_prompt", False))
    drop_gpu_prompt = bool(cfg.get("drop_gpu_prompt", False))

    if cfg.query is not None:
        raise SystemExit(
            generate_single_query(
                cfg.query,
                gpu=gpu,
                framework=cfg.framework,
                level=cfg.level,
                benchmark=cfg.benchmark,
                scale_factor=cfg.scale_factor,
                model=cfg.model,
                max_rounds=cfg.max_rounds,
                max_output_tokens=cfg.max_output_tokens,
                min_speedup=cfg.min_speedup,
                max_diffs=cfg.max_diffs,
                warmup=cfg.warmup,
                runs=cfg.runs,
                load_baseline_timing=cfg.load_baseline_timing,
                warmup_timeout_coef=cfg.warmup_timeout_coef,
                run_timeout_coef=cfg.run_timeout_coef,
                warmup_timeout_floor_min=cfg.warmup_timeout_floor_min,
                resume=bool(cfg.get("resume", False)),
                llm_provider=str(cfg.get("llm_provider", "litellm")),
                debug=cfg.debug,
                drop_data_prompt=drop_data_prompt,
                drop_gpu_prompt=drop_gpu_prompt,
            )
        )

    raise SystemExit(
        generate_all(
            gpu=gpu,
            framework=cfg.framework,
            level=cfg.level,
            benchmark=cfg.benchmark,
            scale_factor=cfg.scale_factor,
            model=cfg.model,
            limit=cfg.limit,
            max_rounds=cfg.max_rounds,
            max_output_tokens=cfg.max_output_tokens,
            min_speedup=cfg.min_speedup,
            max_diffs=cfg.max_diffs,
            warmup=cfg.warmup,
            runs=cfg.runs,
            load_baseline_timing=cfg.load_baseline_timing,
            warmup_timeout_coef=cfg.warmup_timeout_coef,
            run_timeout_coef=cfg.run_timeout_coef,
            warmup_timeout_floor_min=cfg.warmup_timeout_floor_min,
            query_wall_timeout_min=cfg.get("query_wall_timeout_min", 15),
            resume=bool(cfg.get("resume", False)),
            llm_provider=str(cfg.get("llm_provider", "litellm")),
            debug=cfg.debug,
            isolate_queries=cfg.isolate_queries,
            drop_data_prompt=drop_data_prompt,
            drop_gpu_prompt=drop_gpu_prompt,
        )
    )


if __name__ == "__main__":
    main()
