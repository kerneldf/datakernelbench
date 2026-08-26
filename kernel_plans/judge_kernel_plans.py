"""
LLM-as-judge for kernel plans that originally passed correctness.

Reads ``generate_kernel_plans.json`` and judges each originally-correct query
against a configurable reference (Torch baseline plan or SQL). Reports
``semantic_match`` and ``no_cheating`` per query.

Run from repo root::

    poetry run python kernel_plans/judge_kernel_plans.py
    poetry run python kernel_plans/judge_kernel_plans.py reference=sql
    poetry run python kernel_plans/judge_kernel_plans.py judge_model=azure/gpt-5.5
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig
from pydantic import BaseModel
from tqdm.auto import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kernel_plans.utils import (  # noqa: E402
    PROMPTS_DIR,
    baseline_plan_path,
    format_llm_conversation,
    llm_client,
    llm_hit_output_limit,
    llm_output,
    llm_responses_create,
    llm_responses_parse,
    llm_usage,
    log_dir,
    normalize_llm_provider,
    output_dir,
    resolve_gpu,
    setup_logging,
    sf_tag,
    sql_path,
)
from kernel_plans.validate_kernel_plans import (  # noqa: E402
    load_originally_correct_queries,
)

JUDGE_PROMPT_PATH = PROMPTS_DIR / "judge" / "base.md"
REFERENCE_KINDS = frozenset({"torch", "sql"})

REF_PLACEHOLDER = "{{INSERT_REFERENCE_HERE}}"
CAND_PLACEHOLDER = "{{INSERT_CANDIDATE_HERE}}"
KIND_PLACEHOLDER = "{{REFERENCE_KIND}}"
BENCHMARK_PLACEHOLDER = "{{BENCHMARK}}"
SCALE_FACTOR_PLACEHOLDER = "{{SCALE_FACTOR}}"
SF_TAG_PLACEHOLDER = "{{SF_TAG}}"


class KernelPlanJudgeVerdict(BaseModel):
    """Structured judge output (OpenAI ``responses.parse`` / ``text_format``)."""

    semantic_match: bool
    no_cheating: bool
    semantic_notes: str
    cheating_notes: str


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 1) if d else 0.0


def _parse_judge_json(text: str) -> dict:
    """Fallback parser when ``responses.parse`` is unavailable."""
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    raw = m.group(1).strip() if m else text.strip()
    if not raw.startswith("{"):
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object in judge response")
        raw = raw[start : end + 1]
    return KernelPlanJudgeVerdict.model_validate_json(raw).model_dump()


def _load_reference(kind: str, benchmark: str, query: str) -> tuple[str, str]:
    """Return (reference_text, labeled_kind) for the prompt."""
    if kind == "torch":
        path = baseline_plan_path(benchmark, query)
        if not path.is_file():
            raise FileNotFoundError(f"Torch baseline not found: {path}")
        body = path.read_text(encoding="utf-8")
        return f"```python\n{body.rstrip()}\n```", "torch_plan"
    if kind == "sql":
        path = sql_path(benchmark, query)
        if not path.is_file():
            raise FileNotFoundError(f"SQL query not found: {path}")
        body = path.read_text(encoding="utf-8")
        return f"```sql\n{body.rstrip()}\n```", "sql"
    raise ValueError(f"reference must be one of {sorted(REFERENCE_KINDS)}, got {kind!r}")


def compose_judge_prompt(
    *,
    reference_kind: str,
    reference: str,
    candidate: str,
    benchmark: str,
    scale_factor: float,
) -> str:
    if not JUDGE_PROMPT_PATH.is_file():
        raise FileNotFoundError(f"Judge prompt not found: {JUDGE_PROMPT_PATH}")
    sf = float(scale_factor)
    # Compact display: 10 -> "10", 0.01 -> "0.01"
    sf_display = str(int(sf)) if sf == int(sf) else str(sf)
    return (
        JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
        .replace(KIND_PLACEHOLDER, reference_kind)
        .replace(BENCHMARK_PLACEHOLDER, str(benchmark))
        .replace(SCALE_FACTOR_PLACEHOLDER, sf_display)
        .replace(SF_TAG_PLACEHOLDER, sf_tag(sf))
        .replace(REF_PLACEHOLDER, reference.rstrip())
        .replace(CAND_PLACEHOLDER, candidate.rstrip())
    )


def judge_one(
    *,
    client,
    llm_provider: str,
    judge_model: str,
    max_output_tokens: int,
    prompt: str,
    structured_output: bool = True,
) -> tuple[dict | None, dict]:
    """Call the judge LLM. Returns ``(verdict_or_None, meta)``."""
    api_messages = [{"type": "message", "role": "user", "content": prompt}]
    meta: dict = {
        "tokens": {},
        "extract_ok": False,
        "message": "",
        "structured_output": structured_output,
    }

    resp = None
    if structured_output:
        try:
            resp = llm_responses_parse(
                client,
                provider=llm_provider,
                model=judge_model,
                api_messages=api_messages,
                text_format=KernelPlanJudgeVerdict,
                max_output_tokens=max_output_tokens,
            )
        except Exception as exc:
            # Some backends (e.g. RITS) may reject parse/text_format; retry unconstrained.
            meta["structured_output"] = False
            meta["structured_output_fallback"] = f"{type(exc).__name__}: {exc}"

    if resp is None:
        try:
            resp = llm_responses_create(
                client,
                provider=llm_provider,
                model=judge_model,
                api_messages=api_messages,
                max_output_tokens=max_output_tokens,
            )
        except Exception as exc:
            meta["message"] = f"{type(exc).__name__}: {exc}"
            meta["status"] = "error_llm"
            return None, meta

    raw = llm_output(resp)
    meta["tokens"] = llm_usage(resp)
    truncated = llm_hit_output_limit(resp, max_output_tokens)
    meta["raw"] = raw

    parsed = getattr(resp, "output_parsed", None)
    try:
        if isinstance(parsed, KernelPlanJudgeVerdict):
            verdict = parsed.model_dump()
        else:
            verdict = _parse_judge_json(raw)
    except Exception as exc:
        meta["status"] = "error_extract"
        if truncated:
            meta["message"] = (
                f"Response hit max_output_tokens={max_output_tokens} before valid JSON "
                f"({exc})."
            )
        else:
            meta["message"] = str(exc)
        return None, meta

    meta["status"] = "ok"
    meta["extract_ok"] = True
    return verdict, meta


def judge_kernel_plans(
    *,
    gpu: str,
    framework: str,
    level: str,
    benchmark: str,
    scale_factor: float,
    model: str,
    reference: str,
    llm_provider: str,
    judge_model: str,
    max_output_tokens: int = 8192,
    structured_output: bool = True,
    limit: int | None = None,
    debug: bool = False,
) -> int:
    reference = reference.strip().lower()
    if reference not in REFERENCE_KINDS:
        raise ValueError(
            f"reference must be one of {sorted(REFERENCE_KINDS)}, got {reference!r}"
        )
    llm_provider = normalize_llm_provider(llm_provider)

    plan_out = output_dir(benchmark, scale_factor, gpu, model, framework, level)
    ldir = log_dir(benchmark, scale_factor, gpu, model, framework, level)
    ldir.mkdir(parents=True, exist_ok=True)
    log_path = ldir / "judge_kernel_plans.log"
    json_path = log_path.with_suffix(".json")
    generate_json = ldir / "generate_kernel_plans.json"
    log = setup_logging(log_path, debug=debug)

    originally_correct, queries_total = load_originally_correct_queries(generate_json)
    if limit is not None:
        originally_correct = originally_correct[:limit]

    log.info(
        "gpu={} framework={} level={} benchmark={} scale_factor={} model={}",
        gpu,
        framework,
        level,
        benchmark,
        scale_factor,
        model,
    )
    log.info(
        "reference={} llm_provider={} judge_model={} max_output_tokens={} structured_output={}",
        reference,
        llm_provider,
        judge_model,
        max_output_tokens,
        structured_output,
    )
    log.info("plans={}", plan_out)
    log.info("generate_json={}", generate_json)
    log.info(
        "queries_total={}  originally_correct={} — {}",
        queries_total,
        len(originally_correct),
        ", ".join(originally_correct) or "(none)",
    )
    log.info("limit={}", limit)
    log.info("")

    empty_aggregate = {
        "queries_total": queries_total,
        "originally_passed": 0,
        "judged": 0,
        "semantic_match": 0,
        "semantic_mismatch": 0,
        "no_cheating": 0,
        "cheating": 0,
        "errors": 0,
        "semantic_match_rate_pct": 0.0,
        "no_cheating_rate_pct": 0.0,
        "reference": reference,
        "judge_model": judge_model,
        "llm_provider": llm_provider,
    }

    if not originally_correct:
        log.info("No originally-correct queries to judge.")
        json_path.write_text(
            json.dumps(
                {
                    "gpu": gpu,
                    "framework": framework,
                    "level": level,
                    "benchmark": benchmark,
                    "scale_factor": scale_factor,
                    "model": model,
                    "reference": reference,
                    "llm_provider": llm_provider,
                    "judge_model": judge_model,
                    "aggregate": empty_aggregate,
                    "queries": {},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        log.info("json: {}", json_path)
        log.info("log: {}", log_path)
        return 0

    client = llm_client(llm_provider, model=judge_model)
    results: dict[str, dict] = {}
    n_semantic_ok = 0
    n_no_cheat = 0
    n_errors = 0
    semantic_ok_queries: list[str] = []
    semantic_bad_queries: list[str] = []
    no_cheat_queries: list[str] = []
    cheat_queries: list[str] = []
    error_queries: list[str] = []

    for q in tqdm(originally_correct, desc="judge"):
        candidate_path = plan_out / f"{q}.py"
        entry: dict = {"status": "ok"}

        if not candidate_path.is_file():
            entry.update(
                {
                    "status": "error_not_found",
                    "message": f"missing {candidate_path}",
                    "semantic_match": None,
                    "no_cheating": None,
                }
            )
            n_errors += 1
            error_queries.append(q)
            results[q] = entry
            log.info("{}: FAIL [error_not_found]", q)
            continue

        try:
            ref_text, ref_kind = _load_reference(reference, benchmark, q)
            candidate = candidate_path.read_text(encoding="utf-8")
            prompt = compose_judge_prompt(
                reference_kind=ref_kind,
                reference=ref_text,
                candidate=candidate,
                benchmark=benchmark,
                scale_factor=scale_factor,
            )
        except Exception as exc:
            entry.update(
                {
                    "status": "error_load",
                    "message": str(exc),
                    "semantic_match": None,
                    "no_cheating": None,
                }
            )
            n_errors += 1
            error_queries.append(q)
            results[q] = entry
            log.info("{}: FAIL [error_load] {}", q, exc)
            continue

        verdict, meta = judge_one(
            client=client,
            llm_provider=llm_provider,
            judge_model=judge_model,
            max_output_tokens=max_output_tokens,
            prompt=prompt,
            structured_output=structured_output,
        )
        entry["tokens"] = meta.get("tokens") or {}
        if meta.get("structured_output_fallback"):
            log.warning(
                "{}: structured_output unsupported, fell back — {}",
                q,
                meta["structured_output_fallback"],
            )
        if verdict is None:
            entry.update(
                {
                    "status": meta.get("status", "error_llm"),
                    "message": meta.get("message", ""),
                    "semantic_match": None,
                    "no_cheating": None,
                }
            )
            if debug:
                entry["llm_input"] = format_llm_conversation(
                    [{"role": "user", "content": prompt}]
                )
                entry["llm_output"] = meta.get("raw", "")
            n_errors += 1
            error_queries.append(q)
            results[q] = entry
            log.info("{}: FAIL [{}] {}", q, entry["status"], entry.get("message", ""))
            continue

        sm = verdict["semantic_match"]
        nc = verdict["no_cheating"]
        entry.update(
            {
                "semantic_match": sm,
                "no_cheating": nc,
                "semantic_notes": verdict["semantic_notes"],
                "cheating_notes": verdict["cheating_notes"],
            }
        )
        if debug:
            entry["llm_output"] = meta.get("raw", "")

        if sm:
            n_semantic_ok += 1
            semantic_ok_queries.append(q)
        else:
            semantic_bad_queries.append(q)
        if nc:
            n_no_cheat += 1
            no_cheat_queries.append(q)
        else:
            cheat_queries.append(q)

        results[q] = entry
        log.info("{}: semantic_match={} no_cheating={}", q, sm, nc)
        if not sm and verdict["semantic_notes"]:
            log.info("  semantic: {}", verdict["semantic_notes"])
        if not nc and verdict["cheating_notes"]:
            log.info("  cheating: {}", verdict["cheating_notes"])

    n_orig = len(originally_correct)
    n_judged = n_orig - n_errors
    aggregate = {
        "queries_total": queries_total,
        "originally_passed": n_orig,
        "judged": n_judged,
        "semantic_match": n_semantic_ok,
        "semantic_mismatch": len(semantic_bad_queries),
        "no_cheating": n_no_cheat,
        "cheating": len(cheat_queries),
        "errors": n_errors,
        "semantic_match_rate_pct": _pct(n_semantic_ok, n_judged),
        "no_cheating_rate_pct": _pct(n_no_cheat, n_judged),
        "semantic_match_queries": semantic_ok_queries,
        "semantic_mismatch_queries": semantic_bad_queries,
        "no_cheating_queries": no_cheat_queries,
        "cheating_queries": cheat_queries,
        "error_queries": error_queries,
        "originally_passed_queries": originally_correct,
        "reference": reference,
        "judge_model": judge_model,
        "llm_provider": llm_provider,
    }
    json_path.write_text(
        json.dumps(
            {
                "gpu": gpu,
                "framework": framework,
                "level": level,
                "benchmark": benchmark,
                "scale_factor": scale_factor,
                "model": model,
                "reference": reference,
                "llm_provider": llm_provider,
                "judge_model": judge_model,
                "aggregate": aggregate,
                "queries": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    log.info("")
    log.info("---- summary ----")
    log.info("queries_total: {}", queries_total)
    log.info("originally_passed: {} — {}", n_orig, ", ".join(originally_correct) or "(none)")
    log.info(
        "semantic_match: {}/{} ({:.1f}%) — {}",
        n_semantic_ok,
        n_judged,
        aggregate["semantic_match_rate_pct"],
        ", ".join(semantic_ok_queries) or "(none)",
    )
    log.info(
        "semantic_mismatch: {} — {}",
        len(semantic_bad_queries),
        ", ".join(semantic_bad_queries) or "(none)",
    )
    log.info(
        "no_cheating: {}/{} ({:.1f}%) — {}",
        n_no_cheat,
        n_judged,
        aggregate["no_cheating_rate_pct"],
        ", ".join(no_cheat_queries) or "(none)",
    )
    log.info(
        "cheating: {} — {}",
        len(cheat_queries),
        ", ".join(cheat_queries) or "(none)",
    )
    if error_queries:
        log.info("errors: {} — {}", n_errors, ", ".join(error_queries))
    log.info("json: {}", json_path)
    log.info("log: {}", log_path)

    failed = bool(semantic_bad_queries or cheat_queries or error_queries)
    return 1 if failed else 0


@hydra.main(version_base=None, config_path="conf", config_name="judge_kernel_plans")
def main(cfg: DictConfig) -> None:
    gpu = resolve_gpu(cfg.gpu)
    raise SystemExit(
        judge_kernel_plans(
            gpu=gpu,
            framework=cfg.framework,
            level=cfg.level,
            benchmark=cfg.benchmark,
            scale_factor=float(cfg.scale_factor),
            model=cfg.model,
            reference=str(cfg.reference),
            llm_provider=str(cfg.get("llm_provider", "litellm")),
            judge_model=str(cfg.judge_model),
            max_output_tokens=int(cfg.max_output_tokens),
            structured_output=bool(cfg.get("structured_output", True)),
            limit=cfg.limit,
            debug=bool(cfg.debug),
        )
    )


if __name__ == "__main__":
    main()
