"""
Generate baseline torch plans (.py) from benchmark SQL via LiteLLM or RITS.

Run from repo root::

    poetry run python baseline/generate_torch_plans.py
    poetry run python baseline/generate_torch_plans.py benchmark=tpcds scale_factor=1 max_llm_rounds=10
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig
from tqdm.auto import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from baseline.utils import (  # noqa: E402
    BASELINE_LOGS_DIR,
    BASELINE_OUTPUTS_DIR,
    BENCHMARKS_DIR,
    baseline_log_path,
    data_dir,
    json_plans_dir,
    load_tables,
    sf_tag,
    torch_plan_path,
    validate_query,
)
from kernel_plans.utils import (  # noqa: E402
    llm_client,
    llm_output,
    llm_responses_create,
    parse_python_fence,
    setup_logging,
)

SQL_PLACEHOLDER = "{{INSERT_SQL_QUERY_HERE}}"
JSON_PLAN_PLACEHOLDER = "{{INSERT_JSON_PLAN_HERE}}"


def llm_generate(
    client,
    prompt: str,
    sql_path: Path,
    *,
    model: str,
    llm_provider: str = "litellm",
    benchmark: str,
    scale_factor: float,
    max_rounds: int,
    max_diffs: int,
    log,
    tables: dict | None = None,
    debug: bool = False,
    query: str = "",
) -> tuple[str, str | None]:
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")

    if max_rounds == 1:
        resp = client.responses.create(model=model, input=prompt)
        raw = llm_output(resp)
        block = parse_python_fence(raw)
        return (block if block is not None else raw.strip()), None

    if tables is None:
        tables = load_tables(data_dir(benchmark, scale_factor, BENCHMARKS_DIR))

    history: list[dict[str, str]] = []
    last_code = ""
    last_category = "error_extract"
    last_message = ""
    last_tb = ""

    for round_idx in range(max_rounds):
        api_messages = (
            [{"type": "message", "role": "user", "content": prompt}]
            if not history
            else [{"type": "message", "role": m["role"], "content": m["content"]} for m in history]
        )
        resp = llm_responses_create(
            client,
            provider=llm_provider,
            model=model,
            api_messages=api_messages,
        )
        raw = llm_output(resp)
        if not history:
            history.append({"role": "user", "content": prompt})
        history.append({"role": "assistant", "content": raw})

        block = parse_python_fence(raw)
        if block is None:
            last_code = raw.strip()
            last_category = "error_extract"
            last_message = "No ```python ... ``` code block in the response."
            last_tb = ""
        else:
            last_code = block
            last_category, last_message, last_tb = validate_query(
                sql_path, tables, plan_source=block, max_diffs=max_diffs
            )

        log.info("  llm round {}/{}: {}", round_idx + 1, max_rounds, last_category)
        if debug and last_message:
            log.debug("{}", last_message)

        if last_category == "pass" or round_idx == max_rounds - 1:
            break

        repair = (
            f"DuckDB validation: {last_category}\n{last_message}\n"
            + (f"\n{last_tb.rstrip()}\n" if last_tb else "")
            + "\nReply with one ```python fence: full module including run_query(tables, ...)."
        )
        log.info("  feedback:\n{}", "\n".join(f"    {ln}" for ln in repair.splitlines()))
        history.append({"role": "user", "content": repair})

    return last_code, last_category


def generate_torch_plans(
    *,
    benchmark: str,
    scale_factor: float,
    model: str,
    llm_provider: str = "litellm",
    prompt_path: Path,
    max_llm_rounds: int = 1,
    max_diffs: int = 5,
    limit: int | None = None,
    debug: bool = False,
) -> int:
    sf = sf_tag(scale_factor)
    sql_dir = BENCHMARKS_DIR / benchmark / "sql_queries"
    json_dir = json_plans_dir(benchmark, scale_factor, BENCHMARKS_DIR)
    log_path = baseline_log_path(benchmark, "generate_torch_plans.log", logs_root=BASELINE_LOGS_DIR)
    log = setup_logging(log_path, debug=debug)

    sql_files = sorted(sql_dir.glob("q*.sql"))
    if limit is not None:
        sql_files = sql_files[:limit]
    if not sql_files:
        log.error("No SQL files in {}", sql_dir)
        return 1

    log.info("benchmark={} scale_factor={}", benchmark, scale_factor)
    log.info(
        "llm_provider={} model={} max_llm_rounds={} max_diffs={} limit={}",
        llm_provider,
        model,
        max_llm_rounds,
        max_diffs,
        limit,
    )
    log.info("json_plans_dir={}", json_dir)
    log.info("torch_plans_dir={}", BASELINE_OUTPUTS_DIR / benchmark)
    log.info("")
    log.info("---- per-query ----")
    log.info("")

    template = prompt_path.read_text(encoding="utf-8")
    wants_json = JSON_PLAN_PLACEHOLDER in template
    client = llm_client(llm_provider, model=model)
    tables = load_tables(data_dir(benchmark, scale_factor, BENCHMARKS_DIR)) if max_llm_rounds > 1 else None
    json_attached = 0
    written = 0

    for sql_path in tqdm(sql_files, desc=f"generate {benchmark}:{sf}"):
        q = sql_path.stem
        out_py = torch_plan_path(benchmark, q, BASELINE_OUTPUTS_DIR)
        log.info("---- {} ----", q)

        user_prompt = template.replace(SQL_PLACEHOLDER, sql_path.read_text(encoding="utf-8").rstrip())
        if wants_json:
            jp = json_dir / f"{q}.json"
            if jp.is_file():
                plan = json.loads(jp.read_text(encoding="utf-8"))
                user_prompt = user_prompt.replace(JSON_PLAN_PLACEHOLDER, json.dumps(plan, indent=2))
                json_attached += 1
                log.info("json_plan={}", jp)
            else:
                user_prompt = user_prompt.replace(
                    JSON_PLAN_PLACEHOLDER, "(no JSON plan file for this query; use SQL only.)"
                )
                log.info("json_plan=(missing {})", jp)

        code, validation_category = llm_generate(
            client,
            user_prompt,
            sql_path,
            model=model,
            llm_provider=llm_provider,
            benchmark=benchmark,
            scale_factor=scale_factor,
            max_rounds=max_llm_rounds,
            max_diffs=max_diffs,
            log=log,
            tables=tables,
            debug=debug,
            query=q,
        )

        if max_llm_rounds > 1 and validation_category not in (None, "pass"):
            log.warning("ended with [{}] after {} round(s)", validation_category, max_llm_rounds)

        out_py.parent.mkdir(parents=True, exist_ok=True)
        out_py.write_text(code + "\n", encoding="utf-8")
        written += 1
        log.info("wrote {}", out_py)
        log.info("")

    log.info("---- summary ----")
    log.info("sql files processed: {}", len(sql_files))
    log.info("json plans attached: {}", json_attached)
    log.info("wrote: {}", written)
    log.info("log: {}", log_path)
    return 0


@hydra.main(version_base=None, config_path="conf", config_name="generate_torch_plans")
def main(cfg: DictConfig) -> None:
    raise SystemExit(
        generate_torch_plans(
            benchmark=cfg.benchmark,
            scale_factor=float(cfg.scale_factor),
            model=cfg.model,
            llm_provider=str(cfg.get("llm_provider", "litellm")),
            prompt_path=Path(cfg.prompt_path),
            max_llm_rounds=int(cfg.max_llm_rounds),
            max_diffs=int(cfg.max_diffs),
            limit=cfg.limit,
            debug=bool(cfg.debug),
        )
    )


if __name__ == "__main__":
    main()
