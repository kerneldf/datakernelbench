"""
Write ``prompts/kernel_plans/environment.md`` from installed package versions.

Run from repo root on the benchmark host::

    poetry run python utils/write_environment_versions.py
"""

from __future__ import annotations

import platform
from pathlib import Path

import cudf
import pandas as pd
import torch
import triton

OUTPUT = Path("prompts/kernel_plans/environment.md")


def write_environment_versions_prompt(output_path: str | Path = OUTPUT) -> Path:
    rows = [
        ("python", platform.python_version()),
        ("pandas", pd.__version__),
        ("cudf", cudf.__version__),
        ("torch", torch.__version__),
        ("triton", triton.__version__),
        ("cuda", torch.version.cuda or "n/a"),
    ]
    if torch.cuda.is_available():
        rows.append(("gpu", torch.cuda.get_device_name(0)))

    lines = [
        "<ENVIRONMENT_VERSIONS>\n\n",
        "| Component | Version |\n|-----------|---------|\n",
    ]
    for name, ver in rows:
        lines.append(f"| {name} | {ver} |\n")
    lines.append("\n</ENVIRONMENT_VERSIONS>\n")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(f"wrote {write_environment_versions_prompt().resolve()}")
