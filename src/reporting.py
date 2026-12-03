"""Persist machine-readable results and graph predictions."""

import json
import tempfile
from pathlib import Path
from typing import Any


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        pending.write_text(text, encoding="utf-8")
        pending.replace(path)


def json_text(data: Any) -> str:
    return (
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
