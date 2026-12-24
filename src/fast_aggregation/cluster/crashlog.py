"""История аварийных остановок llama-server и вспомогательных процессов."""

from __future__ import annotations

import json
import time
from pathlib import Path


def crash_path(data_dir: Path) -> Path:
    return Path(data_dir) / "crash-history.json"


def load_crashes(data_dir: Path) -> list[dict]:
    path = crash_path(data_dir)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def record_crash(data_dir: Path, *, role: str, code: int | None, tail: str) -> dict:
    row = {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "role": role,
        "code": code,
        "tail": (tail or "")[-2000:],
    }
    rows = load_crashes(data_dir)
    rows.append(row)
    path = crash_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows[-30:], ensure_ascii=False, indent=2), encoding="utf-8")
    return row


def last_crash(data_dir: Path) -> dict | None:
    rows = load_crashes(data_dir)
    return rows[-1] if rows else None
