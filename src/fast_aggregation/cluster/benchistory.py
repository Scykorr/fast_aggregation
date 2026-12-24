"""История замеров «на этом железе» для сводной таблицы."""

from __future__ import annotations

import json
from pathlib import Path


def history_path(data_dir: Path) -> Path:
    return Path(data_dir) / "hardware-bench-history.json"


def load_bench_history(data_dir: Path) -> list[dict]:
    path = history_path(data_dir)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def append_bench_history(data_dir: Path, rows: list[dict]) -> list[dict]:
    history = load_bench_history(data_dir)
    history.extend(rows)
    path = history_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history[-200:], ensure_ascii=False, indent=2), encoding="utf-8")
    return history[-200:]


def clear_stale(data_dir: Path, *, keep_model: str = "") -> list[dict]:
    rows = load_bench_history(data_dir)
    if keep_model:
        kept = [row for row in rows if str(row.get("model") or "") == keep_model]
    else:
        kept = rows[-20:]
    history_path(data_dir).write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    return kept


def sort_history(rows: list[dict], key: str = "measured_at", reverse: bool = True) -> list[dict]:
    allowed = {"measured_at", "prefill_tps", "generation_tps", "peak_vram_mb", "n_ctx_slot", "model", "cache_type"}
    field = key if key in allowed else "measured_at"
    return sorted(rows, key=lambda row: (row.get(field) is None, row.get(field) or 0), reverse=reverse)
