"""Планировщик медленного линка, история запусков, слоты и проверки перед стартом."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

SLOW_LINK_MBPS = 500.0
FAST_LINK_MBPS = 1000.0
DEFAULT_SLOT_TIMEOUT_SEC = 20 * 60
GGUF_MAGIC = b"GGUF"


def link_mbps(node) -> float | None:
    """Скорость линка: сначала ОС, затем замер скачивания."""

    for raw in (getattr(node, "link_mbps", None), getattr(node, "bandwidth_mbps", None)):
        try:
            if raw is not None and float(raw) > 0:
                return float(raw)
        except (TypeError, ValueError):
            continue
    if isinstance(node, dict):
        for key in ("link_mbps", "bandwidth_mbps"):
            try:
                if node.get(key) is not None and float(node.get(key)) > 0:
                    return float(node.get(key))
            except (TypeError, ValueError):
                continue
    return None


def is_slow_link(mbps: float | None) -> bool:
    return mbps is not None and float(mbps) < SLOW_LINK_MBPS


def is_fast_link(mbps: float | None) -> bool:
    return mbps is not None and float(mbps) >= FAST_LINK_MBPS


def prefer_fast_rpc(devices: list, warnings: list[str], need_mb: float | None) -> list:
    """Медленный узел входит в RPC только если без него модель не помещается."""

    speeds = {device.node_id: getattr(device, "bandwidth_mbps", None) for device in devices}
    fast_ids = {node_id for node_id, speed in speeds.items() if is_fast_link(speed)}
    slow_ids = {node_id for node_id, speed in speeds.items() if is_slow_link(speed)}
    if not fast_ids or not slow_ids:
        return devices
    fast_memory = sum(int(device.memory_mb or 0) for device in devices if device.node_id in fast_ids)
    if need_mb and fast_memory < float(need_mb):
        names = sorted({device.node_name or device.node_id for device in devices if device.node_id in slow_ids})
        warnings.append(
            "Медленный узел "
            + ", ".join(names)
            + " включён в RPC-разрез: на быстрых узлах модель не помещается"
        )
        return devices
    kept = [device for device in devices if device.node_id not in slow_ids]
    if not kept:
        return devices
    names = sorted({device.node_name or device.node_id for device in devices if device.node_id in slow_ids})
    warnings.append(
        "Медленный узел "
        + ", ".join(names)
        + " оставлен для вспомогательных ролей: основная модель идёт по быстрому линку"
    )
    return kept


def prefer_slow_aux(candidates: list) -> list:
    """Сначала медленные узлы, если они вообще есть среди кандидатов."""

    slow = [item for item in candidates if is_slow_link(getattr(item, "bandwidth_mbps", None))]
    return slow or list(candidates)


def history_path(data_dir: Path) -> Path:
    return Path(data_dir) / "launch-history.json"


def load_history(data_dir: Path) -> list[dict]:
    path = history_path(data_dir)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def record_launch(data_dir: Path, row: dict) -> None:
    rows = load_history(data_dir)
    rows.append(row)
    path = history_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows[-80:], ensure_ascii=False, indent=2), encoding="utf-8")


def calibrate_context(estimated: int, history: list[dict], *, model: str, cache: str, nodes: str) -> tuple[int, str]:
    """Уточняет линейную оценку по подтверждённому потолку или провалу."""

    matched = [
        row
        for row in history
        if str(row.get("model") or "") == model
        and str(row.get("cache") or "") == cache
        and str(row.get("nodes") or "") == nodes
    ]
    if not matched:
        return int(estimated or 0), ""
    ok_ctx = [int(row.get("ctx_size") or 0) for row in matched if row.get("result") == "ok"]
    fail_ctx = [int(row.get("ctx_size") or 0) for row in matched if row.get("result") == "oom_or_fail"]
    adjusted = int(estimated or 0)
    note = ""
    if ok_ctx:
        ceiling = max(ok_ctx)
        if adjusted < ceiling:
            adjusted = ceiling
            note = "оценка уточнена по прошлому запуску"
    if fail_ctx:
        floor_fail = min(item for item in fail_ctx if item > 0) if any(item > 0 for item in fail_ctx) else 0
        if floor_fail and adjusted >= floor_fail:
            adjusted = max(0, floor_fail - 256)
            note = "оценка уточнена по прошлому запуску"
    return adjusted, note


def slot_timeout_sec() -> float:
    raw = os.environ.get("FASTAGG_SLOT_TIMEOUT_SEC", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_SLOT_TIMEOUT_SEC
    except ValueError:
        value = DEFAULT_SLOT_TIMEOUT_SEC
    return max(30.0, value)


def summarize_slots(slots: list, *, started_at: float | None, now: float | None = None, timeout: float | None = None) -> dict:
    rows = slots if isinstance(slots, list) else []
    busy = 0
    longest = 0.0
    hung = False
    clock = time.time() if now is None else now
    limit = slot_timeout_sec() if timeout is None else timeout
    for item in rows:
        if not isinstance(item, dict):
            continue
        state = item.get("state")
        processing = bool(item.get("is_processing") or state == 1 or str(state).lower() in {"processing", "busy"})
        if processing:
            busy += 1
        elapsed = item.get("t_elapsed") or item.get("elapsed") or 0
        try:
            longest = max(longest, float(elapsed or 0))
        except (TypeError, ValueError):
            pass
    if started_at is not None and busy:
        longest = max(longest, clock - float(started_at))
    if busy and longest >= limit:
        hung = True
    return {
        "total": len(rows),
        "busy": busy,
        "elapsed_sec": round(longest, 1),
        "hung": hung,
        "timeout_sec": int(limit),
    }


def check_gguf(path: str | Path) -> None:
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"Файл модели не найден: {file}")
    try:
        with file.open("rb") as handle:
            magic = handle.read(4)
    except OSError as exc:
        raise ValueError(f"GGUF не читается: {file}: {exc}") from exc
    if magic != GGUF_MAGIC:
        raise ValueError(f"Файл не похож на GGUF: нет заголовка GGUF в {file.name}")


def disk_free_mb(path: str | Path) -> int:
    target = Path(path)
    probe = target if target.exists() else target.parent
    try:
        usage = shutil.disk_usage(probe)
    except OSError:
        return 0
    return int(usage.free // (1024 * 1024))


def require_disk(path: str | Path, need_mb: int) -> None:
    free = disk_free_mb(path)
    if free < int(need_mb):
        raise ValueError(f"На диске мало места: свободно {free} МиБ, нужно хотя бы {int(need_mb)} МиБ для кэша RPC/KV")


def folder_size_mb(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return int(total // (1024 * 1024))


def version_warnings(coordinator: str, nodes: list[dict]) -> list[str]:
    notes = []
    for node in nodes:
        version = str(node.get("version") or "")
        name = str(node.get("label") or node.get("name") or node.get("node_id") or "узел")
        if version and version != str(coordinator or ""):
            notes.append(f"{name} на версии {version}, координатор {coordinator}")
    return notes
