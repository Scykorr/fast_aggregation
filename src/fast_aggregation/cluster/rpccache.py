"""Куда llama.cpp кладёт кэш RPC.

На Windows без LLAMA_CACHE это %LOCALAPPDATA%\\llama.cpp\\rpc, то есть диск C:.
Большой разрез забивает его на 10–15 ГиБ с каждого узла.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

# Меньше этого на C: — кэш уводим на другой диск.
CACHE_FREE_THRESHOLD_MB = 20 * 1024
# Другой диск «заметно свободнее», если на нём хотя бы вдвое больше и на 10 ГиБ сверху.
MUCH_MORE_RATIO = 2.0
MUCH_MORE_EXTRA_MB = 10 * 1024


def resolve_cache(saved: dict | None, env_value: str, drives: list[dict], system: str) -> dict:
    """Сохранённая папка важнее переменной окружения, переменная важнее автовыбора."""

    stored = saved or {}
    if stored.get("source") == "user":
        return {
            "path": str(stored.get("path") or "").strip(),
            "enabled": bool(stored.get("enabled", True)),
            "source": "user",
        }
    env = (env_value or "").strip()
    if env:
        enabled = bool(stored.get("enabled", True)) if stored else True
        return {"path": env, "enabled": enabled, "source": "env"}
    if stored.get("path"):
        return {
            "path": str(stored.get("path") or "").strip(),
            "enabled": bool(stored.get("enabled", True)),
            "source": str(stored.get("source") or "auto"),
        }
    return {"path": auto_cache_dir(drives, system), "enabled": True, "source": "auto"}


def auto_cache_dir(drives: list[dict], system: str) -> str:
    if not str(system or "").lower().startswith("win"):
        return ""
    fixed = [item for item in drives if item.get("fixed", True)]
    system_drive = next((item for item in fixed if str(item.get("letter") or "").upper() == "C"), None)
    others = [item for item in fixed if str(item.get("letter") or "").upper() not in {"", "C"}]
    best = max(others, key=lambda item: int(item.get("free_mb") or 0), default=None)
    free_c = int(system_drive.get("free_mb") or 0) if system_drive else 0
    tight = system_drive is None or free_c < CACHE_FREE_THRESHOLD_MB
    roomy = best is not None and int(best.get("free_mb") or 0) >= max(
        free_c * MUCH_MORE_RATIO,
        free_c + MUCH_MORE_EXTRA_MB,
    )
    if (tight or roomy) and best is not None:
        letter = str(best.get("letter") or "").rstrip(":\\").upper()
        return f"{letter}:\\fastagg\\rpc-cache"
    if system_drive is not None:
        return r"C:\fastagg\rpc-cache"
    return ""


def list_fixed_drives() -> list[dict]:
    if os.name != "nt":
        try:
            usage = shutil.disk_usage("/")
        except OSError:
            return []
        return [{"letter": "", "path": "/", "free_mb": usage.free // (1024 * 1024), "fixed": True}]
    import string

    rows = []
    for letter in string.ascii_uppercase:
        root = f"{letter}:\\"
        if not os.path.exists(root):
            continue
        fixed = True
        try:
            import ctypes

            kind = int(ctypes.windll.kernel32.GetDriveTypeW(root))
            fixed = kind == 3
        except (AttributeError, OSError, ValueError):
            fixed = True
        try:
            usage = shutil.disk_usage(root)
        except OSError:
            continue
        rows.append({"letter": letter, "path": root, "free_mb": usage.free // (1024 * 1024), "fixed": fixed})
    return rows


def drive_free_mb(path: str) -> int | None:
    cursor = Path(path)
    while not cursor.exists() and cursor.parent != cursor:
        cursor = cursor.parent
    if not cursor.exists():
        return None
    try:
        return shutil.disk_usage(cursor).free // (1024 * 1024)
    except OSError:
        return None


def folder_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total


def legacy_rpc_dir(localappdata: str | None = None) -> Path:
    base = localappdata or os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "llama.cpp" / "rpc"


def cache_rpc_dir(folder: str) -> Path:
    path = Path(folder)
    if path.name.lower() == "rpc":
        return path
    return path / "rpc"


def maybe_adopt_legacy_cache(folder: str) -> dict | None:
    """Переносит старый %LOCALAPPDATA%\\llama.cpp\\rpc в новую папку, если там ещё пусто или не хватает файлов."""

    if not str(folder or "").strip():
        return None
    legacy = legacy_rpc_dir()
    if folder_size_bytes(legacy) <= 0:
        return None
    return move_rpc_cache(legacy, folder)


def move_rpc_cache(source: Path, folder: str) -> dict:
    """Переносит %LOCALAPPDATA%\\llama.cpp\\rpc в LLAMA_CACHE/rpc."""

    target = cache_rpc_dir(folder)
    before = folder_size_bytes(source)
    target.mkdir(parents=True, exist_ok=True)
    moved = 0
    if source.is_dir():
        for item in list(source.iterdir()):
            destination = target / item.name
            if destination.exists():
                continue
            shutil.move(str(item), str(destination))
            moved += folder_size_bytes(destination) if destination.exists() else 0
        try:
            source.rmdir()
        except OSError:
            pass
    return {
        "moved_bytes": moved or before,
        "source": str(source),
        "target": str(target),
        "target_bytes": folder_size_bytes(target),
        "source_bytes": folder_size_bytes(source),
    }


def clear_rpc_cache(folder: str) -> dict:
    target = cache_rpc_dir(folder)
    before = folder_size_bytes(target)
    if target.is_dir():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    return {"cleared_bytes": before, "path": str(target)}


def required_cache_mb(model_mb: float) -> int:
    """На разрезе узел держит заметную долю весов в кэше, около половины файла."""

    return max(1024, int(float(model_mb) * 0.5))


def split_cache_error(rows: list[dict], model_mb: float) -> str:
    if len(rows) < 2 or model_mb <= 0:
        return ""
    need = required_cache_mb(model_mb)
    parts = []
    for row in rows:
        if row.get("enabled") is False:
            continue
        free = row.get("free_mb")
        if free is None:
            continue
        if int(free) >= need:
            continue
        place = row.get("path") or "папка по умолчанию"
        parts.append(
            f"На {row.get('name') or 'узле'} в папке кэша {place} свободно {int(free)} МиБ, "
            f"для разреза нужно около {need} МиБ. Смените папку кэша RPC или выключите кэш на этом узле."
        )
    return " ".join(parts)
