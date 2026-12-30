"""Папка KV-слотов всегда привязана к текущей модели.

Пользовательский путь сохраняется только если он явно лежит вне
``<data-dir>/kv/``. Любое пустое значение или путь внутри ``kv/``
(в том числе от предыдущей модели) пересчитывается в
``<data-dir>/kv/<stem>``.
"""

from __future__ import annotations

from pathlib import Path


def resolve_slot_save_path(
    data_dir: Path | str,
    model_path: str | None,
    requested: str | None = None,
) -> str | None:
    text = str(requested or "").strip()
    if not model_path:
        return text or None
    root = Path(data_dir)
    default = root / "kv" / Path(str(model_path)).stem
    if not text:
        return str(default)
    candidate = Path(text)
    try:
        resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    except OSError:
        resolved = candidate if candidate.is_absolute() else root / candidate
    try:
        kv_root = (root / "kv").resolve()
    except OSError:
        kv_root = root / "kv"
    try:
        resolved.relative_to(kv_root)
    except ValueError:
        # Явный путь вне data-dir/kv — оставляем как задал пользователь.
        return str(candidate if candidate.is_absolute() else resolved)
    return str(default)


def ensure_slot_dir(path: str | None) -> str | None:
    if not path:
        return None
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)
