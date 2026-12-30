"""Поиск GGUF по нескольким папкам. Одна фиксированная папка не обязательна."""

from __future__ import annotations

import sys
from pathlib import Path


def candidate_dirs(data_dir: Path, configured: list[Path], extras: list[Path] | None = None) -> list[Path]:
    found: list[Path] = []

    def add(folder: Path) -> None:
        try:
            resolved = folder.expanduser()
        except OSError:
            return
        if resolved in found:
            return
        found.append(resolved)

    add(data_dir / "models")
    add(Path.home() / ".fast_aggregation" / "models")
    if getattr(sys, "frozen", False):
        add(Path(sys.executable).resolve().parent / "models")
    for folder in configured:
        add(folder)
    for folder in extras or []:
        add(folder)
    return found


def find_gguf(folders: list[Path], name: str) -> Path | None:
    """Имя файла или кусок имени. Полный существующий путь возвращается как есть."""

    text = (name or "").strip()
    if not text:
        return None
    direct = Path(text)
    if direct.is_file():
        return direct
    needle = text.lower()
    matches: list[Path] = []
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in folder.rglob("*.gguf"):
            if not path.is_file() or path.name.endswith(".partial") or path.name.endswith(".part"):
                continue
            if path.name.lower() == needle or needle in path.name.lower():
                matches.append(path)
    if not matches:
        return None
    exact = [path for path in matches if path.name.lower() == needle]
    pool = exact or matches
    pool.sort(key=lambda path: (len(path.name), str(path)))
    return pool[0]
