"""Обновление установленной программы установщиком, без git-дерева."""

from __future__ import annotations

from pathlib import Path


def silent_install_argv(installer: Path) -> list[str]:
    return [str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"]


def local_installer(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    files = [
        path
        for path in folder.glob("fastagg-setup-*.exe")
        if path.is_file() and "cuda" not in path.name.lower()
    ]
    if not files:
        files = [path for path in folder.glob("*.exe") if path.is_file()]
    if not files:
        return None
    files.sort(key=lambda path: path.stat().st_mtime)
    return files[-1]


def choose_update_source(
    *,
    local: Path | None,
    lan_url: str = "",
    github_url: str = "",
    online: bool = False,
) -> dict:
    """Сначала файл на диске, потом раздача координатора по LAN, потом GitHub."""

    if local is not None and local.is_file():
        return {"source": "file", "path": str(local), "url": ""}
    if lan_url.strip():
        return {"source": "lan", "path": "", "url": lan_url.strip()}
    if online and github_url.strip():
        return {"source": "github", "path": "", "url": github_url.strip()}
    return {
        "source": "none",
        "path": "",
        "url": "",
        "detail": "Нет интернета и локального установщика. Положите fastagg-setup.exe в папку updates координатора.",
    }
