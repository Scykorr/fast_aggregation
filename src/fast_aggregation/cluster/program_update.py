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


def github_small_installer_url(timeout: float = 4.0) -> str:
    """Маленький установщик из последнего выпуска GitHub. Пустая строка, если выпуска нет."""

    import httpx

    try:
        response = httpx.get(
            "https://api.github.com/repos/Scykorr/fast_aggregation/releases/latest",
            timeout=timeout,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "fastagg"},
            trust_env=False,
        )
    except (httpx.HTTPError, OSError):
        return ""
    if response.status_code != 200:
        return ""
    payload = response.json()
    assets = payload.get("assets") if isinstance(payload, dict) else None
    for asset in assets or []:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "")
        lowered = name.lower()
        if name.startswith("fastagg-setup-") and lowered.endswith(".exe") and "cuda" not in lowered:
            return str(asset.get("browser_download_url") or "")
    return ""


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
