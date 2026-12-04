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
        for path in folder.glob("fastagg-setup*.exe")
        if path.is_file() and "cuda" not in path.name.lower() and path.name.lower() != "previous.exe"
    ]
    if not files:
        return None
    files.sort(key=lambda path: path.stat().st_mtime)
    return files[-1]


def github_latest(timeout: float = 4.0) -> dict:
    """Последний выпуск: версия, ссылка на маленький установщик и sha256, если он приложен."""

    import httpx

    empty = {"version": "", "url": "", "sha256": ""}
    try:
        response = httpx.get(
            "https://api.github.com/repos/Scykorr/fast_aggregation/releases/latest",
            timeout=timeout,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "fastagg"},
            trust_env=False,
        )
    except (httpx.HTTPError, OSError):
        return empty
    if response.status_code != 200:
        return empty
    payload = response.json()
    if not isinstance(payload, dict):
        return empty
    tag = str(payload.get("tag_name") or "").lstrip("v")
    url = ""
    sha_url = ""
    for asset in payload.get("assets") or []:
        if not isinstance(asset, dict):
            continue
        name = str(asset.get("name") or "")
        lowered = name.lower()
        link = str(asset.get("browser_download_url") or "")
        if name.startswith("fastagg-setup-") and lowered.endswith(".exe") and "cuda" not in lowered:
            url = link
        if lowered.endswith(".sha256") and "cuda" not in lowered:
            sha_url = link
    sha = ""
    if sha_url:
        try:
            text = httpx.get(sha_url, timeout=timeout, trust_env=False)
            if text.status_code == 200:
                sha = text.text.strip().split()[0].lower()
        except (httpx.HTTPError, OSError, IndexError):
            sha = ""
    version = tag
    from fast_aggregation.cluster.rollout import version_from_installer_name

    named = version_from_installer_name(url)
    if named:
        version = named
    return {"version": version, "url": url, "sha256": sha}


def github_small_installer_url(timeout: float = 4.0) -> str:
    """Маленький установщик из последнего выпуска GitHub. Пустая строка, если выпуска нет."""

    return github_latest(timeout).get("url") or ""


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
