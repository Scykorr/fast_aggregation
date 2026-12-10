"""Обновление установленной программы установщиком, без git-дерева."""

from __future__ import annotations

from pathlib import Path


def silent_install_argv(installer: Path) -> list[str]:
    return [str(installer), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"]


def _light_setups(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return [
        path
        for path in folder.glob("fastagg-setup*.exe")
        if path.is_file() and "cuda" not in path.name.lower() and path.name.lower() != "previous.exe"
    ]


def local_installer(folder: Path) -> Path | None:
    files = _light_setups(folder)
    if not files:
        return None
    files.sort(key=lambda path: path.stat().st_mtime)
    return files[-1]


def find_light_installer(data_dir: Path, extra: list[Path] | None = None, home: Path | None = None) -> Path | None:
    """Самый новый маленький установщик: updates, загрузки, рабочий стол и папка программы."""

    from fast_aggregation.cluster.rollout import version_from_installer_name
    from fast_aggregation.version import version_parts

    root = home or Path.home()
    folders = [data_dir / "updates", root / "Downloads", root / "Desktop"]
    import sys

    if getattr(sys, "frozen", False):
        folders.append(Path(sys.executable).resolve().parent)
    folders.extend(extra or [])
    found: list[Path] = []
    seen: set[str] = set()
    for folder in folders:
        for path in _light_setups(folder):
            key = str(path.resolve()) if path.exists() else str(path)
            if key in seen:
                continue
            seen.add(key)
            found.append(path)
    if not found:
        return None

    def rank(path: Path) -> tuple:
        parsed = version_parts(version_from_installer_name(path.name))
        return (parsed, path.stat().st_mtime)

    return max(found, key=rank)


def select_installer_release(releases: list) -> dict:
    """Самая старшая версия с маленьким установщиком. Черновики пропускаются, предварительные выпуски нет."""

    from fast_aggregation.cluster.rollout import version_from_installer_name
    from fast_aggregation.version import version_parts

    best: dict | None = None
    best_key: tuple[int, int, int, int] | None = None
    for item in releases:
        if not isinstance(item, dict) or item.get("draft"):
            continue
        exe_url = ""
        exe_name = ""
        sha_url = ""
        for asset in item.get("assets") or []:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name") or "")
            lowered = name.lower()
            link = str(asset.get("browser_download_url") or "")
            if name.startswith("fastagg-setup-") and lowered.endswith(".exe") and "cuda" not in lowered:
                exe_url = link
                exe_name = name
            elif lowered.endswith(".sha256") and "cuda" not in lowered:
                sha_url = link
        if not exe_url:
            continue
        version = version_from_installer_name(exe_name) or str(item.get("tag_name") or "").lstrip("v")
        key = version_parts(version)
        if best_key is None or key > best_key:
            best_key = key
            best = {"version": version, "url": exe_url, "sha_url": sha_url, "prerelease": bool(item.get("prerelease"))}
    return best or {"version": "", "url": "", "sha_url": "", "prerelease": False}


def github_latest(timeout: float = 4.0) -> dict:
    """Самый новый установщик в списке выпусков, включая предварительные.

    /releases/latest предварительные выпуски не отдаёт и сейчас отвечает 404.
    """

    import httpx

    empty = {"version": "", "url": "", "sha256": "", "prerelease": False}
    try:
        response = httpx.get(
            "https://api.github.com/repos/Scykorr/fast_aggregation/releases",
            params={"per_page": 30},
            timeout=timeout,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "fastagg"},
            trust_env=False,
        )
    except (httpx.HTTPError, OSError):
        return empty
    if response.status_code != 200:
        return empty
    payload = response.json()
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list):
        return empty
    chosen = select_installer_release(payload)
    sha = ""
    if chosen.get("sha_url"):
        try:
            text = httpx.get(chosen["sha_url"], timeout=timeout, trust_env=False, follow_redirects=True)
            if text.status_code == 200 and text.text.strip():
                sha = text.text.strip().split()[0].lower()
        except (httpx.HTTPError, OSError, IndexError):
            sha = ""
    return {"version": chosen.get("version") or "", "url": chosen.get("url") or "", "sha256": sha, "prerelease": bool(chosen.get("prerelease"))}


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
