"""Скачивание и распаковка архива llama.cpp в каталог кэша."""

from __future__ import annotations

import shutil
import stat
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx

from fast_aggregation.errors import RuntimeError_
from fast_aggregation.runtime.releases import ReleaseAsset, resolve_asset

Downloader = Callable[[str, Path], None]


def default_downloader(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".part")
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(60.0, read=120.0)) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_bytes(1024 * 256):
                    handle.write(chunk)
        temporary.replace(dest)
    except httpx.HTTPError as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError_(f"Не удалось скачать {url}: {exc}") from exc


_ARCHIVE_SUFFIXES = (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".zip", ".tar")


def runtime_folder_name(asset_name: str) -> str:
    """Каталог распаковки без суффикса архива, чтобы не совпасть с самим zip."""

    name = Path(asset_name).name
    lowered = name.lower()
    for suffix in _ARCHIVE_SUFFIXES:
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return name


def archive_path(cache_root: Path, asset: ReleaseAsset) -> Path:
    return cache_root / asset.tag / f"{asset.name}.archive"


def find_staged_archive(cache_root: Path, asset_name: str) -> Path | None:
    """Ищет заранее положенный архив. Имя файла — только basename."""

    safe = Path(asset_name).name
    if safe != asset_name or not safe:
        return None
    direct_candidates = [
        cache_root / safe,
        cache_root / f"{safe}.archive",
    ]
    for candidate in direct_candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    if not cache_root.is_dir():
        return None
    for candidate in cache_root.rglob(safe):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    for candidate in cache_root.rglob(f"{safe}.archive"):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def stage_archive(cache_root: Path, tag: str, source: Path) -> Path:
    """Копирует локальный архив в кэш координатора, без сети."""

    if not source.is_file():
        raise RuntimeError_(f"Файл сборки не найден: {source}")
    dest = cache_root / tag / f"{source.name}.archive"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != dest.resolve():
        shutil.copy2(source, dest)
    return dest


def ensure_runtime(
    tag: str,
    system: str,
    arch: str,
    backend: str,
    cache_root: Path,
    *,
    role: str = "rpc",
    cuda_build: str | None = None,
    downloader: Downloader | None = None,
    allow_download: bool = False,
    mirror: str | None = None,
    on_extract: Callable[[int, int], None] | None = None,
) -> Path:
    """Возвращает каталог с распакованной сборкой.

    role — `rpc` (нужен ggml-rpc-server) или `server` (нужен llama-server).
    Интернет не используется, пока allow_download не включён явно.
    mirror — базовый URL координатора, например https://192.168.1.10:8080/runtime.
    """

    asset = resolve_asset(tag, system, arch, backend, cuda_build=cuda_build)
    folder = cache_root / asset.tag / runtime_folder_name(asset.name)
    legacy = cache_root / asset.tag / asset.name
    if _has_binary(folder, system, role):
        return folder
    if legacy != folder and legacy.is_dir() and _has_binary(legacy, system, role):
        return legacy
    if folder.exists() and not folder.is_dir():
        raise RuntimeError_(
            f"На месте каталога сборки лежит файл {folder}. Уберите его и повторите."
        )
    folder.mkdir(parents=True, exist_ok=True)
    archive = archive_path(cache_root, asset)
    staged = find_staged_archive(cache_root, asset.name)
    if staged is not None and staged.resolve() != archive.resolve():
        shutil.copy2(staged, archive)
    if not archive.is_file() or archive.stat().st_size == 0:
        if mirror:
            fetch = downloader or default_downloader
            fetch(mirror.rstrip("/") + "/" + asset.name, archive)
        elif allow_download:
            fetch = downloader or default_downloader
            fetch(asset.url, archive)
        else:
            raise RuntimeError_(
                missing_runtime_message(
                    cache_root,
                    asset.tag,
                    required_runtime_names(
                        tag,
                        system,
                        arch,
                        include_server=role == "server" or backend.strip().lower() == "cpu",
                        rpc_backend=None if role == "server" else backend,
                        cuda_build=cuda_build,
                    ),
                )
            )
    extract_archive(archive, folder, on_progress=on_extract)
    _mark_executables(folder, system)
    if _os(system) == "windows" and backend.strip().lower() == "cuda":
        _overlay_cudart(folder, cache_root, asset.tag, cuda_build or "12.4")
    if not _has_binary(folder, system, role):
        raise RuntimeError_(
            f"В архиве {asset.name} нет бинарника для роли «{role}». Каталог: {folder}"
        )
    return folder


def required_runtime_names(
    tag: str,
    system: str,
    arch: str,
    *,
    include_server: bool,
    rpc_backend: str | None = None,
    cuda_build: str | None = None,
) -> list[tuple[str, str]]:
    """Имена архивов, которые нужны этой машине, и зачем каждый."""

    from fast_aggregation.runtime.cuda_select import cudart_archive_name
    from fast_aggregation.runtime.releases import engine_backend, resolve_asset

    rows: list[tuple[str, str]] = []
    seen: dict[str, int] = {}

    def add(name: str, purpose: str) -> None:
        if name in seen:
            index = seen[name]
            previous, old = rows[index]
            if purpose not in old:
                rows[index] = (previous, f"{old}; {purpose}")
            return
        seen[name] = len(rows)
        rows.append((name, purpose))

    if include_server:
        server = resolve_asset(tag, system, arch, engine_backend(system))
        add(server.name, "llama-server координатора")
    backend = (rpc_backend or "").strip().lower()
    if backend and backend not in {"auto", "none"}:
        asset = resolve_asset(tag, system, arch, backend, cuda_build=cuda_build)
        add(asset.name, "RPC узла")
        if system.strip().lower() == "windows" and backend == "cuda":
            build = cuda_build or "12.4"
            add(cudart_archive_name(build), "DLL CUDA для ggml-rpc-server")
    return rows


def missing_runtime_message(cache_root: Path, tag: str, rows: list[tuple[str, str]]) -> str:
    folder = cache_root / tag
    lines = [f"Для этой машины нужны архивы llama.cpp в {folder}:"]
    for name, purpose in rows:
        present = find_staged_archive(cache_root, name) is not None
        mark = "уже есть" if present else "нет файла"
        lines.append(f"- {name} — {purpose} ({mark})")
    lines.append(
        "Загрузка из интернета выключена. Скачать именно эти файлы: "
        "fastagg runtimes fetch или scripts/fetch-runtimes.ps1."
    )
    return "\n".join(lines)


def archive_download_url(tag: str, name: str) -> str:
    from fast_aggregation.constants import LLAMA_RELEASE_REPO

    return f"https://github.com/{LLAMA_RELEASE_REPO}/releases/download/{tag}/{name}"


def fetch_required_runtimes(
    cache_root: Path,
    tag: str,
    system: str,
    arch: str,
    *,
    include_server: bool,
    rpc_backend: str | None,
    cuda_build: str | None,
    downloader: Downloader | None = None,
) -> list[Path]:
    """Скачивает только архивы из required_runtime_names. Вызывается явной командой."""

    rows = required_runtime_names(
        tag,
        system,
        arch,
        include_server=include_server,
        rpc_backend=rpc_backend,
        cuda_build=cuda_build,
    )
    fetch = downloader or default_downloader
    folder = cache_root / tag
    folder.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for name, _purpose in rows:
        existing = find_staged_archive(cache_root, name)
        if existing is not None and existing.stat().st_size > 0:
            saved.append(existing)
            continue
        dest = folder / name
        fetch(archive_download_url(tag, name), dest)
        saved.append(dest)
    return saved


def install_cudart_dlls(target_dir: Path, archive: Path) -> int:
    """Кладёт DLL из архива cudart рядом с ggml-rpc-server."""

    target_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".dll"):
                continue
            name = Path(info.filename.replace("\\", "/")).name
            if not name:
                continue
            with bundle.open(info, "r") as source, (target_dir / name).open("wb") as handle:
                shutil.copyfileobj(source, handle)
            copied += 1
    return copied


def _overlay_cudart(folder: Path, cache_root: Path, tag: str, build: str) -> None:
    from fast_aggregation.runtime.cuda_select import cudart_archive_name

    name = cudart_archive_name(build)
    staged = find_staged_archive(cache_root, name) or find_staged_archive(cache_root / tag, name)
    if staged is None:
        return
    try:
        target = executable(folder, "windows", "rpc").parent
    except RuntimeError_:
        target = folder
    install_cudart_dlls(target, staged)


def executable(folder: Path, system: str, role: str) -> Path:
    """role: rpc | server."""

    base = "ggml-rpc-server" if role == "rpc" else "llama-server"
    if _os(system) == "windows":
        base += ".exe"
    matches = [path for path in folder.rglob(base) if path.is_file()]
    if not matches:
        raise RuntimeError_(f"В {folder} не найден {base}")
    matches.sort(key=lambda path: len(path.parts))
    return matches[0]


def extract_archive(archive: Path, dest: Path, on_progress: Callable[[int, int], None] | None = None) -> None:
    if dest.exists() and not dest.is_dir():
        raise RuntimeError_(f"Нельзя распаковать в {dest}: там уже лежит файл.")
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        _extract_zip(archive, dest, on_progress)
        return
    _extract_tar(archive, dest)


def _extract_zip(archive: Path, dest: Path, on_progress: Callable[[int, int], None] | None = None) -> None:
    with zipfile.ZipFile(archive) as bundle:
        infos = bundle.infolist()
        total = sum(max(0, info.file_size) for info in infos) or 1
        done = 0
        for info in infos:
            name = info.filename.replace("\\", "/")
            if not name or name.endswith("/"):
                if name:
                    _safe_target(dest, name).mkdir(parents=True, exist_ok=True)
                continue
            target = _safe_target(dest, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info, "r") as source, target.open("wb") as handle:
                shutil.copyfileobj(source, handle)
            done += max(0, info.file_size)
            if on_progress is not None:
                on_progress(done, total)


def _extract_tar(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:*") as bundle:
        if hasattr(tarfile, "data_filter"):
            # filter="data" отвергает пути с .. и специальные файлы (Python 3.12+).
            bundle.extractall(dest, filter="data")
            return
        for member in bundle.getmembers():
            if member.issym() or member.islnk():
                raise RuntimeError_(f"Архив содержит ссылку {member.name}, распаковка остановлена")
            _safe_target(dest, member.name)
        bundle.extractall(dest)


def _safe_target(dest: Path, name: str) -> Path:
    target = (dest / name).resolve()
    root = dest.resolve()
    if target != root and root not in target.parents:
        raise RuntimeError_(f"Архив пытается записать файл вне каталога: {name}")
    return target


def _mark_executables(folder: Path, system: str) -> None:
    if _os(system) == "windows":
        return
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix == "" or path.name.startswith("lib"):
            mode = path.stat().st_mode
            path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _has_binary(folder: Path, system: str, role: str) -> bool:
    try:
        executable(folder, system, role)
    except RuntimeError_:
        return False
    return True


def _os(system: str) -> str:
    return system.strip().lower()
