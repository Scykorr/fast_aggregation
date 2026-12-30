"""Использование уже установленного llama-server без скачивания архива."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from fast_aggregation.errors import FastAggError

ENV_NAME = "FASTAGG_LLAMA_BIN_DIR"


def configured_bin_dir(explicit: str | Path | None = None) -> Path | None:
    if explicit:
        path = Path(str(explicit)).expanduser()
        return path if str(path) else None
    raw = (os.environ.get(ENV_NAME) or "").strip()
    if not raw:
        return None
    return Path(raw).expanduser()


def resolve_binary(bin_dir: Path | str, role: str = "server") -> Path:
    root = Path(bin_dir).expanduser().resolve()
    if not root.is_dir():
        raise FastAggError(f"Каталог llama-bin не найден: {root}")
    names = {
        "server": ("llama-server", "llama-server.exe"),
        "rpc": ("ggml-rpc-server", "ggml-rpc-server.exe", "rpc-server", "rpc-server.exe"),
    }.get(role, ("llama-server", "llama-server.exe"))
    for name in names:
        direct = root / name
        if direct.is_file():
            return direct
    for name in names:
        found = shutil.which(name, path=str(root))
        if found:
            return Path(found)
    for name in names:
        matches = list(root.rglob(name))
        for match in matches:
            if match.is_file():
                return match
    raise FastAggError(
        f"В {root} нет исполняемого {names[0]}. Укажите каталог, где лежит собранный llama.cpp."
    )


def ensure_executable(path: Path) -> Path:
    target = Path(path).resolve()
    if not target.is_file():
        raise FastAggError(f"Бинарник не найден: {target}")
    if os.name != "nt":
        mode = target.stat().st_mode
        if not (mode & 0o111):
            try:
                target.chmod(mode | 0o111)
            except OSError as exc:
                raise FastAggError(f"Бинарник не исполняемый: {target}") from exc
        if not os.access(target, os.X_OK):
            raise FastAggError(f"Бинарник не исполняемый: {target}")
    return target


def probe_binary(path: Path, *, timeout: float = 8.0) -> dict:
    """Проверить, что бинарник реально запускается (``--version`` или ``-h``)."""

    target = ensure_executable(path)
    last_error = ""
    for args in ([str(target), "--version"], [str(target), "-h"], [str(target), "--help"]):
        try:
            completed = subprocess.run(
                args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            last_error = str(exc)
            continue
        text = ((completed.stdout or "") + "\n" + (completed.stderr or "")).strip()
        if completed.returncode in {0, 1} or "usage" in text.lower() or "llama" in text.lower():
            return {"ok": True, "path": str(target), "detail": text.splitlines()[0] if text else "ok"}
        last_error = text or f"код выхода {completed.returncode}"
    raise FastAggError(f"Не удалось запустить {target}: {last_error or 'нет ответа'}")


def resolve_and_probe(bin_dir: Path | str | None, role: str = "server") -> Path | None:
    if not bin_dir:
        return None
    path = resolve_binary(bin_dir, role=role)
    probe_binary(path)
    return path
