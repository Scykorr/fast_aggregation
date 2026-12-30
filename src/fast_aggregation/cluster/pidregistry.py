"""Реестр собственных PID в ``<data-dir>/pids.json``.

stop_cluster и очистка дублей завершают только зарегистрированные процессы
текущего пользователя с совпадающим cmdline/портом. Чужой llama-server
из другого data-dir или другого uid не трогается.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable


RUNTIME_NAMES = frozenset(
    {
        "ggml-rpc-server",
        "ggml-rpc-server.exe",
        "llama-server",
        "llama-server.exe",
        "rpc-server",
        "rpc-server.exe",
    }
)


def pids_path(data_dir: Path) -> Path:
    return Path(data_dir) / "pids.json"


def load_registry(data_dir: Path) -> list[dict]:
    path = pids_path(data_dir)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(raw, dict) and isinstance(raw.get("processes"), list):
        rows = raw["processes"]
    elif isinstance(raw, list):
        rows = raw
    else:
        return []
    return [item for item in rows if isinstance(item, dict) and int(item.get("pid") or 0) > 0]


def save_registry(data_dir: Path, rows: list[dict]) -> None:
    path = pids_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"updated_at": time.time(), "processes": list(rows)}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def current_uid() -> int | None:
    getter = getattr(os, "getuid", None)
    if callable(getter):
        try:
            return int(getter())
        except OSError:
            return None
    return None


def register_process(
    data_dir: Path,
    *,
    pid: int,
    role: str,
    port: int | None = None,
    cmdline: str | list[str] | None = None,
    exe: str | None = None,
    uid: int | None = None,
    start_time: float | None = None,
) -> dict:
    rows = [item for item in load_registry(data_dir) if int(item.get("pid") or 0) != int(pid)]
    entry = {
        "pid": int(pid),
        "role": str(role or "unknown"),
        "port": int(port) if port else None,
        "cmdline": _cmdline_text(cmdline),
        "exe": str(exe or ""),
        "uid": int(uid) if uid is not None else current_uid(),
        "start_time": float(start_time if start_time is not None else time.time()),
    }
    rows.append(entry)
    save_registry(data_dir, rows)
    return entry


def unregister_process(data_dir: Path, pid: int) -> None:
    rows = [item for item in load_registry(data_dir) if int(item.get("pid") or 0) != int(pid)]
    save_registry(data_dir, rows)


def clear_dead(data_dir: Path, *, alive: Callable[[int], bool] | None = None) -> list[dict]:
    check = alive or _pid_alive
    kept = []
    dropped = []
    for item in load_registry(data_dir):
        if check(int(item["pid"])):
            kept.append(item)
        else:
            dropped.append(item)
    save_registry(data_dir, kept)
    return dropped


def owned_entry(
    data_dir: Path,
    pid: int,
    *,
    inspect: Callable[[int], dict | None] | None = None,
) -> dict | None:
    """Вернуть запись реестра, если процесс всё ещё наш."""

    wanted = int(pid)
    for item in load_registry(data_dir):
        if int(item.get("pid") or 0) != wanted:
            continue
        live = (inspect or inspect_process)(wanted)
        if live is None:
            return None
        if not matches_owned(item, live):
            return None
        return item
    return None


def matches_owned(entry: dict, live: dict) -> bool:
    """Перепроверка uid и cmdline/порта перед kill."""

    entry_uid = entry.get("uid")
    live_uid = live.get("uid")
    if entry_uid is not None and live_uid is not None and int(entry_uid) != int(live_uid):
        return False
    self_uid = current_uid()
    if self_uid is not None and live_uid is not None and int(live_uid) != int(self_uid):
        return False
    name = Path(str(live.get("name") or live.get("exe") or "")).name.lower()
    if name and name not in RUNTIME_NAMES:
        # Имя могло смениться из-за обёртки — тогда сверяем cmdline.
        remembered = str(entry.get("cmdline") or "").lower()
        live_cmd = str(live.get("cmdline") or "").lower()
        if remembered and remembered not in live_cmd and live_cmd not in remembered:
            return False
    port = entry.get("port")
    if port:
        ports = {int(item) for item in (live.get("ports") or []) if int(item or 0)}
        if ports and int(port) not in ports:
            # cmdline с --port всё ещё считается своим
            blob = str(live.get("cmdline") or "")
            if f"--port {int(port)}" not in blob and f"--port={int(port)}" not in blob:
                return False
    remembered = str(entry.get("cmdline") or "").strip()
    live_cmd = str(live.get("cmdline") or "").strip()
    if remembered and live_cmd:
        left = _normalize_cmd(remembered)
        right = _normalize_cmd(live_cmd)
        if left and right and left not in right and right not in left:
            # допускаем совпадение по exe+role marker
            exe = Path(str(live.get("exe") or entry.get("exe") or "")).name.lower()
            if exe not in RUNTIME_NAMES:
                return False
    return True


def list_killable(
    data_dir: Path,
    *,
    inspect: Callable[[int], dict | None] | None = None,
    roles: set[str] | None = None,
) -> list[dict]:
    out = []
    for item in load_registry(data_dir):
        if roles is not None and str(item.get("role") or "") not in roles:
            continue
        live = (inspect or inspect_process)(int(item["pid"]))
        if live is None:
            continue
        if matches_owned(item, live):
            out.append({**item, "live": live})
    return out


def stop_owned(
    data_dir: Path,
    *,
    kill: Callable[[int], None],
    inspect: Callable[[int], dict | None] | None = None,
    alive: Callable[[int], bool] | None = None,
    roles: set[str] | None = None,
) -> dict:
    """Завершить только свои процессы. Чужие не трогает."""

    check = alive or _pid_alive
    stopped = []
    skipped = []
    already_dead = []
    errors = []
    for item in list(load_registry(data_dir)):
        pid = int(item.get("pid") or 0)
        if roles is not None and str(item.get("role") or "") not in roles:
            continue
        if not check(pid):
            already_dead.append(item)
            unregister_process(data_dir, pid)
            continue
        live = (inspect or inspect_process)(pid)
        if live is None or not matches_owned(item, live):
            skipped.append({"pid": pid, "role": item.get("role"), "reason": "не совпал uid/cmdline/порт — чужой процесс"})
            continue
        try:
            kill(pid)
        except Exception as exc:  # noqa: BLE001 — отчёт стопа должен жить
            errors.append({"pid": pid, "role": item.get("role"), "error": str(exc)})
            continue
        if check(pid):
            try:
                kill(pid)
            except Exception as exc:  # noqa: BLE001
                errors.append({"pid": pid, "role": item.get("role"), "error": str(exc)})
                continue
        if check(pid):
            errors.append({"pid": pid, "role": item.get("role"), "error": "процесс всё ещё жив"})
        else:
            stopped.append(item)
            unregister_process(data_dir, pid)
    return {
        "stopped": stopped,
        "already_dead": already_dead,
        "skipped": skipped,
        "errors": errors,
        "stopped_count": len(stopped),
        "already_dead_count": len(already_dead),
        "skipped_count": len(skipped),
        "error_count": len(errors),
    }


def inspect_process(pid: int) -> dict | None:
    try:
        import psutil
    except ImportError:
        return None
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return None
        cmdline = proc.cmdline()
        ports: list[int] = []
        try:
            for conn in proc.net_connections(kind="inet"):
                if conn.laddr and conn.status in {"LISTEN", "NONE"}:
                    ports.append(int(conn.laddr.port))
        except (psutil.Error, AttributeError):
            ports = []
        return {
            "pid": int(pid),
            "uid": _proc_uid(proc),
            "name": proc.name(),
            "exe": proc.exe() if hasattr(proc, "exe") else "",
            "cmdline": _cmdline_text(cmdline),
            "ports": ports,
            "create_time": float(proc.create_time()),
        }
    except Exception:
        return None


def _proc_uid(proc: Any) -> int | None:
    try:
        uids = proc.uids()
        return int(uids.real)
    except Exception:
        return None


def _pid_alive(pid: int) -> bool:
    if int(pid or 0) <= 0:
        return False
    try:
        import psutil

        proc = psutil.Process(int(pid))
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except Exception:
        pass
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def _cmdline_text(value: str | list[str] | None) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(str(part) for part in value)
    return str(value)


def _normalize_cmd(text: str) -> str:
    return " ".join(str(text or "").replace("\\", "/").split()).lower()
