"""Надзор за процессами fastagg: ожидаемый набор и лишние копии.

Чужой исполняемый файл вне каталога сборок не трогаем. Экземпляр, который
сейчас обслуживает запрос, тоже не трогаем.
"""

from __future__ import annotations

import os
from pathlib import Path

PRODUCT_NAMES = {"fastagg", "fastagg.exe"}
RUNTIME_NAMES = {
    "llama-server",
    "llama-server.exe",
    "ggml-rpc-server",
    "ggml-rpc-server.exe",
}
SINGLE_PORTS = {11435, 18090, 47080}


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        left = os.path.normcase(os.path.abspath(str(path)))
        right = os.path.normcase(os.path.abspath(str(root)))
        return left == right or left.startswith(right.rstrip("\\/") + os.sep)


def _exe_name(item: dict) -> str:
    return Path(str(item.get("exe") or "")).name.lower()


def is_runtime(item: dict, roots: list[Path]) -> bool:
    """llama-server и ggml-rpc-server только из нашего каталога сборок."""

    name = _exe_name(item)
    exe = str(item.get("exe") or "")
    if name not in RUNTIME_NAMES or not exe:
        return False
    return any(_under(Path(exe), root) for root in roots)


def is_product(item: dict) -> bool:
    return _exe_name(item) in PRODUCT_NAMES


def _role_guess(item: dict) -> str:
    argv = [str(part).lower() for part in (item.get("argv") or [])]
    blob = " ".join(argv)
    name = Path(str(item.get("exe") or "")).name.lower()
    if "ggml-rpc-server" in name:
        return "rpc"
    if "--embedding" in argv or "--embedding" in blob:
        return "embedding"
    if "--reranking" in blob or "--rerank" in blob:
        return "rerank"
    return "llm"


def reconcile_processes(
    expected: list[dict],
    seen: list[dict],
    *,
    roots: list[Path],
    serving_pids: set[int] | None = None,
    busy_pids: set[int] | None = None,
) -> dict:
    """Делит свои процессы на ожидаемые и лишние. stops — кого остановить."""

    serving = {int(pid) for pid in (serving_pids or set())}
    busy = {int(pid) for pid in (busy_pids or set())}
    by_pid: dict[int, dict] = {}
    by_port: dict[int, list[dict]] = {}
    for item in expected:
        pid = int(item.get("pid") or 0)
        port = int(item.get("port") or 0)
        if pid <= 0:
            continue
        by_pid[pid] = item
        if port:
            by_port.setdefault(port, []).append(item)
    rows: list[dict] = []
    stops: list[dict] = []
    for item in seen:
        runtime = is_runtime(item, roots)
        product = is_product(item)
        if not runtime and not product:
            continue
        pid = int(item.get("pid") or 0)
        if pid <= 0:
            continue
        ports = [int(port) for port in (item.get("ports") or []) if int(port or 0)]
        owned = by_pid.get(pid)
        vram = item.get("vram_mb")
        if owned:
            rows.append(
                {
                    "role": owned.get("role") or _role_guess(item),
                    "pid": pid,
                    "port": int(owned.get("port") or (ports[0] if ports else 0)),
                    "vram_mb": vram,
                    "status": "expected",
                }
            )
            continue
        # Родительский fastagg.exe установщика порты не слушает. Это не вторая панель.
        if product and not runtime and not any(port in SINGLE_PORTS or port in by_port for port in ports):
            continue
        port = ports[0] if ports else 0
        reason = "осиротевший процесс"
        role = "agent" if product and not runtime else _role_guess(item)
        for candidate in ports:
            holders = by_port.get(candidate) or []
            if holders:
                port = candidate
                role = str(holders[0].get("role") or role)
                reason = "второй экземпляр" if role == "agent" else "дубль на порту"
                break
            if candidate in SINGLE_PORTS:
                port = candidate
                role = "agent"
                reason = "второй экземпляр"
                break
        if role in {"embedding", "rerank"} and not any(str(row.get("role")) == role for row in expected):
            reason = "роль остановлена"
        protected = pid in serving or pid in busy
        rows.append({"role": role, "pid": pid, "port": port, "vram_mb": vram, "status": "expected" if protected else "extra"})
        if not protected:
            stops.append({"role": role, "pid": pid, "port": port, "reason": reason})
    return {"rows": rows, "stops": stops}


def snapshot_processes() -> list[dict]:
    """Снимок процессов этой машины. Ошибка чтения портов не роняет надзор."""

    try:
        import psutil
    except ImportError:
        return []
    names = RUNTIME_NAMES | PRODUCT_NAMES
    rows: list[dict] = []
    for proc in psutil.process_iter(["pid", "exe", "name", "cmdline"]):
        try:
            name = str(proc.info.get("name") or Path(str(proc.info.get("exe") or "")).name).lower()
            if name not in names:
                continue
            pid = int(proc.info["pid"])
            exe = str(proc.info.get("exe") or "")
            argv = [str(part) for part in (proc.info.get("cmdline") or [])]
            ports: list[int] = []
            try:
                for conn in proc.net_connections(kind="tcp"):
                    if getattr(conn, "status", "") == psutil.CONN_LISTEN and conn.laddr:
                        ports.append(int(conn.laddr.port))
            except (psutil.Error, OSError):
                ports = []
        except (psutil.Error, TypeError, ValueError, KeyError):
            continue
        rows.append({"pid": pid, "exe": exe, "argv": argv, "ports": ports})
    return rows
