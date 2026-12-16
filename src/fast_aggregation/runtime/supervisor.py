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


def supervisor_mode(explicit: str | None = None) -> str:
    """off — ничего не снимать. duplicate — только явный дубль порта. enforce — ещё и старых сирот."""

    raw = (explicit if explicit is not None else os.environ.get("FASTAGG_SUPERVISOR", "")).strip().lower()
    if raw in {"0", "off", "false", "no"}:
        return "off"
    if raw in {"enforce", "all"}:
        return "enforce"
    return "duplicate"


def reconcile_processes(
    expected: list[dict],
    seen: list[dict],
    *,
    roots: list[Path],
    serving_pids: set[int] | None = None,
    busy_pids: set[int] | None = None,
    known_pids: set[int] | None = None,
    parent_pid: int | None = None,
    launching: bool = False,
    mode: str | None = None,
) -> dict:
    """Делит свои процессы на ожидаемые и лишние.

    stops — кого реально остановить. reports — лишние, которых только показываем.
    По умолчанию снимается только процесс, который слушает порт, уже занятый другим ожидаемым pid.
    """

    policy = supervisor_mode(mode)
    serving = {int(pid) for pid in (serving_pids or set())}
    busy = {int(pid) for pid in (busy_pids or set())}
    known = {int(pid) for pid in (known_pids or set())}
    by_pid: dict[int, dict] = {}
    by_port: dict[int, list[dict]] = {}
    for item in expected:
        pid = int(item.get("pid") or 0)
        port = int(item.get("port") or 0)
        if pid <= 0:
            continue
        by_pid[pid] = item
        known.add(pid)
        if port:
            by_port.setdefault(port, []).append(item)
    rows: list[dict] = []
    stops: list[dict] = []
    reports: list[dict] = []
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
        if owned or pid in known or pid in serving or pid in busy:
            role = (owned or {}).get("role") or _role_guess(item)
            port = int((owned or {}).get("port") or (ports[0] if ports else 0))
            rows.append({"role": role, "pid": pid, "port": port, "vram_mb": vram, "status": "expected"})
            continue
        if product and not runtime and not any(port in SINGLE_PORTS or port in by_port for port in ports):
            continue
        port = ports[0] if ports else 0
        reason = "осиротевший процесс"
        role = "agent" if product and not runtime else _role_guess(item)
        duplicate = False
        for candidate in ports:
            holders = [holder for holder in (by_port.get(candidate) or []) if int(holder.get("pid") or 0) != pid]
            if holders:
                port = candidate
                role = str(holders[0].get("role") or role)
                reason = "второй экземпляр" if role == "agent" else "дубль на порту"
                duplicate = True
                break
        if not duplicate and role in {"embedding", "rerank"} and not any(str(row.get("role")) == role for row in expected):
            reason = "роль остановлена"
        ppid = item.get("ppid")
        child = parent_pid is not None and ppid is not None and int(ppid) == int(parent_pid)
        age = item.get("age_sec")
        young = age is None or float(age) < 180
        kill = False
        if policy != "off" and duplicate and pid not in serving and pid not in busy:
            kill = True
        elif policy == "enforce" and not duplicate and not launching and not child and runtime and not young and ports:
            kill = True
        elif policy == "enforce" and not duplicate and not launching and not child and runtime and not young and not ports:
            kill = False
        row = {"role": role, "pid": pid, "port": port, "vram_mb": vram, "status": "extra", "reason": reason}
        rows.append(row)
        if kill:
            stops.append({"role": role, "pid": pid, "port": port, "reason": reason})
        else:
            reports.append(row)
    return {"rows": rows, "stops": stops, "reports": reports}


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
            ppid = None
            age = None
            try:
                live = psutil.Process(pid)
                ppid = int(live.ppid())
                age = max(0.0, __import__("time").time() - float(live.create_time()))
                for conn in live.net_connections(kind="tcp"):
                    if getattr(conn, "status", "") == psutil.CONN_LISTEN and conn.laddr:
                        ports.append(int(conn.laddr.port))
            except (psutil.Error, OSError, ValueError):
                ports = []
        except (psutil.Error, TypeError, ValueError, KeyError):
            continue
        rows.append({"pid": pid, "exe": exe, "argv": argv, "ports": ports, "ppid": ppid, "age_sec": age})
    return rows
