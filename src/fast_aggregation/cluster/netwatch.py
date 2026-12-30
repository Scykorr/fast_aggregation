"""Только чтение: ping, адаптер и процессы видеокарты. Замер скорости сюда не входит."""

from __future__ import annotations

import re
import socket
import subprocess


def parse_ping(text: str) -> dict:
    """Разбирает вывод ping. Если цифр нет, ping недоступен, значение не выдумывается."""

    raw = text or ""
    loss = re.search(r"(\d+(?:[.,]\d+)?)\s*%", raw)
    avg = re.search(r"(?:Average|avg|Average =)\s*=?\s*(\d+(?:[.,]\d+)?)\s*ms", raw, re.I)
    if avg is None:
        triple = re.search(r"=\s*(\d+(?:[.,]\d+)?)/(\d+(?:[.,]\d+)?)/", raw)
        if triple:
            avg = triple
            value = float(triple.group(2).replace(",", "."))
        else:
            value = None
    else:
        value = float(avg.group(1).replace(",", "."))
    if value is None and (loss is None or float(loss.group(1).replace(",", ".")) >= 100):
        return {"available": False, "detail": "ping недоступен", "ms": None, "loss": None}
    lost = float(loss.group(1).replace(",", ".")) if loss else None
    if value is None:
        return {"available": False, "detail": "ping недоступен", "ms": None, "loss": lost}
    return {"available": True, "detail": "", "ms": round(value, 2), "loss": lost}


def ping_host(host: str, *, runner=None) -> dict:
    if not host:
        return {"available": False, "detail": "ping недоступен", "ms": None, "loss": None}

    def _run(args: list[str]) -> str:
        if runner is not None:
            return runner(args)
        try:
            completed = subprocess.run(args, check=False, capture_output=True, text=True, timeout=6)
        except (OSError, subprocess.TimeoutExpired):
            return ""
        return (completed.stdout or "") + "\n" + (completed.stderr or "")

    import os

    if os.name == "nt":
        text = _run(["ping", "-n", "3", "-w", "1000", host])
    else:
        text = _run(["ping", "-c", "3", "-W", "1", host])
    return parse_ping(text)


def route_to(host: str) -> dict:
    """Локальный адрес, с которого ушёл бы пакет к узлу. Соединение не устанавливается."""

    if not host:
        return {"ip": "", "adapter": "", "link_mbps": None}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((host, 9))
        ip = sock.getsockname()[0]
    except OSError:
        return {"ip": "", "adapter": "", "link_mbps": None}
    finally:
        sock.close()
    adapter = ""
    speed = None
    try:
        import psutil

        stats = psutil.net_if_stats()
        for name, addrs in psutil.net_if_addrs().items():
            if any(getattr(addr, "address", "") == ip for addr in addrs):
                adapter = name
                info = stats.get(name)
                if info is not None and info.speed and info.speed > 0:
                    speed = int(info.speed)
                break
    except (ImportError, OSError):
        pass
    return {"ip": ip, "adapter": adapter, "link_mbps": speed}


def parse_nvidia_apps(text: str) -> list[dict]:
    rows = []
    for line in (text or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3 or not parts[0].isdigit():
            continue
        mem = parts[2].split()[0]
        rows.append({"pid": int(parts[0]), "name": parts[1], "vram_mb": int(float(mem)) if mem.replace(".", "", 1).isdigit() else None})
    return rows


def fitting_context(weight_mb: float, kv_mb: float, ctx: int, usable_mb: float) -> int:
    """Максимальный контекст, который влезает, если KV растёт линейно от заданного."""

    if weight_mb <= 0:
        return 0
    if kv_mb <= 0 or ctx <= 0:
        return int(ctx or 0) if weight_mb <= usable_mb else 0
    room = usable_mb - weight_mb
    if room <= 0:
        return 0
    raw = int(room / (kv_mb / ctx))
    stepped = raw - (raw % 256)
    return max(stepped, int(ctx) if weight_mb + kv_mb <= usable_mb else 0)
