"""Ранняя проверка занятости портов с понятными русскими сообщениями."""

from __future__ import annotations

import socket
from dataclasses import dataclass

from fast_aggregation.errors import FastAggError

PORT_LABELS = {
    "ui": ("--ui-port", "дашборда / UI"),
    "dashboard": ("--ui-port", "дашборда / UI"),
    "api": ("--api-port", "API"),
    "llm": ("--llm-port", "llama-server / LLM"),
    "engine": ("--llm-port", "llama-server / LLM"),
    "node": ("--node-port", "узла"),
    "http": ("--node-port", "узла"),
    "rpc": ("--rpc-port", "RPC"),
    "discovery": ("--discovery-port", "обнаружения"),
}


@dataclass(frozen=True)
class PortSpec:
    kind: str
    port: int
    host: str = "0.0.0.0"
    required: bool = True
    auto: bool = False


def port_busy(port: int, host: str = "0.0.0.0") -> bool:
    return not port_free(port, host)


def port_free(port: int, host: str = "0.0.0.0") -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        sock.bind((host if host not in {"", "0.0.0.0"} else "0.0.0.0", int(port)))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def busy_message(kind: str, port: int) -> str:
    flag, title = PORT_LABELS.get(kind, (f"--{kind}-port", kind))
    return f"Порт {int(port)} уже занят (укажите {flag} …). Это порт {title}."


def require_free(kind: str, port: int, host: str = "0.0.0.0") -> None:
    if port_free(int(port), host):
        return
    raise FastAggError(busy_message(kind, port))


def pick_free_port(preferred: int, *, host: str = "127.0.0.1", span: int = 40, kind: str = "llm") -> int:
    """Автоподбор свободного локального порта, начиная с preferred."""

    start = max(1, int(preferred))
    for candidate in range(start, min(65535, start + max(1, span)) + 1):
        if port_free(candidate, host):
            return candidate
    raise FastAggError(busy_message(kind, preferred) + " Свободный порт рядом не найден.")


def check_ports(specs: list[PortSpec]) -> dict:
    """Проверить порты до старта служб. Для auto=True подбирает свободный."""

    chosen: dict[str, int] = {}
    notes: list[str] = []
    for spec in specs:
        port = int(spec.port)
        if spec.auto:
            if port_free(port, spec.host):
                chosen[spec.kind] = port
                continue
            free = pick_free_port(port, host=spec.host, kind=spec.kind)
            chosen[spec.kind] = free
            if free != port:
                notes.append(
                    f"Порт {port} для {PORT_LABELS.get(spec.kind, (spec.kind, spec.kind))[1]} занят, выбран {free}."
                )
            continue
        if not port_free(port, spec.host):
            if spec.required:
                raise FastAggError(busy_message(spec.kind, port))
            notes.append(busy_message(spec.kind, port))
            continue
        chosen[spec.kind] = port
    return {"ports": chosen, "notes": notes}
