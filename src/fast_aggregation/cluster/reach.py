"""Почему узел не ответил: сеть, брандмауэр, программа или версия."""

from __future__ import annotations


def explain_unreachable(
    *,
    ping_ok: bool | None,
    tcp: str,
    http_error: str = "",
    version_mismatch: bool = False,
) -> dict:
    """tcp: open, refused, timeout или unknown."""

    if version_mismatch and tcp == "open":
        return {
            "code": "version",
            "text": "другая версия программы",
            "fix": None,
            "hint": "Поставьте на этот компьютер ту же сборку, что у координатора.",
        }
    if ping_ok is False and tcp != "open":
        return {
            "code": "network",
            "text": "нет сети: адрес не отвечает",
            "fix": None,
            "hint": "Проверьте кабель и что оба компьютера в одной подсети.",
        }
    if tcp == "timeout":
        return {
            "code": "firewall",
            "text": "порт 47000 не отвечает, похоже на брандмауэр",
            "fix": "firewall",
            "hint": "На этом компьютере разрешите входящий TCP 47000. На чужом компьютере это можно сделать только там.",
        }
    if tcp == "refused":
        return {
            "code": "down",
            "text": "программа не запущена: порт закрыт",
            "fix": None,
            "hint": "Запустите fastagg на этом компьютере, роль «Узел».",
        }
    if version_mismatch:
        return {
            "code": "version",
            "text": "другая версия программы",
            "fix": None,
            "hint": "Поставьте на этот компьютер ту же сборку, что у координатора.",
        }
    detail = (http_error or "нет ответа").strip()
    if len(detail) > 180:
        detail = detail[:180]
    return {"code": "http", "text": "нет ответа программы: " + detail, "fix": None, "hint": ""}


def probe_host(host: str, port: int, timeout: float = 0.4) -> tuple[bool | None, str]:
    """Возвращает (ping ответил или None, tcp: open|refused|timeout)."""

    import socket
    import subprocess
    import sys

    ping_ok: bool | None = None
    flag = "-n" if sys.platform == "win32" else "-c"
    wait = "-w" if sys.platform == "win32" else "-W"
    try:
        completed = subprocess.run(
            ["ping", flag, "1", wait, "1", host],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        ping_ok = completed.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ping_ok = None
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((host, int(port)))
        tcp = "open"
    except ConnectionRefusedError:
        tcp = "refused"
    except (TimeoutError, OSError):
        tcp = "timeout"
    finally:
        sock.close()
    return ping_ok, tcp


def firewall_command(port: int = 47000) -> str:
    return (
        f'netsh advfirewall firewall add rule name=fastagg-node dir=in action=allow protocol=TCP localport={int(port)}'
    )
