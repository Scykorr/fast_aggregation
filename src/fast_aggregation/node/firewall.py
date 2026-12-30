"""Входящие правила брандмауэра Windows для портов, до которых ходят другие машины."""

from __future__ import annotations

import platform
import subprocess

from fast_aggregation.bindpick import firewall_rules


def ensure_firewall_rules(runner=None) -> dict:
    """Добавляет правила. Без прав администратора узел продолжает работу и отдаёт баннер."""

    if runner is None and platform.system().lower() != "windows":
        return {"ok": True, "elevated": True, "banner": ""}
    if runner is None:
        runner = _netsh
    failed: list[str] = []
    for name, proto, ports in firewall_rules():
        delete = ["advfirewall", "firewall", "delete", "rule", f"name={name}"]
        add = [
            "advfirewall",
            "firewall",
            "add",
            "rule",
            f"name={name}",
            "dir=in",
            "action=allow",
            f"protocol={proto}",
            f"localport={ports}",
            "profile=any",
        ]
        runner(delete)
        if runner(add) != 0:
            failed.append(name)
    if not failed:
        return {"ok": True, "elevated": True, "banner": ""}
    return {
        "ok": False,
        "elevated": False,
        "banner": "Брандмауэр не изменён: нет прав администратора. Порты ролей могут быть закрыты.",
        "failed": failed,
    }


def _netsh(args: list[str]) -> int:
    try:
        completed = subprocess.run(
            ["netsh", *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=8,
        )
    except (OSError, subprocess.TimeoutExpired):
        return 1
    return int(completed.returncode)
