"""Состояние живой проверки роли и решение, когда её перезапускать."""

from __future__ import annotations

FAILS_BEFORE_RESTART = 3
MAX_RESTARTS = 3
RESTART_WINDOW_SEC = 600
BACKOFF_BASE_SEC = 15


def fresh_check() -> dict:
    return {
        "state": "checking",
        "error": "",
        "detail": "проверяем…",
        "last_ok": None,
        "latency_ms": None,
        "fails": 0,
        "restarts": [],
        "restart_blocked": False,
    }


def note_result(row: dict | None, *, ok: bool, error: str, now: float, latency_ms: float | None) -> dict:
    current = dict(row or fresh_check())
    restarts = list(current.get("restarts") or [])
    if ok:
        current.update(
            {
                "state": "ok",
                "error": "",
                "detail": "ок",
                "last_ok": now,
                "latency_ms": latency_ms,
                "fails": 0,
                "restarts": [],
                "restart_blocked": False,
            }
        )
        return current
    fails = int(current.get("fails") or 0) + 1
    state = "down" if fails >= FAILS_BEFORE_RESTART or current.get("restart_blocked") else "degraded"
    current.update(
        {
            "state": state,
            "error": error,
            "detail": error or "проверка не прошла",
            "latency_ms": latency_ms,
            "fails": fails,
            "restarts": restarts,
        }
    )
    return current


def recent_restarts(row: dict, now: float) -> list[float]:
    return [float(item) for item in (row.get("restarts") or []) if now - float(item) <= RESTART_WINDOW_SEC]


def restart_due(row: dict, now: float) -> bool:
    """После трёх неудач подряд — один перезапуск, не чаще паузы и не больше трёх за 10 минут."""

    if row.get("restart_blocked"):
        return False
    fails = int(row.get("fails") or 0)
    if fails < FAILS_BEFORE_RESTART or fails % FAILS_BEFORE_RESTART != 0:
        return False
    recent = recent_restarts(row, now)
    if len(recent) >= MAX_RESTARTS:
        return False
    if recent:
        delay = BACKOFF_BASE_SEC * (3 ** (len(recent) - 1))
        if now < recent[-1] + delay:
            return False
    return True


def mark_restart(row: dict, now: float) -> dict:
    current = dict(row)
    restarts = list(current.get("restarts") or [])
    restarts.append(now)
    current["restarts"] = restarts
    current["fails"] = 0
    current["state"] = "checking"
    current["detail"] = "проверяем…"
    if len(recent_restarts(current, now)) >= MAX_RESTARTS:
        current["restart_blocked"] = True
        current["state"] = "down"
        current["detail"] = (current.get("error") or "Роль не поднялась") + ". Нажмите «Перезапустить роль»."
    return current


def public_check(row: dict | None) -> dict:
    current = row or fresh_check()
    return {
        "state": current.get("state") or "checking",
        "error": current.get("error") or "",
        "detail": current.get("detail") or "проверяем…",
        "last_ok": current.get("last_ok"),
        "latency_ms": current.get("latency_ms"),
        "restarts": len(current.get("restarts") or []),
        "blocked": bool(current.get("restart_blocked")),
    }
