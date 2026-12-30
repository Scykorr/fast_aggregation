"""Короткий повтор запросов к эмбеддеру и реранкеру."""

from __future__ import annotations

import time
from collections.abc import Callable

RETRY_ON = ("503", "connection reset", "connectionreset", "10054", "temporarily")


def is_transient(detail: str, status: int | None = None) -> bool:
    if status == 503:
        return True
    text = (detail or "").lower()
    return any(token in text for token in RETRY_ON)


def call_with_retry(fn: Callable, *, attempts: int = 3, delays: tuple[float, ...] = (0.2, 0.5, 1.0)):
    last = None
    for index in range(max(1, attempts)):
        try:
            return fn()
        except Exception as exc:
            last = exc
            status = getattr(exc, "status", None)
            if index + 1 >= attempts or not is_transient(str(getattr(exc, "detail", exc)), status):
                raise
            time.sleep(delays[min(index, len(delays) - 1)])
    raise last
