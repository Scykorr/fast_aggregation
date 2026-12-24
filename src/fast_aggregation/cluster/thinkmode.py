"""Режим рассуждения: явный параметр клиента важнее настройки."""

from __future__ import annotations

MODES = ("авто", "выкл", "вкл")


def normalize_mode(value: str | None, *, disable_thinking: bool = False) -> str:
    text = str(value or "").strip().lower()
    if text in {"авто", "auto"}:
        return "авто"
    if text in {"вкл", "on", "true"}:
        return "вкл"
    if text in {"выкл", "off", "false"}:
        return "выкл"
    return "выкл" if disable_thinking else "выкл"


def explicit_think(body: dict) -> bool | None:
    if "think" in body and body.get("think") is not None:
        return bool(body.get("think"))
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
        return bool(kwargs.get("enable_thinking"))
    return None


def resolve_thinking(body: dict, mode: str) -> bool | None:
    """True — включить, False — выключить, None — не вмешиваться."""

    explicit = explicit_think(body or {})
    if explicit is not None:
        return explicit
    chosen = normalize_mode(mode)
    if chosen == "авто":
        return None
    if chosen == "вкл":
        return True
    return False
