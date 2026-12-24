"""Пресеты сэмплинга. Параметр клиента важнее сохранённого значения."""

from __future__ import annotations

KEYS = ("temperature", "top_p", "min_p", "top_k", "repeat_penalty")

PRESETS = {
    "client": {"label": "По умолчанию / клиентский"},
    "rag": {
        "label": "Точный RAG",
        "temperature": 0.1,
        "top_p": 0.8,
        "min_p": 0.05,
        "top_k": 20,
        "repeat_penalty": 1.05,
    },
    "analytics": {
        "label": "Аналитика",
        "temperature": 0.3,
        "top_p": 0.9,
        "min_p": 0.05,
        "top_k": 40,
        "repeat_penalty": 1.1,
    },
    "chat": {
        "label": "Свободный чат",
        "temperature": 0.8,
        "top_p": 0.95,
        "min_p": 0.02,
        "top_k": 40,
        "repeat_penalty": 1.05,
    },
}


def preset_values(name: str, custom: dict | None = None) -> dict:
    base = dict(PRESETS.get(name) or PRESETS["client"])
    base.pop("label", None)
    for key in KEYS:
        if custom and custom.get(key) not in (None, ""):
            base[key] = custom[key]
    return base


def client_value(body: dict, key: str):
    if key in body and body.get(key) is not None:
        return body.get(key)
    options = body.get("options") if isinstance(body.get("options"), dict) else {}
    if key in options and options.get(key) is not None:
        return options.get(key)
    return None


def apply_sampling(body: dict, defaults: dict | None) -> dict:
    """Подставляет только те поля, которых клиент не передал."""

    merged = dict(body or {})
    for key in KEYS:
        if client_value(merged, key) is not None:
            continue
        if defaults and defaults.get(key) not in (None, ""):
            merged[key] = defaults[key]
    return merged


def sampling_payload(body: dict) -> dict:
    payload = {}
    for key in KEYS:
        value = client_value(body, key)
        if value is not None:
            payload[key] = value
    return payload
