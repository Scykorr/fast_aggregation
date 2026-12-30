"""Пресеты сэмплинга. По умолчанию параметр клиента важнее сохранённого значения."""

from __future__ import annotations

import json
from pathlib import Path

KEYS = (
    "temperature",
    "top_p",
    "min_p",
    "top_k",
    "repeat_penalty",
    "repeat_last_n",
    "presence_penalty",
    "frequency_penalty",
    "dry_multiplier",
    "seed",
)

PRESETS = {
    "client": {"label": "По умолчанию / клиентский"},
    "balanced": {
        "label": "Сбалансированный (Balanced)",
        "temperature": 0.5,
        "top_p": 0.9,
        "min_p": 0.05,
        "top_k": 40,
        "repeat_penalty": 1.04,
        "repeat_last_n": 64,
    },
    "rag": {
        "label": "Точный RAG",
        "temperature": 0.1,
        "top_p": 0.8,
        "min_p": 0.05,
        "top_k": 20,
        "repeat_penalty": 1.05,
        "repeat_last_n": 64,
    },
    "analytics": {
        "label": "Аналитика",
        "temperature": 0.3,
        "top_p": 0.9,
        "min_p": 0.05,
        "top_k": 40,
        "repeat_penalty": 1.1,
        "repeat_last_n": 64,
    },
    "chat": {
        "label": "Свободный чат",
        "temperature": 0.8,
        "top_p": 0.95,
        "min_p": 0.02,
        "top_k": 40,
        "repeat_penalty": 1.05,
        "repeat_last_n": 64,
    },
}


def builtin_presets() -> dict[str, dict]:
    return {name: dict(values) for name, values in PRESETS.items()}


def preset_values(name: str, custom: dict | None = None, *, customs: dict | None = None) -> dict:
    source = None
    if customs and name in customs and isinstance(customs[name], dict):
        source = dict(customs[name])
    elif name in PRESETS:
        source = dict(PRESETS[name])
    else:
        source = dict(PRESETS["client"])
    source.pop("label", None)
    base = {key: source[key] for key in KEYS if key in source}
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


def apply_sampling(body: dict, defaults: dict | None, *, override: bool = False) -> dict:
    """Подставляет поля пресета.

    По умолчанию клиент важнее. Если ``override=True`` («Приоритет пресета
    агрегатора»), значения пресета принудительно перезаписывают запрос.
    """

    merged = dict(body or {})
    for key in KEYS:
        if defaults and defaults.get(key) not in (None, ""):
            if override or client_value(merged, key) is None:
                merged[key] = defaults[key]
    return merged


def sampling_payload(body: dict) -> dict:
    payload = {}
    for key in KEYS:
        value = client_value(body, key)
        if value is not None:
            payload[key] = value
    return payload


def custom_presets_path(data_dir: Path) -> Path:
    return Path(data_dir) / "sampling_presets.json"


def load_custom_presets(data_dir: Path) -> dict[str, dict]:
    path = custom_presets_path(data_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict] = {}
    for name, values in raw.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(values, dict):
            continue
        cleaned = {key: values[key] for key in KEYS if key in values and values[key] not in (None, "")}
        if cleaned:
            out[name.strip()] = cleaned
    return out


def save_custom_preset(data_dir: Path, name: str, values: dict) -> dict[str, dict]:
    label = str(name or "").strip()
    if not label:
        raise ValueError("Укажите имя пользовательского пресета")
    if label in PRESETS:
        raise ValueError(f"Имя «{label}» занято встроенным пресетом")
    current = load_custom_presets(data_dir)
    cleaned = {key: values[key] for key in KEYS if key in values and values[key] not in (None, "")}
    current[label] = cleaned
    path = custom_presets_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return current


def delete_custom_preset(data_dir: Path, name: str) -> dict[str, dict]:
    label = str(name or "").strip()
    current = load_custom_presets(data_dir)
    current.pop(label, None)
    path = custom_presets_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return current


def list_presets(data_dir: Path | None = None) -> list[dict]:
    rows = [{"id": name, "label": values.get("label") or name, "builtin": True, "values": preset_values(name)} for name, values in PRESETS.items()]
    if data_dir is not None:
        for name, values in load_custom_presets(data_dir).items():
            rows.append({"id": name, "label": name, "builtin": False, "values": dict(values)})
    return rows
