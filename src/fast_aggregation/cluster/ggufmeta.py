"""Профиль локального GGUF: архитектура, MoE, KV и признак рассуждения."""

from __future__ import annotations

from pathlib import Path

from fast_aggregation.cluster.fit import GGUFParseError, read_gguf_metadata, read_gguf_metadata_bytes


def think_support(template: str) -> dict:
    text = template or ""
    lowered = text.lower()
    controllable = any(token in lowered for token in ("enable_thinking", "<think>", "/no_think", "no_think"))
    reasoning = controllable or "reason" in lowered
    if controllable:
        kind = "управляемый"
    elif reasoning:
        kind = "reasoning"
    else:
        kind = "нет"
    return {"think": kind, "controllable": controllable, "reasoning": reasoning}


def profile_from_meta(meta: dict, *, filename: str = "") -> dict:
    experts = int(meta.get("expert_count") or 0)
    used = int(meta.get("expert_used_count") or 0)
    template = str(meta.get("chat_template") or "")
    think = think_support(template)
    architecture = str(meta.get("architecture") or "")
    kind = "MoE" if experts > 1 else "Dense"
    return {
        "architecture": architecture or "не указана",
        "kind": kind,
        "expert_count": experts,
        "expert_used_count": used,
        "block_count": int(meta.get("block_count") or 0),
        "head_count": int(meta.get("head_count") or 0),
        "head_count_kv": int(meta.get("head_count_kv") or meta.get("head_count") or 0),
        "key_length": int(meta.get("key_length") or 0),
        "value_length": int(meta.get("value_length") or 0),
        "context_length": int(meta.get("context_length") or 0),
        "name": str(meta.get("name") or filename),
        "think": think["think"],
        "think_controllable": think["controllable"],
        "think_reasoning": think["reasoning"],
        "fallback": not bool(meta),
    }


def read_profile(path: str | Path) -> dict:
    file = Path(path)
    try:
        meta = read_gguf_metadata(file) if file.is_file() else {}
    except (OSError, ValueError, GGUFParseError):
        meta = {}
    profile = profile_from_meta(meta, filename=file.name)
    if not meta:
        profile["fallback"] = True
        profile["note"] = "Заголовок GGUF не разобран, оценка идёт по размеру файла"
    return profile


def profile_from_bytes(data: bytes, *, filename: str = "") -> dict:
    try:
        meta = read_gguf_metadata_bytes(data)
    except (ValueError, GGUFParseError):
        meta = {}
    return profile_from_meta(meta, filename=filename)
