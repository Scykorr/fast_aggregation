"""Ключи OpenAI-совместимого API. Секрет показывается один раз, на диске только хеш."""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timezone


def new_key(name: str) -> tuple[str, dict]:
    raw = "fa-" + secrets.token_urlsafe(24)
    record = {
        "id": secrets.token_hex(4),
        "name": (name or "").strip() or "ключ",
        "prefix": raw[:7],
        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return raw, record


def match_key(records: list[dict], presented: str) -> dict | None:
    if not presented:
        return None
    digest = hashlib.sha256(presented.encode("utf-8")).hexdigest()
    for record in records:
        if isinstance(record, dict) and record.get("sha256") == digest:
            return record
    return None


def public_key(record: dict) -> dict:
    return {"id": record.get("id"), "name": record.get("name"), "prefix": record.get("prefix"), "created": record.get("created")}
