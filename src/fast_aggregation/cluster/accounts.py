"""Учётные записи дашборда. Пароли хранятся как PBKDF2, не открытым текстом."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from pathlib import Path


def hash_password(password: str, salt: str | None = None) -> dict:
    used = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), used.encode("utf-8"), 120_000)
    return {"salt": used, "hash": digest.hex()}


def verify_password(password: str, record: dict) -> bool:
    digest = hash_password(password, str(record.get("salt") or ""))
    return hmac.compare_digest(digest["hash"], str(record.get("hash") or ""))


def default_accounts() -> list[dict]:
    return [
        {
            "name": "admin",
            "role": "admin",
            "disabled": False,
            "must_change": True,
            **hash_password("admin"),
        }
    ]


def load_accounts(path: Path) -> list[dict]:
    if not path.is_file():
        rows = default_accounts()
        save_accounts(path, rows)
        return rows
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = []
    return data if isinstance(data, list) and data else default_accounts()


def save_accounts(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def public_account(row: dict) -> dict:
    return {"name": row.get("name"), "role": row.get("role"), "disabled": bool(row.get("disabled")), "must_change": bool(row.get("must_change"))}


def authenticate(rows: list[dict], name: str, password: str) -> dict | None:
    for row in rows:
        if row.get("name") != name or row.get("disabled"):
            continue
        if verify_password(password, row):
            return public_account(row)
    return None


def upsert_user(rows: list[dict], name: str, *, password: str = "", role: str = "", disabled: bool | None = None) -> list[dict]:
    found = next((row for row in rows if row.get("name") == name), None)
    if found is None:
        if not password:
            password = "user"
        rows.append({"name": name, "role": role or "user", "disabled": bool(disabled), "must_change": False, **hash_password(password)})
        return rows
    if password:
        found.update(hash_password(password))
        found["must_change"] = False
    if role:
        found["role"] = role
    if disabled is not None:
        found["disabled"] = bool(disabled)
    return rows


def delete_user(rows: list[dict], name: str) -> list[dict]:
    admins = [row for row in rows if row.get("role") == "admin" and not row.get("disabled") and row.get("name") != name]
    if not admins and any(row.get("name") == name and row.get("role") == "admin" for row in rows):
        raise ValueError("Нельзя удалить последнего администратора")
    return [row for row in rows if row.get("name") != name]


def reset_admin(path: Path, password: str = "admin") -> None:
    rows = [row for row in load_accounts(path) if row.get("name") != "admin"]
    rows.insert(0, {"name": "admin", "role": "admin", "disabled": False, "must_change": password == "admin", **hash_password(password)})
    save_accounts(path, rows)
