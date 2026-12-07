"""Русский и английский каталоги интерфейса и сообщений сервера.

Ключ — русский текст, как его видит человек. Английский лежит рядом.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_PAIRS_PATH = Path(__file__).with_name("i18n_pairs.json")
_CACHE: dict[str, str] | None = None


def pairs() -> dict[str, str]:
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(_PAIRS_PATH.read_text(encoding="utf-8"))
    return _CACHE


def catalogs() -> dict[str, dict[str, str]]:
    data = pairs()
    return {"ru": {key: key for key in data}, "en": dict(data)}


def english_for(text: str) -> str:
    return str(pairs().get(text) or text)


def localize(value, lang: str = "ru"):
    if not str(lang).lower().startswith("en"):
        return value
    return _walk(value, pairs())


def _walk(value, pairs: dict):
    if isinstance(value, str):
        return pairs.get(value, value)
    if isinstance(value, list):
        return [_walk(item, pairs) for item in value]
    if isinstance(value, dict):
        return {key: _walk(item, pairs) for key, item in value.items()}
    return value


def is_user_phrase(text: str) -> bool:
    if any(char in text for char in "{}`$<>;"):
        return False
    if "function" in text or "const " in text or "return " in text:
        return False
    if len(text.strip()) < 2:
        return False
    return bool(re.search(r"[А-Яа-яЁё]", text))


def ui_phrases(html: str) -> set[str]:
    page = re.sub(r"<script[\s\S]*?</script>", "", html)
    found = set(re.findall(r">([^<]*[А-Яа-яЁё][^<]*)<", page))
    found.update(re.findall(r'placeholder="([^"]*[А-Яа-яЁё][^"]*)"', page))
    script = html[html.find("<script>") :]
    for match in re.finditer(r'["\']([^"\']*[А-Яа-яЁё][^"\']*)["\']', script):
        found.add(match.group(1))
    return {item.strip() for item in found if item.strip() and is_user_phrase(item.strip())}


def error_phrases(root: Path) -> set[str]:
    found: set[str] = set()
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for pattern in (
            r'FastAggError\(\s*"([^"]*[А-Яа-яЁё][^"]*)"',
            r'detail="([^"]*[А-Яа-яЁё][^"]*)"',
        ):
            for match in re.finditer(pattern, text):
                phrase = match.group(1)
                if is_user_phrase(phrase):
                    found.add(phrase)
    return found
