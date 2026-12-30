"""Текст диагностики без секретов."""

from __future__ import annotations

import re

_SECRET = re.compile(
    r"(?i)((?:authorization:\s*bearer\s+|bearer\s+|\"token\"\s*:\s*\"|\"api_token\"\s*:\s*\"|\"password\"\s*:\s*\"|\"hf_token\"\s*:\s*\"|FASTAGG_TOKEN=|password=|api[_-]?key=))[^\s\"\\]+"
)


def redact(text: str) -> str:
    return _SECRET.sub(lambda match: match.group(1) + "***", text or "")
