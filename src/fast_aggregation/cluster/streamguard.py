"""Завершение пустого или оборванного SSE-потока понятной ошибкой."""

from __future__ import annotations

import json

from fast_aggregation.cluster.autodeploy import empty_generation_error


def sse_error_bytes(message: str) -> bytes:
    payload = json.dumps(
        {"error": {"message": message, "type": "empty_response"}},
        ensure_ascii=False,
    )
    return f"data: {payload}\n\ndata: [DONE]\n\n".encode("utf-8")


def chunk_signals(chunk: bytes) -> tuple[bool, bool]:
    """Возвращает (saw_content, saw_done) по сырому куску SSE/NDJSON."""

    text = chunk.decode("utf-8", errors="ignore")
    saw_done = "[DONE]" in text
    saw_content = False
    for line in text.splitlines():
        trimmed = line.strip()
        if not trimmed:
            continue
        payload = trimmed
        if trimmed.startswith("data:"):
            payload = trimmed[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("error"):
            continue
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0] if isinstance(choices[0], dict) else {}
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            piece = delta.get("content") or message.get("content") or delta.get("reasoning_content")
            if piece:
                saw_content = True
        if data.get("content") or data.get("response"):
            saw_content = True
        timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        if int(timings.get("predicted_n") or data.get("tokens_predicted") or data.get("n_decoded") or 0) > 0:
            saw_content = True
    return saw_content, saw_done


def should_emit_empty_error(
    *,
    got_bytes: int,
    saw_content: bool,
    saw_done: bool,
    status_code: int,
    chat_path: bool,
) -> bool:
    if not chat_path:
        return False
    if status_code >= 400:
        return False
    if saw_content:
        return False
    # Обрыв без единого токена или пустой ответ после закрытия потока.
    return got_bytes == 0 or not saw_done or not saw_content


def empty_stream_message(reason: str = "") -> str:
    return empty_generation_error(reason)
