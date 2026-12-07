"""Докачка файла с HTTP Range. Уже скачанный кусок лежит в .part."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from fast_aggregation.errors import FastAggError


def download_resume(
    url: str,
    dest: Path,
    *,
    timeout: float = 60,
    chunk: int = 1024 * 1024,
    on_progress: Callable[[int, int], None] | None = None,
    opener=None,
    headers: dict[str, str] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(dest) + ".part")
    have = part.stat().st_size if part.is_file() else 0
    headers = dict(headers or {})
    if have:
        headers["Range"] = f"bytes={have}-"
    request = opener or httpx.stream
    try:
        with request("GET", url, headers=headers, timeout=timeout, follow_redirects=True, trust_env=False) as response:
            code = response.status_code
            if code == 200 and have:
                part.write_bytes(b"")
                have = 0
            if code not in {200, 206}:
                raise FastAggError(f"Скачивание {dest.name} ответило {code}")
            total = _total_size(response.headers, have, code)
            mode = "ab" if code == 206 and have else "wb"
            written = have if mode == "ab" else 0
            if on_progress is not None:
                on_progress(written, total)
            if cancelled is not None and cancelled():
                raise FastAggError("Скачивание отменено")
            with part.open(mode) as handle:
                for block in response.iter_bytes(chunk):
                    if cancelled is not None and cancelled():
                        raise FastAggError("Скачивание отменено")
                    if not block:
                        continue
                    handle.write(block)
                    written += len(block)
                    if on_progress is not None:
                        on_progress(written, total)
    except FastAggError:
        raise
    except Exception as exc:
        raise FastAggError(f"Скачивание {dest.name} прервалось, файл .part сохранён: {exc}") from exc
    part.replace(dest)
    return dest


def _total_size(headers, have: int, code: int) -> int:
    if code == 206:
        raw = headers.get("content-range") or ""
        if "/" in raw:
            tail = raw.rsplit("/", 1)[-1]
            if tail.isdigit():
                return int(tail)
    length = headers.get("content-length")
    if length and str(length).isdigit():
        return have + int(length) if code == 206 else int(length)
    return 0
