"""Текст из вложения, нарезка и ссылки на файл и страницу.

Эмбеддинги считает роль bge-m3. Здесь только разбор файла и порядок фрагментов.
"""

from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree as ET

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_PDF_STRING = re.compile(r"\((?:\\\)|\\.|[^\\)])*\)")


def extract_text(name: str, data: bytes) -> list[dict]:
    lowered = (name or "").lower()
    if lowered.endswith(".docx"):
        return _docx(data)
    if lowered.endswith(".pdf"):
        return _pdf(data)
    text = data.decode("utf-8", errors="replace")
    return [{"page": 1, "text": text}]


def chunk_document(name: str, pages: list[dict], *, size: int = 700, overlap: int = 80) -> list[dict]:
    chunks: list[dict] = []
    step = max(1, size - overlap)
    for page in pages:
        text = str(page.get("text") or "")
        if not text.strip():
            continue
        start = 0
        while start < len(text):
            piece = text[start : start + size].strip()
            if piece:
                chunks.append({"file": name, "page": page.get("page"), "text": piece, "index": len(chunks)})
            if start + size >= len(text):
                break
            start += step
            if len(chunks) > 5000:
                return chunks
    return chunks


def cosine(left: list[float], right: list[float]) -> float:
    pairs = zip(left, right)
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in pairs:
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / ((left_norm ** 0.5) * (right_norm ** 0.5))


def top_chunks(query: list[float], chunks: list[dict], vectors: list[list[float]], k: int = 4) -> list[dict]:
    scored = []
    for chunk, vector in zip(chunks, vectors):
        row = dict(chunk)
        row["score"] = cosine(query, vector)
        scored.append(row)
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[: max(1, k)]


def apply_rerank(chunks: list[dict], payload: dict) -> list[dict]:
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list) or not results:
        return chunks
    ordered = []
    for item in results:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        if index < 0 or index >= len(chunks):
            continue
        row = dict(chunks[index])
        score = item.get("relevance_score", item.get("score"))
        if score is not None:
            row["score"] = score
        ordered.append(row)
    return ordered or chunks


def citation_block(chunks: list[dict]) -> str:
    lines = []
    for chunk in chunks:
        page = chunk.get("page")
        where = f"{chunk.get('file')}"
        if page:
            where += f", стр. {page}"
        lines.append(f"[{where}] {chunk.get('text') or ''}")
    return "\n\n".join(lines)


def _docx(data: bytes) -> list[dict]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml = archive.read("word/document.xml")
    except (KeyError, zipfile.BadZipFile, OSError):
        return [{"page": 1, "text": ""}]
    root = ET.fromstring(xml)
    pages: list[dict] = []
    current: list[str] = []
    for paragraph in root.iter(_W + "p"):
        line = "".join(node.text or "" for node in paragraph.iter(_W + "t"))
        page_break = any(node.get(_W + "type") == "page" for node in paragraph.iter(_W + "br"))
        if line:
            current.append(line)
        if page_break:
            pages.append({"page": len(pages) + 1, "text": "\n".join(current)})
            current = []
    if current or not pages:
        pages.append({"page": len(pages) + 1, "text": "\n".join(current)})
    return pages


def _pdf(data: bytes) -> list[dict]:
    raw = data.decode("latin-1", errors="ignore")
    pieces = []
    for match in _PDF_STRING.finditer(raw):
        inner = match.group(0)[1:-1]
        inner = inner.replace(r"\(", "(").replace(r"\)", ")").replace(r"\n", "\n").replace(r"\r", "")
        if inner.strip():
            pieces.append(inner)
    return [{"page": 1, "text": "\n".join(pieces)}]
