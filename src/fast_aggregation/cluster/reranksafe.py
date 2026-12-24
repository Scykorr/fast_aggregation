"""Безопасный реранк: подбатчи, обрезка длинных документов, исходные индексы."""

from __future__ import annotations

from collections.abc import Callable


def estimate_tokens(text: str) -> int:
    return max(1, len(text or "") // 4)


def clip_document(query: str, document: str, limit: int) -> str:
    room = max(32, int(limit or 512) - estimate_tokens(query) - 8)
    budget = room * 4
    text = document or ""
    if len(text) <= budget:
        return text
    return text[:budget]


def batches(documents: list[str], size: int) -> list[list[int]]:
    width = max(1, int(size or 1))
    indexes = list(range(len(documents)))
    return [indexes[start : start + width] for start in range(0, len(indexes), width)]


def merge_scores(rows: list[dict], top_n) -> dict:
    ordered = sorted(rows, key=lambda item: float(item.get("relevance_score") or 0), reverse=True)
    if top_n:
        ordered = ordered[: max(0, int(top_n))]
    return {"results": ordered}


def rerank_safely(
    query: str,
    documents: list[str],
    top_n,
    call: Callable[[str, list[str]], dict],
    *,
    batch_size: int = 8,
    token_limit: int = 512,
) -> dict:
    docs = [str(item) for item in documents]
    scored: list[dict] = []

    def run(indexes: list[int], limit: int) -> None:
        clipped = [clip_document(query, docs[index], limit) for index in indexes]
        try:
            payload = call(query, clipped)
        except Exception:
            if len(indexes) > 1:
                mid = max(1, len(indexes) // 2)
                run(indexes[:mid], limit)
                run(indexes[mid:], limit)
                return
            if limit > 128:
                run(indexes, max(128, limit // 2))
                return
            raise
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            results = []
        for offset, item in enumerate(results):
            if not isinstance(item, dict):
                continue
            local = item.get("index")
            source = indexes[int(local)] if isinstance(local, int) and 0 <= int(local) < len(indexes) else indexes[min(offset, len(indexes) - 1)]
            scored.append(
                {
                    "index": source,
                    "relevance_score": item.get("relevance_score", item.get("score")),
                    "document": docs[source],
                }
            )

    for group in batches(docs, batch_size):
        run(group, token_limit)
    # Один документ мог вернуться дважды после дробления — оставляем лучший скор.
    best: dict[int, dict] = {}
    for row in scored:
        current = best.get(int(row["index"]))
        if current is None or float(row.get("relevance_score") or 0) > float(current.get("relevance_score") or 0):
            best[int(row["index"])] = row
    return merge_scores(list(best.values()), top_n)
