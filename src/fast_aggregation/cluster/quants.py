"""Какой квант из найденных файлов влезает в память кластера."""

from __future__ import annotations

import re

from fast_aggregation.cluster.bench import quant_from_name
from fast_aggregation.cluster.catalog import kv_mib

_FAMILY = re.compile(r"(?i)(?:[.\-_]?q\d[\w.]*)|(?:[.\-_]f16)|(?:[.\-_]bf16)")
_PARAMS = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*b")
_BUCKET = {"Q4_K_M": "Q4", "Q4_K_S": "Q4", "Q5_K_M": "Q5", "Q8_0": "Q8"}
_RANK = {"Q4": 1, "Q5": 2, "Q8": 3}
_SHAPE = {
    7: (32, 4096, 32, 8),
    13: (40, 5120, 40, 40),
    32: (64, 5120, 40, 8),
    70: (80, 8192, 64, 8),
}


def family_of(name: str) -> str:
    stem = (name or "").rsplit("/", 1)[-1]
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    cleaned = _FAMILY.sub("", stem).strip(".-_ ")
    return cleaned or stem


def quant_bucket(name: str) -> str:
    token = quant_from_name(name)
    return _BUCKET.get(token, "")


def suggest_quants(files: list[dict], usable_mib: int, *, ctx: int = 4096, cache: str = "f16") -> list[dict]:
    """По каждому семейству — самый точный квант Q4/Q5/Q8, который влезает, и оценка контекста."""

    kind = (cache or "f16").strip().lower()
    if kind not in {"f16", "q8_0", "q4_0"}:
        kind = "f16"
    groups: dict[str, list[dict]] = {}
    for item in files:
        name = str(item.get("name") or "")
        bucket = quant_bucket(name)
        if not bucket:
            continue
        groups.setdefault(family_of(name), []).append(
            {"name": name, "bucket": bucket, "size_mib": float(item.get("size_mib") or 0)}
        )
    advice = []
    for family, rows in groups.items():
        options = []
        for row in rows:
            shape = _shape_for(row["name"])
            weight = row["size_mib"]
            fits = usable_mib >= weight + 512
            max_ctx = _max_ctx(shape, usable_mib - weight, cache=kind) if fits else 0
            options.append({**row, "fits": fits, "max_context": max_ctx})
        fitting = [row for row in options if row["fits"]]
        best = max(fitting, key=lambda row: _RANK[row["bucket"]]) if fitting else None
        advice.append(
            {
                "family": family,
                "best": best["name"] if best else "",
                "bucket": best["bucket"] if best else "",
                "max_context": best["max_context"] if best else 0,
                "options": [
                    {"name": row["name"], "bucket": row["bucket"], "fits": row["fits"], "max_context": row["max_context"]}
                    for row in options
                ],
            }
        )
    advice.sort(key=lambda item: item["family"])
    return advice


def _shape_for(name: str) -> tuple[int, int, int, int]:
    match = _PARAMS.search(name or "")
    if match is None:
        return _SHAPE[7]
    params = float(match.group(1))
    nearest = min(_SHAPE, key=lambda key: abs(key - params))
    return _SHAPE[nearest]


def _max_ctx(shape: tuple[int, int, int, int], room_mib: float, cache: str = "f16") -> int:
    if room_mib <= 0:
        return 0
    layers, embd, heads, kv_heads = shape
    low, high = 0, 1024 * 1024
    best = 0
    while low <= high:
        mid = (low + high) // 2
        if kv_mib(layers, embd, heads, kv_heads, mid, 1, cache=cache) <= room_mib:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    return best
