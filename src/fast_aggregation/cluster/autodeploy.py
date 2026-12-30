"""Автоподбор режима развёртывания под модель и железо."""

from __future__ import annotations

from pathlib import Path

from fast_aggregation.cluster.ggufmeta import read_profile
from fast_aggregation.cluster.sampling import preset_values

SMALL_MODEL_BYTES = 1 << 30  # 1 ГиБ
# Ниже этого порога — скорее stub/тест, не реальная компактная чат-модель вроде Svod-250M.
MIN_COMPACT_BYTES = 16 << 20  # 16 МиБ
SMALL_CTX = 2048
HEAVY_SYSTEM_CHARS = 800  # ~200 токенов


def model_file_size(path: str | Path, *, size_bytes: int | None = None) -> int:
    if size_bytes is not None:
        return max(0, int(size_bytes))
    file = Path(path)
    try:
        return int(file.stat().st_size) if file.is_file() else 0
    except OSError:
        return 0


def is_compact_model(path: str | Path | None, *, size_bytes: int | None = None) -> bool:
    if not path and size_bytes is None:
        return False
    size = model_file_size(path or "", size_bytes=size_bytes)
    return MIN_COMPACT_BYTES <= size <= SMALL_MODEL_BYTES


def native_context(path: str | Path | None, *, context_length: int | None = None, meta: dict | None = None) -> int:
    if context_length is not None and int(context_length) > 0:
        return int(context_length)
    if meta and int(meta.get("context_length") or 0) > 0:
        return int(meta["context_length"])
    if path:
        try:
            profile = read_profile(path)
        except (OSError, ValueError):
            profile = {}
        native = int(profile.get("context_length") or 0)
        if native > 0:
            return native
    return 0


def is_small_ctx(ctx: int | None) -> bool:
    return bool(ctx) and int(ctx) <= SMALL_CTX


def default_sampling_for_ctx(ctx: int | None) -> dict:
    """Для малого n_ctx — Balanced; иначе пусто (клиентский режим)."""

    if is_small_ctx(ctx):
        return preset_values("balanced")
    return {}


def trim_messages_for_ctx(messages: list, ctx: int | None) -> list:
    """Ужимает тяжёлый system-промпт, если окно контекста маленькое."""

    if not messages:
        return []
    prepared = [dict(item) for item in messages if isinstance(item, dict)]
    if not is_small_ctx(ctx):
        return prepared
    budget = max(120, int(ctx) // 4)
    out: list[dict] = []
    for item in prepared:
        role = str(item.get("role") or "")
        content = item.get("content")
        if role != "system":
            out.append(item)
            continue
        text = content if isinstance(content, str) else ""
        if isinstance(content, list):
            text = " ".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
        if len(text) > HEAVY_SYSTEM_CHARS or len(text) > budget * 4:
            # Тяжёлый system на малом n_ctx съедает больше половины окна — отключаем.
            continue
        out.append(item)
    return out


def empty_generation_error(reason: str = "") -> str:
    base = (
        "Модель вернула пустой ответ или соединение оборвалось "
        "(rpc-server disconnect / n_decoded=0 / поток без токенов)."
    )
    detail = str(reason or "").strip()
    return f"{base} {detail}".strip()


def suggest_deploy(
    path: str | Path,
    *,
    size_bytes: int | None = None,
    context_length: int | None = None,
    architecture: str | None = None,
    available_vram_mb: float = 0,
    max_vram_gb: float | None = None,
    ram_available_mb: float = 0,
) -> dict:
    """Подбирает режим запуска для кнопки «Развернуть автоматически»."""

    file = Path(path)
    size = model_file_size(file, size_bytes=size_bytes)
    meta_architecture = architecture
    native = context_length
    if native is None or meta_architecture is None:
        try:
            profile = read_profile(file) if file.is_file() or size_bytes is not None else {}
        except (OSError, ValueError):
            profile = {}
        if native is None:
            native = int(profile.get("context_length") or 0) or None
        if meta_architecture is None:
            meta_architecture = str(profile.get("architecture") or "")
    native_ctx = int(native or 0)
    vram_cap = float(available_vram_mb or 0)
    if max_vram_gb is not None and float(max_vram_gb) > 0:
        vram_cap = min(vram_cap, float(max_vram_gb) * 1024) if vram_cap else float(max_vram_gb) * 1024
    size_mib = size / (1024 * 1024)

    if size <= SMALL_MODEL_BYTES:
        ctx = native_ctx if native_ctx > 0 else 1024
        return {
            "mode": "local_cpu",
            "use_rpc": False,
            "allow_cpu": True,
            "cache_type": "f16",
            "flash_attn": False,
            "ctx_size": ctx,
            "gpu_layers": "0",
            "placement": "single",
            "sampling_preset": "balanced",
            "sampling": preset_values("balanced"),
            "architecture": meta_architecture or "",
            "size_bytes": size,
            "native_ctx": native_ctx,
            "status": f"Локально на CPU без RPC, контекст {ctx}, пресет Balanced",
        }

    # Средние и крупные: GPU / RPC, контекст в пределах квоты и родного окна.
    weight_mb = max(size_mib, 1.0)
    if vram_cap and vram_cap < weight_mb * 1.15:
        cache = "q4_0"
    elif vram_cap and vram_cap < weight_mb * 1.6:
        cache = "q8_0"
    else:
        cache = "f16"
    # грубая оценка KV: оставляем запас под веса
    free_for_ctx = max(0.0, vram_cap - weight_mb * 1.05) if vram_cap else 0.0
    # ~0.125 МиБ/токен для q8 у типичной 7B; для крупных ещё грубее — режем по ступенькам
    approx_per_token = 0.25 if size_mib > 8000 else 0.125
    guessed = int(free_for_ctx / approx_per_token) if free_for_ctx else (native_ctx or 8192)
    steps = (4096, 8192, 16384, 32768, 65536, 131072)
    ctx = max(steps[0], max(s for s in steps if s <= guessed) if guessed >= steps[0] else steps[0])
    if native_ctx > 0:
        ctx = min(ctx, native_ctx)
    return {
        "mode": "gpu_rpc",
        "use_rpc": True,
        "allow_cpu": False,
        "cache_type": cache,
        "flash_attn": cache in {"q8_0", "q4_0"},
        "ctx_size": ctx,
        "gpu_layers": "all",
        "placement": "auto",
        "sampling_preset": "client",
        "sampling": {},
        "architecture": meta_architecture or "",
        "size_bytes": size,
        "native_ctx": native_ctx,
        "status": f"GPU + RPC, контекст {ctx}, KV {cache}",
    }
