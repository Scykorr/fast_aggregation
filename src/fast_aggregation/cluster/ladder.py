"""Честная деградация запуска: KV, контекст, затем часть слоёв в ОЗУ.

Ниже минимума клиента, MoE на CPU и другая модель сами не включаются.
"""

from __future__ import annotations

DEFAULT_MIN_CTX = 4096
KV_ORDER = ("f16", "q8_0", "q4_0")
AUTO_KV = ("f16", "q8_0")
KV_FACTOR = {"f16": 1.0, "q8_0": 0.5, "q4_0": 0.25}


def _need(weight_mb: float, kv_f16_mb: float, cache: str, ctx: int, base_ctx: int, cpu_layers: bool) -> float:
    scale = (ctx / base_ctx) if base_ctx else 1.0
    need = float(weight_mb) + float(kv_f16_mb) * KV_FACTOR.get(cache, 1.0) * scale
    if cpu_layers:
        need -= float(weight_mb) * 0.45
    return max(0.0, need)


def walk_ladder(
    *,
    weight_mb: float,
    kv_f16_mb: float,
    base_ctx: int,
    ctx: int,
    cache: str,
    free_mb: float,
    min_ctx: int = DEFAULT_MIN_CTX,
    cpu_layers: bool = False,
    ram_mb: float = 0,
) -> dict:
    """Подбирает форму, которая влезает. steps — уже сделанные автоматические ступени."""

    cache = cache if cache in KV_ORDER else "f16"
    floor = max(256, int(min_ctx or DEFAULT_MIN_CTX))
    ctx = max(floor, int(ctx or floor))
    base = max(1, int(base_ctx or ctx))
    steps: list[dict] = []

    def fits(cache_name: str, context: int, cpu: bool) -> bool:
        if cpu and ram_mb < weight_mb * 0.5:
            return False
        return _need(weight_mb, kv_f16_mb, cache_name, context, base, cpu) <= float(free_mb)

    if fits(cache, ctx, cpu_layers):
        return {"cache_type": cache, "ctx_size": ctx, "cpu_layers": cpu_layers, "steps": [], "confirm": None, "fits": True}

    if cache in AUTO_KV:
        index = AUTO_KV.index(cache)
        while index + 1 < len(AUTO_KV):
            index += 1
            cache = AUTO_KV[index]
            reason = f"Не хватает видеопамяти, KV переключён на {cache}"
            steps.append({"kind": "kv", "cache_type": cache, "ctx_size": ctx, "reason": reason})
            if fits(cache, ctx, cpu_layers):
                return {"cache_type": cache, "ctx_size": ctx, "cpu_layers": cpu_layers, "steps": steps, "confirm": None, "fits": True}

    while ctx > floor:
        nxt = max(floor, ctx // 2)
        nxt = nxt - (nxt % 256) if nxt >= floor + 256 else floor
        if nxt >= ctx:
            break
        ctx = nxt
        reason = f"Не хватает видеопамяти, контекст снижен до {ctx}"
        steps.append({"kind": "ctx", "cache_type": cache, "ctx_size": ctx, "reason": reason})
        if fits(cache, ctx, cpu_layers):
            reason = steps[-1]["reason"] if steps else ""
            return {"cache_type": cache, "ctx_size": ctx, "cpu_layers": cpu_layers, "steps": steps, "confirm": None, "fits": True, "reason": reason}

    if not cpu_layers:
        cpu_layers = True
        reason = "Часть слоёв уходит в оперативную память, видеокарта не вмещает модель целиком"
        steps.append({"kind": "cpu", "cache_type": cache, "ctx_size": ctx, "reason": reason})
        if fits(cache, ctx, True):
            return {"cache_type": cache, "ctx_size": ctx, "cpu_layers": True, "steps": steps, "confirm": None, "fits": True}

    proposed = "q4_0" if cache != "q4_0" else cache
    if cache != "q4_0":
        reason = (
            "Дальше только KV q4_0, контекст ниже минимума клиента, эксперты MoE на CPU или другая модель. "
            "Нужно подтверждение."
        )
    else:
        reason = (
            "Дальше только контекст ниже минимума клиента, эксперты MoE на CPU или другая модель. "
            "Нужно подтверждение."
        )
    confirm = {
        "kind": "confirm",
        "cache_type": proposed,
        "ctx_size": ctx,
        "reason": reason,
    }
    return {
        "cache_type": cache,
        "ctx_size": ctx,
        "cpu_layers": cpu_layers,
        "steps": steps,
        "confirm": confirm,
        "fits": False,
    }


def choose_parallel(free_mb: int, ctx: int, waiting: int = 0, min_ctx: int = DEFAULT_MIN_CTX) -> dict:
    """Один слот на запрошенный контекст.

    У llama-server --ctx-size общий на все --parallel слоты. Второй слот при 8192
    оставляет запросу 4096, поэтому слот добавляется только если каждому достаётся
    не меньше запрошенного контекста.
    """

    requested = max(256, int(ctx or min_ctx or DEFAULT_MIN_CTX))
    floor = max(requested, int(min_ctx or DEFAULT_MIN_CTX))
    total = max(floor, requested)
    room = int(free_mb or 0)
    slots = 1
    if room >= 12000:
        slots = 2
    if room >= 24000:
        slots = 4
    while slots > 1 and total / slots < floor:
        slots -= 1
    if waiting > 2 and slots > 1:
        slots -= 1
    detail = f"{slots} слот, контекст {total} не ниже минимума клиента {floor}"
    return {"parallel": slots, "ctx": total, "detail": detail}
