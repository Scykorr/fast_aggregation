"""Жёсткая квота VRAM: локальная на узле, координаторская и эффективный бюджет."""

from __future__ import annotations


def normalize_cap_mb(value) -> int | None:
    """0 / пусто / отрицательное = без квоты."""

    if value is None or value == "":
        return None
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def gb_to_mb(value) -> int | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return int(round(number * 1024))


def mb_to_gb(value: int | None) -> float | None:
    cap = normalize_cap_mb(value)
    if cap is None:
        return None
    return round(cap / 1024, 2)


def effective_vram_mb(
    available_mb: int | float,
    *,
    local_cap_mb: int | None = None,
    coordinator_cap_mb: int | None = None,
) -> int:
    """min(локальная квота, квота координатора, доступная VRAM). 0/None = без ограничения."""

    value = max(0, int(available_mb or 0))
    for cap in (normalize_cap_mb(local_cap_mb), normalize_cap_mb(coordinator_cap_mb)):
        if cap is not None:
            value = min(value, cap)
    return value


def rpc_mem_mb(
    available_mb: int | float,
    *,
    local_cap_mb: int | None = None,
    coordinator_cap_mb: int | None = None,
) -> int | None:
    """Значение ``--mem`` для rpc-server. Без квот флаг не передаём."""

    local = normalize_cap_mb(local_cap_mb)
    coordinator = normalize_cap_mb(coordinator_cap_mb)
    if local is None and coordinator is None:
        return None
    return effective_vram_mb(available_mb, local_cap_mb=local, coordinator_cap_mb=coordinator)


def quota_label(*, total_mb: int | None, effective_mb: int | None, local_cap_mb: int | None, coordinator_cap_mb: int | None) -> str:
    """Подпись в карточке: «квота 25 ГБ из 96 ГБ»."""

    local = normalize_cap_mb(local_cap_mb)
    coordinator = normalize_cap_mb(coordinator_cap_mb)
    if local is None and coordinator is None:
        return ""
    total = int(total_mb or 0)
    effective = int(effective_mb if effective_mb is not None else 0)
    if total > 0 and effective > 0:
        return f"квота {mb_to_gb(effective):g} ГБ из {mb_to_gb(total):g} ГБ"
    if effective > 0:
        return f"квота {mb_to_gb(effective):g} ГБ"
    caps = []
    if local is not None:
        caps.append(f"локально {mb_to_gb(local):g} ГБ")
    if coordinator is not None:
        caps.append(f"координатор {mb_to_gb(coordinator):g} ГБ")
    return "квота: " + ", ".join(caps)
