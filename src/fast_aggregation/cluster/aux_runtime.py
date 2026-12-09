"""Контекст и устройство вспомогательной роли: аргументы llama-server и хватает ли VRAM рядом с LLM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

AUX_CTX_FALLBACK = 2048
AUX_CTX_CAP = 8192
AUX_BATCH_CAP = 512
AUX_VRAM_MARGIN_MB = 256

_STRIP = {"-c", "--ctx-size", "-b", "--batch-size", "-ub", "--ubatch-size", "-ngl", "--n-gpu-layers"}


def context_from_metadata(meta: dict) -> int | None:
    value = meta.get("context_length")
    if isinstance(value, int) and value > 0:
        return value
    return None


def aux_context(meta: dict | None, *, fallback: int = AUX_CTX_FALLBACK, cap: int = AUX_CTX_CAP) -> int:
    """Контекст из GGUF, не больше потолка. Без метаданных — запасной размер."""

    raw = context_from_metadata(meta or {})
    if raw is None:
        return fallback
    return max(1, min(int(raw), cap))


def context_of_file(path: str | None) -> int:
    if not path:
        return AUX_CTX_FALLBACK
    file = Path(path)
    if not file.is_file():
        return AUX_CTX_FALLBACK
    try:
        from fast_aggregation.cluster.fit import read_gguf_metadata

        return aux_context(read_gguf_metadata(file))
    except (OSError, ValueError):
        return AUX_CTX_FALLBACK


def aux_batch(ctx: int) -> int:
    """Физический батч меньше контекста: -b 8192 на слабом CPU останавливает роль."""

    return max(1, min(int(ctx or 1), AUX_BATCH_CAP))


def aux_server_args(base: list[str], ctx: int, ngl: int) -> list[str]:
    """-c равен контексту. -b и -ub не больше 512. -ngl 99 на GPU и 0 на CPU."""

    cleaned: list[str] = []
    skip = False
    for token in base:
        if skip:
            skip = False
            continue
        if token in _STRIP:
            skip = True
            continue
        if any(token.startswith(flag + "=") for flag in _STRIP):
            continue
        cleaned.append(token)
    batch = aux_batch(ctx)
    cleaned.extend(["-c", str(ctx), "-b", str(batch), "-ub", str(batch), "-ngl", str(ngl)])
    return cleaned


def measure_aux(path: str | None, ctx: int) -> tuple[float, float, float]:
    """Веса, KV на этот контекст и активации ubatch."""

    if not path or not Path(path).is_file():
        return 1400.0, 0.0, scratch_mb({}, ctx)
    weight = Path(path).stat().st_size / (1024 * 1024)
    try:
        from fast_aggregation.cluster.fit import kv_bytes_per_token, read_gguf_metadata

        meta = read_gguf_metadata(Path(path))
    except (OSError, ValueError):
        meta = {}
    per_token = kv_bytes_per_token(meta) if meta else 0
    kv = per_token * ctx / (1024 * 1024) if per_token else weight * 0.15
    return weight, kv, scratch_mb(meta, ctx)


def scratch_mb(meta: dict | None, ctx: int) -> float:
    """Оценка активаций физического батча. Без ширины модели — небольшая доля контекста."""

    hidden = int((meta or {}).get("embedding_length") or 0)
    if hidden <= 0:
        return ctx / 64
    return ctx * hidden * 2 * 8 / (1024 * 1024)


@dataclass(frozen=True)
class AuxPlacement:
    device: str
    ngl: int
    ctx: int
    need_mb: int
    reason: str


def choose_aux_placement(
    *,
    ctx: int,
    weight_mb: float,
    kv_mb: float,
    scratch: float,
    nvidia_free_mb: int,
    reserve_mb: int,
    other_roles_mb: int,
) -> AuxPlacement:
    """GPU только если оценка влезает в свободную VRAM, не занимая резерв LLM."""

    margin = AUX_VRAM_MARGIN_MB
    full = int(weight_mb + kv_mb + scratch + margin)
    usable = int(nvidia_free_mb) - int(reserve_mb) - int(other_roles_mb)
    if full > 0 and usable >= full:
        return AuxPlacement(
            "gpu",
            99,
            ctx,
            full,
            (
                f"VRAM хватает рядом с LLM: по nvidia-smi свободно {nvidia_free_mb} МиБ, "
                f"резерв {reserve_mb}, другие роли {other_roles_mb}, оценке нужно {full} с запасом {margin}"
            ),
        )
    room = usable - margin - int(kv_mb) - int(scratch)
    if weight_mb > 0 and room >= weight_mb * 0.25:
        ngl = max(1, min(98, int(99 * room / weight_mb)))
        partial = int(weight_mb * ngl / 99 + kv_mb + scratch + margin)
        if partial <= usable:
            return AuxPlacement(
                "gpu",
                ngl,
                ctx,
                partial,
                (
                    f"полный -ngl 99 не влезает ({full} МиБ при свободных {usable}), "
                    f"берём -ngl {ngl}, чтобы не вытеснить LLM"
                ),
            )
    cpu_need = int(weight_mb + kv_mb + scratch + 128)
    return AuxPlacement(
        "cpu",
        0,
        ctx,
        max(cpu_need, 1),
        (
            f"на GPU рядом с LLM не влезает: свободно {nvidia_free_mb} МиБ, резерв {reserve_mb}, "
            f"другие роли {other_roles_mb}, нужно {full}. Остаётся CPU -ngl 0"
        ),
    )


def apply_placement(spec: dict, placement: AuxPlacement) -> dict:
    base = [str(item) for item in (spec.get("argv") or [])]
    spec["argv"] = aux_server_args(base, placement.ctx, placement.ngl)
    spec["n_ctx"] = placement.ctx
    spec["n_batch"] = aux_batch(placement.ctx)
    spec["n_ubatch"] = aux_batch(placement.ctx)
    spec["device"] = placement.device
    spec["placement"] = "cuda" if placement.device == "gpu" else "cpu"
    spec["placement_reason"] = placement.reason
    spec["need_mb"] = placement.need_mb
    return spec
