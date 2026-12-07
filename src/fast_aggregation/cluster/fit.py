"""Оценка, влезет ли GGUF в сумму свободной памяти плана.

Читается только заголовок GGUF (ключи метаданных), не тензоры.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from fast_aggregation.errors import PlacementError
from fast_aggregation.models import PlacementPlan

_GGUF_MAGIC = b"GGUF"
_U32 = struct.Struct("<I")
_I32 = struct.Struct("<i")
_U64 = struct.Struct("<Q")
_I64 = struct.Struct("<q")
_F32 = struct.Struct("<f")
_F64 = struct.Struct("<d")
_MAX_STRING = 16 * 1024 * 1024
_MAX_ARRAY = 16_777_216
_MAX_KV = 1_000_000
# Размер фиксированного значения в байтах. BOOL — один байт, не четыре.
_FIXED_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class GGUFParseError(ValueError):
    """Заголовок GGUF повреждён. Это не повод читать файл целиком."""


@dataclass(frozen=True)
class ModelNeed:
    weight_mb: float
    kv_mb: float
    total_mb: float
    note: str


def estimate_need(path: str | None, *, ctx_size: int | None, parallel: int, cache: str = "f16") -> ModelNeed | None:
    if not path:
        return None
    file = Path(path)
    weight_mb = file.stat().st_size / (1024 * 1024)
    meta = read_gguf_metadata(file)
    ctx = ctx_size or 0
    kv_mb = 0.0
    note = "KV-кэш посчитан по заголовку GGUF"
    if ctx > 0 and meta.get("block_count") and meta.get("embedding_length") and meta.get("head_count"):
        n_layers = int(meta["block_count"])
        n_embd = int(meta["embedding_length"])
        n_head = int(meta["head_count"])
        n_kv = int(meta.get("head_count_kv") or n_head)
        key_dim = meta.get("key_length")
        value_dim = meta.get("value_length")
        width = {"f16": 2.0, "q8_0": 1.0, "q4_0": 0.5}.get(cache, 2.0)
        if key_dim or value_dim:
            # Qwen3 и другие: head_dim не равен n_embd / n_head.
            key_dim = int(key_dim or value_dim)
            value_dim = int(value_dim or key_dim)
            per_token = (key_dim + value_dim) * width
        else:
            head_dim = n_embd / n_head if n_head else 0
            per_token = head_dim * width * 2
        slots = max(1, parallel)
        kv_mb = n_layers * ctx * n_kv * per_token * slots / (1024 * 1024)
    elif ctx > 0:
        kv_mb = weight_mb * 0.15
        note = "В заголовке нет числа слоёв, KV оценён как 15% весов"
    else:
        note = "Контекст не задан, в оценку входит только размер файла"
    return ModelNeed(weight_mb=weight_mb, kv_mb=kv_mb, total_mb=weight_mb + kv_mb, note=note)


def kv_bytes_per_token(meta: dict, cache: str = "f16") -> int:
    """Байты KV на один токен. q8_0 примерно вдвое меньше f16, q4_0 — вчетверо."""

    layers = int(meta.get("block_count") or 0)
    heads = int(meta.get("head_count") or 0)
    kv_heads = int(meta.get("head_count_kv") or heads or 0)
    key_dim = int(meta.get("key_length") or 0)
    value_dim = int(meta.get("value_length") or 0)
    if not key_dim and heads and meta.get("embedding_length"):
        key_dim = int(int(meta["embedding_length"]) / heads) if heads else 0
    if not value_dim:
        value_dim = key_dim
    width = {"f16": 2.0, "q8_0": 1.0, "q4_0": 0.5}.get(cache, 2.0)
    if not layers or not kv_heads or not key_dim:
        return 0
    return int(layers * kv_heads * (key_dim + value_dim) * width)


def fit_breakdown(
    *,
    nvidia_free_mb: int,
    reserve_mb: int,
    holds: list[tuple[str, int]],
    usable_mb: float,
    source: str = "nvidia-smi",
) -> str:
    """Откуда взялась цифра «свободно в плане»."""

    if holds:
        reserved = "зарезервировано: " + ", ".join(f"{name} {amount} МиБ" for name, amount in holds)
    else:
        reserved = "под роли дополнительно ничего не зарезервировано"
    return (
        f"Раскладка: по {source} свободно {nvidia_free_mb} МиБ, резерв {reserve_mb} МиБ, {reserved}. "
        f"В плане свободно {usable_mb:.0f} МиБ."
    )


def assert_fits(
    plan: PlacementPlan,
    need: ModelNeed | None,
    credit_mb: float = 0,
    breakdown: str = "",
) -> str | None:
    if need is None:
        return "Размер модели заранее неизвестен (репозиторий Hugging Face). Проверка вместимости пропущена."
    have = sum(device.memory_mb for device in plan.devices) + max(0.0, float(credit_mb or 0))
    if need.total_mb > have:
        extra = f" {breakdown}" if breakdown else ""
        missed = [item for item in plan.warnings if "не вошёл в план" in item]
        if missed:
            extra += " Пропущены: " + "; ".join(missed)
        raise PlacementError(
            f"Нужно около {need.total_mb:.0f} МиБ (веса {need.weight_mb:.0f} + KV {need.kv_mb:.0f}), "
            f"в плане свободно {have:.0f} МиБ.{extra} Уменьшите контекст, возьмите квантование плотнее "
            "или добавьте устройство."
        )
    return need.note


def read_gguf_metadata(path: Path) -> dict[str, int | str]:
    """Читает только пары ключ-значение. Тело тензоров не трогает."""

    with path.open("rb") as handle:
        magic = handle.read(4)
        if len(magic) < 4 or magic != _GGUF_MAGIC:
            return {}
        prefix = handle.read(4 + 8 + 8)
        # Короткий файл «GGUF» в тестах и заглушках — не повреждённый заголовок.
        if len(prefix) < 20:
            return {}
        _version = _U32.unpack(prefix[:4])[0]
        _tensors = _U64.unpack(prefix[4:12])[0]
        kv_count = _U64.unpack(prefix[12:20])[0]
        if kv_count > _MAX_KV:
            raise GGUFParseError(f"в заголовке GGUF {kv_count} ключей, это похоже на повреждение")
        found: dict[str, int | str] = {}
        for _ in range(kv_count):
            key = _read_string(handle)
            vtype = _read_struct(handle, _U32)
            value = _read_value(handle, vtype)
            short = _interesting(key)
            if short and isinstance(value, (int, str)):
                found[short] = value
        return found


def _interesting(key: str) -> str | None:
    if key.endswith(".block_count"):
        return "block_count"
    if key.endswith(".embedding_length"):
        return "embedding_length"
    if key.endswith(".attention.head_count_kv"):
        return "head_count_kv"
    if key.endswith(".attention.head_count"):
        return "head_count"
    if key.endswith(".attention.key_length"):
        return "key_length"
    if key.endswith(".attention.value_length"):
        return "value_length"
    if key.endswith(".context_length"):
        return "context_length"
    if key.endswith(".expert_count") or key.endswith(".expert_used_count"):
        return "expert_count"
    return None


def _read_exact(handle, size: int) -> bytes:
    if size < 0:
        raise GGUFParseError("отрицательная длина в заголовке GGUF")
    blob = handle.read(size)
    if len(blob) != size:
        raise GGUFParseError("заголовок GGUF оборван")
    return blob


def _read_struct(handle, fmt: struct.Struct) -> int:
    return int(fmt.unpack(_read_exact(handle, fmt.size))[0])


def _read_string(handle) -> str:
    length = _read_struct(handle, _U64)
    if length > _MAX_STRING:
        raise GGUFParseError(f"строка GGUF длиннее 16 МиБ ({length} байт), заголовок повреждён")
    return _read_exact(handle, length).decode("utf-8", "replace")


def _skip(handle, size: int) -> None:
    if size < 0:
        raise GGUFParseError("отрицательный размер значения GGUF")
    if size == 0:
        return
    handle.seek(size, 1)


def _read_value(handle, vtype: int) -> object:
    if vtype == 8:
        return _read_string(handle)
    if vtype == 7:
        return _read_exact(handle, 1)[0] != 0
    if vtype == 4:
        return _read_struct(handle, _U32)
    if vtype == 5:
        return _read_struct(handle, _I32)
    if vtype == 10:
        return _read_struct(handle, _U64)
    if vtype == 11:
        return _read_struct(handle, _I64)
    if vtype in {0, 2}:
        width = _FIXED_SIZE[vtype]
        return int.from_bytes(_read_exact(handle, width), "little", signed=False)
    if vtype in {1, 3}:
        width = _FIXED_SIZE[vtype]
        return int.from_bytes(_read_exact(handle, width), "little", signed=True)
    if vtype == 6:
        return _F32.unpack(_read_exact(handle, 4))[0]
    if vtype == 12:
        return _F64.unpack(_read_exact(handle, 8))[0]
    if vtype == 9:
        elem_type = _read_struct(handle, _U32)
        count = _read_struct(handle, _U64)
        if count > _MAX_ARRAY:
            raise GGUFParseError(f"массив GGUF из {count} элементов слишком большой, заголовок повреждён")
        width = _FIXED_SIZE.get(elem_type)
        if width is not None:
            _skip(handle, width * count)
            return None
        for _ in range(count):
            _read_value(handle, elem_type)
        return None
    raise GGUFParseError(f"неизвестный тип GGUF {vtype}")
