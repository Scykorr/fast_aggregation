"""Оценка, влезет ли GGUF в сумму свободной памяти плана.

Читается заголовок GGUF: ключи и описание тензоров, не сами веса.
"""

from __future__ import annotations

import re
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


# block, bytes на блок. Как в ggml: размер = type_size * ne[0] / block * остальные оси.
_GGML_TYPE = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    9: (32, 36),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 88),
    23: (256, 136),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    29: (256, 56),
    30: (1, 2),
}
_EXPERT_TENSOR = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down)_exps\.weight$")
EXPERT_RAM_MARGIN_MB = 2048


def tensor_nbytes(dims: list[int], ggml_type: int) -> int | None:
    traits = _GGML_TYPE.get(int(ggml_type))
    if not traits or not dims:
        return None
    block, type_size = traits
    row = int(dims[0])
    if row <= 0:
        return None
    blocks = (row + block - 1) // block
    rest = 1
    for dim in dims[1:]:
        rest *= int(dim)
    return blocks * type_size * rest


def read_expert_layers(path: Path) -> dict[int, float]:
    """Мегабайты экспертных тензоров по номеру слоя. Тело файла не читается."""

    try:
        handle = path.open("rb")
    except OSError:
        return {}
    with handle:
        if handle.read(4) != _GGUF_MAGIC:
            return {}
        prefix = handle.read(20)
        if len(prefix) < 20:
            return {}
        tensor_count = _U64.unpack(prefix[4:12])[0]
        kv_count = _U64.unpack(prefix[12:20])[0]
        if kv_count > _MAX_KV or tensor_count > _MAX_KV:
            return {}
        try:
            for _ in range(kv_count):
                _read_string(handle)
                _read_value(handle, _read_struct(handle, _U32))
            layers: dict[int, float] = {}
            for _ in range(tensor_count):
                name = _read_string(handle)
                n_dims = _read_struct(handle, _U32)
                if n_dims > 8:
                    return layers
                dims = [_read_struct(handle, _U64) for _ in range(n_dims)]
                ggml_type = _read_struct(handle, _U32)
                _read_struct(handle, _U64)
                match = _EXPERT_TENSOR.match(name)
                if not match:
                    continue
                size = tensor_nbytes(dims, ggml_type)
                if not size:
                    continue
                layer = int(match.group(1))
                layers[layer] = layers.get(layer, 0.0) + size / (1024 * 1024)
        except (GGUFParseError, OSError, struct.error, ValueError):
            return {}
        return layers


def expert_offload_pattern(layers: list[int], all_layers: list[int]) -> str:
    """Полный диапазон — короткое выражение. Иначе только нужные номера слоёв."""

    chosen = [int(layer) for layer in layers]
    if not chosen:
        return ""
    whole = [int(layer) for layer in all_layers]
    if sorted(chosen) == sorted(whole):
        return r"blk\.[0-9]+\.ffn_(gate|up|down)_exps\.weight"
    body = "|".join(str(layer) for layer in chosen)
    return rf"blk\.({body})\.ffn_(gate|up|down)_exps\.weight"


def plan_expert_offload(
    layers: dict[int, float],
    *,
    weight_mb: float,
    kv_mb: float,
    have_vram_mb: float,
    ram_free_mb: float,
) -> dict:
    """Снимает с GPU только хвост слоёв, которого хватает, чтобы модель влезла.

    Эксперты считаются по свободной ОЗУ координатора с запасом.
    """

    ordered = sorted(int(layer) for layer in layers)
    expert_total = sum(float(layers[layer]) for layer in ordered)
    base = max(0.0, float(weight_mb) - expert_total)
    chosen: tuple[list[int], float, float] | None = None
    for count in range(len(ordered) + 1):
        off = ordered[-count:] if count else []
        off_mb = sum(float(layers[layer]) for layer in off)
        vram = base + (expert_total - off_mb) + float(kv_mb)
        if vram <= float(have_vram_mb) + 1e-6:
            chosen = (off, off_mb, vram)
            break
    if chosen is None:
        return {"fits": False, "error": "", "off_layers": ordered, "ram_mb": expert_total, "vram_mb": base + float(kv_mb), "pattern": "", "fit_text": ""}
    off, off_mb, vram = chosen
    if off and ram_free_mb > 0 and off_mb + EXPERT_RAM_MARGIN_MB > ram_free_mb:
        return {
            "fits": False,
            "error": (
                f"Эксперты не помещаются в ОЗУ координатора: нужно около {off_mb:.0f} МиБ "
                f"плюс запас {EXPERT_RAM_MARGIN_MB} МиБ, свободно {ram_free_mb:.0f} МиБ."
            ),
            "off_layers": off,
            "ram_mb": off_mb,
            "vram_mb": vram,
            "pattern": "",
            "fit_text": "",
        }
    text = ""
    if off:
        text = f"влезет (эксперты в ОЗУ {off_mb / 1024:.1f} ГиБ)"
    return {
        "fits": True,
        "error": "",
        "off_layers": off,
        "ram_mb": off_mb,
        "vram_mb": vram,
        "pattern": "",
        "fit_text": text,
    }


def choose_fit_plan(
    devices: list[dict],
    *,
    weight_mb: float,
    kv_mb: float,
    layers: dict[int, float] | None,
    ram_free_mb: float,
    mode: str,
    moe: bool,
) -> dict:
    """Выбирает одну машину или сумму узлов, и только потом уводит экспертов в ОЗУ.

    В авторежиме одна карта проверяется первой. Если модель на неё не входит,
    берётся сумма VRAM всех узлов, и в ОЗУ уходит только остаток.
    """

    rows = [dict(item) for item in devices if float(item.get("memory_mb") or 0) > 0]
    wanted = (mode or "auto").strip().lower()
    if wanted not in {"auto", "single", "split", "replica"}:
        wanted = "auto"
    total_need = float(weight_mb) + float(kv_mb)
    expert_layers = dict(layers or {})
    use_moe = bool(moe) and bool(expert_layers)
    note = ""
    if wanted == "replica":
        pool = rows
        chosen = "replica"
        have = min(float(item["memory_mb"]) for item in pool) if pool else 0.0
        note = "Копия на каждом узле: расчёт по самой свободной карте."
    elif wanted == "split":
        pool = rows
        chosen = "split"
        have = sum(float(item["memory_mb"]) for item in pool)
        note = "Слои разделены между узлами."
    elif wanted == "single":
        pool = [max(rows, key=lambda item: float(item["memory_mb"]))] if rows else []
        chosen = "single"
        have = float(pool[0]["memory_mb"]) if pool else 0.0
        note = "Модель на одной машине."
    else:
        best = max(rows, key=lambda item: float(item["memory_mb"])) if rows else None
        if best is not None and float(best["memory_mb"]) + 1e-6 >= total_need:
            pool = [best]
            chosen = "single"
            have = float(best["memory_mb"])
            note = "Модель помещается на одной машине, слои не режутся."
        else:
            pool = rows
            chosen = "split"
            have = sum(float(item["memory_mb"]) for item in pool)
            note = "На одну машину модель не влезает. Слои разделены между узлами."
    node_ids = [str(item.get("node_id") or "") for item in pool]
    base = {
        "fits": False,
        "error": "",
        "mode": chosen,
        "node_ids": node_ids,
        "have_vram_mb": have,
        "off_mb": 0.0,
        "fit_text": "",
        "pattern": "",
        "active": False,
        "note": note,
        "vram_need": total_need,
    }
    if not pool:
        base["error"] = "В плане нет видеокарт."
        return base
    if not use_moe:
        base["fits"] = total_need <= have + 1e-6
        base["vram_need"] = total_need
        return base
    decision = plan_expert_offload(
        expert_layers,
        weight_mb=weight_mb,
        kv_mb=kv_mb,
        have_vram_mb=have,
        ram_free_mb=ram_free_mb,
    )
    pattern = expert_offload_pattern(list(decision.get("off_layers") or []), sorted(expert_layers))
    base.update(
        {
            "fits": bool(decision.get("fits")),
            "error": str(decision.get("error") or ""),
            "off_mb": float(decision.get("ram_mb") or 0),
            "fit_text": str(decision.get("fit_text") or ""),
            "pattern": pattern if decision.get("off_layers") else "",
            "active": True,
            "vram_need": float(decision.get("vram_mb") or total_need),
        }
    )
    return base


def apply_moe_fit(
    path: str | None,
    need: ModelNeed | None,
    *,
    enabled: bool,
    have_vram_mb: float,
    ram_free_mb: float,
) -> tuple[ModelNeed | None, dict]:
    """При включённой галочке вычитает экспертов из нужды VRAM."""

    empty = {"active": False, "pattern": "", "fit_text": "", "error": "", "off_layers": [], "ram_mb": 0.0}
    if not enabled or need is None or not path:
        return need, empty
    file = Path(path)
    try:
        meta = read_gguf_metadata(file)
    except (OSError, ValueError, GGUFParseError):
        return need, empty
    try:
        experts = int(meta.get("expert_count") or 0)
    except (TypeError, ValueError):
        experts = 0
    if experts <= 0:
        return need, empty
    layers = read_expert_layers(file)
    if not layers:
        return need, empty
    decision = plan_expert_offload(
        layers,
        weight_mb=need.weight_mb,
        kv_mb=need.kv_mb,
        have_vram_mb=have_vram_mb,
        ram_free_mb=ram_free_mb,
    )
    pattern = expert_offload_pattern(list(decision["off_layers"]), sorted(layers))
    decision["pattern"] = pattern
    decision["active"] = True
    if not decision["fits"] and not decision["error"]:
        reduced = ModelNeed(
            weight_mb=max(0.0, need.weight_mb - float(decision["ram_mb"])),
            kv_mb=need.kv_mb,
            total_mb=float(decision["vram_mb"]),
            note=need.note,
        )
        return reduced, decision
    if not decision["fits"]:
        return need, decision
    if not decision["off_layers"]:
        return need, decision
    reduced = ModelNeed(
        weight_mb=max(0.0, need.weight_mb - float(decision["ram_mb"])),
        kv_mb=need.kv_mb,
        total_mb=float(decision["vram_mb"]),
        note=need.note,
    )
    return reduced, decision


def read_gguf_metadata(path: Path) -> dict[str, int | str]:
    """Читает только пары ключ-значение. Тело тензоров не трогает."""

    with path.open("rb") as handle:
        return read_gguf_metadata_handle(handle)


def read_gguf_metadata_bytes(data: bytes) -> dict[str, int | str]:
    """Тот же разбор заголовка из уже скачанного начала файла."""

    import io

    return read_gguf_metadata_handle(io.BytesIO(data))


def read_gguf_metadata_handle(handle) -> dict[str, int | str]:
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
    if key == "general.architecture":
        return "architecture"
    if key == "general.type":
        return "general_type"
    if key == "adapter.type":
        return "adapter_type"
    if key == "general.name":
        return "name"
    if key == "tokenizer.chat_template":
        return "chat_template"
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
    if key.endswith(".expert_used_count"):
        return "expert_used_count"
    if key.endswith(".expert_count"):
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
