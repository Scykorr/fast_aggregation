"""Подбор моделей под железо: локальные файлы и публичный каталог Hugging Face."""

from __future__ import annotations

from fast_aggregation.cluster.catalog import PRESETS
from fast_aggregation.cluster.fit import kv_bytes_per_token
from fast_aggregation.cluster.ggufmeta import profile_from_bytes, profile_from_meta, think_support
from fast_aggregation.cluster.ladder import KV_FACTOR

HF_SEARCH = "https://huggingface.co/api/models"
HEADER_BYTES = 2 * 1024 * 1024
QUANT_RANK = {"Q4_K_M": 0, "Q5_K_M": 1, "Q4_K_S": 2, "IQ4_XS": 3, "Q6_K": 4, "Q3_K_M": 5, "Q8_0": 6}
PREFERRED_QUANTS = {"Q4_K_M", "Q5_K_M", "Q6_K"}
_NON_GENERATIVE_ARCH = {
    "bert",
    "nomic-bert",
    "nomic_bert",
    "xlm-roberta",
    "xlm_roberta",
    "roberta",
    "jina-bert",
    "jina_bert",
}
_NON_GENERATIVE_MARKERS = (
    "embed",
    "embedding",
    "rerank",
    "reranker",
    "bge-",
    "bge_",
    "e5-",
    "gte-",
    "minilm",
)


def aux_reserve_mb(roles: dict | None, *, profile: str) -> int:
    """Для RAG вычитаем эмбеддер и реранкер. Для чата — только уже занятые роли."""

    total = 0
    for role, spec in (roles or {}).items():
        if not isinstance(spec, dict):
            continue
        status = str(spec.get("status") or "")
        active = status in {"up", "starting", "assigned", "replacing"}
        if profile == "rag" or active:
            total += int(spec.get("need_mb") or 0)
    return total


def is_generative_llm(meta: dict | None, name: str = "") -> bool:
    """Отсеивает эмбеддеры и реранкеры из подбора генеративных LLM."""

    info = meta or {}
    architecture = str(info.get("architecture") or "").strip().lower().replace("_", "-")
    if architecture in _NON_GENERATIVE_ARCH or architecture.replace("-", "_") in {item.replace("-", "_") for item in _NON_GENERATIVE_ARCH}:
        return False
    lowered = f"{name} {info.get('name') or ''} {architecture}".lower()
    if any(marker in lowered for marker in _NON_GENERATIVE_MARKERS):
        return False
    return True


def kv_mb(meta: dict, ctx: int, cache: str) -> float:
    per = kv_bytes_per_token(meta, cache or "f16")
    if per <= 0:
        return 0.0
    return per * max(0, int(ctx or 0)) / (1024 * 1024)


def headroom_tokens(headroom_mb: float, meta: dict, cache: str) -> int:
    """Сколько токенов ещё влезет в оставшуюся VRAM. Без метаданных — грубая оценка."""

    room = max(0.0, float(headroom_mb or 0))
    per = kv_bytes_per_token(meta, cache or "f16")
    if per > 0:
        return int(room * 1024 * 1024 / per)
    return int(room * 8)


def verdict(*, fits_gpu: bool, tight: bool, cpu: bool, profile: str, ctx: int, native_ctx_ok: bool = True) -> str:
    window = f"{int(ctx) // 1024}k"
    label = "RAG" if profile == "rag" else "чата"
    if not native_ctx_ok:
        return f"родной контекст меньше окна {window}"
    if fits_gpu and not tight:
        return f"оптимально для {label} {window}"
    if fits_gpu and tight:
        return "впритык"
    if cpu:
        return "уйдёт в CPU"
    return "не влезет"


def estimate_speed(weight_mb: float, measured_tps: float | None) -> float:
    if measured_tps and measured_tps > 0:
        return round(float(measured_tps), 1)
    base = 40.0
    scale = 4400.0 / max(weight_mb, 400.0)
    return round(base * scale, 1)


def think_matches(kind: str, wanted: str) -> bool:
    if wanted in {"", "any", "любые"}:
        return True
    if wanted in {"controllable", "управляемый"}:
        return kind == "управляемый"
    if wanted == "reasoning":
        return kind in {"управляемый", "reasoning"}
    return True


def rank_key(row: dict) -> tuple:
    """Золотая середина: целиком на GPU с родным окном, не впритык, затем более мощная модель."""

    quant = str(row.get("quant") or "")
    elite = bool(row.get("fits_gpu")) and bool(row.get("native_ctx_ok")) and bool(row.get("think_ok"))
    preferred = 0 if quant in PREFERRED_QUANTS else 1
    return (
        0 if elite else 1,
        0 if row.get("fits_gpu") else 1,
        0 if row.get("fits") else 1,
        0 if row.get("native_ctx_ok") else 1,
        0 if row.get("think_ok") else 1,
        0 if not row.get("tight") else 1,
        preferred,
        -float(row.get("weight_mb") or 0),
        QUANT_RANK.get(quant, 9),
        -float(row.get("speed_tps") or 0),
        -int(row.get("downloads") or 0),
    )


def score_candidate(
    *,
    name: str,
    weight_mb: float,
    meta: dict,
    free_mb: float,
    ctx: int,
    cache: str,
    profile: str,
    think_filter: str,
    measured_tps: float | None = None,
    downloads: int = 0,
    url: str = "",
    repo: str = "",
    allow_cpu: bool = False,
) -> dict | None:
    if not is_generative_llm(meta, name):
        return None
    info = profile_from_meta(meta, filename=name)
    cache_mb = kv_mb(meta, ctx, cache)
    if cache_mb <= 0 and weight_mb > 0:
        cache_mb = weight_mb * 0.15 * KV_FACTOR.get(cache or "f16", 1.0) * (max(ctx, 1) / 4096)
    need = weight_mb + cache_mb
    headroom = free_mb - need
    fits_gpu = need <= free_mb and free_mb > 0
    tight = fits_gpu and headroom < max(512.0, free_mb * 0.08)
    cpu = (not fits_gpu) and allow_cpu
    fits = fits_gpu or cpu
    think_ok = think_matches(str(info.get("think") or "нет"), think_filter)
    native = int(info.get("context_length") or 0)
    native_ctx_ok = native <= 0 or native >= int(ctx or 0)
    reason = []
    if fits_gpu:
        reason.append("целиком на GPU")
    elif cpu:
        reason.append("не хватает VRAM, часть уйдёт в CPU")
    else:
        reason.append("не помещается в свободную VRAM после резерва ролей")
    reason.append(f"KV {cache} на {ctx} ток. ≈ {cache_mb:.0f} МиБ")
    if not native_ctx_ok:
        reason.append(f"родной контекст {native} меньше выбранного окна {ctx}")
    reason.append("рассуждение: " + str(info.get("think") or "нет"))
    quant = ""
    upper = name.upper()
    for token in QUANT_RANK:
        if token in upper:
            quant = token
            break
    return {
        "name": name,
        "repo": repo,
        "url": url,
        "weight_mb": round(weight_mb, 1),
        "kv_mb": round(cache_mb, 1),
        "need_mb": round(need, 1),
        "free_mb": round(free_mb, 1),
        "fits_gpu": fits_gpu,
        "fits": fits and think_ok and native_ctx_ok,
        "tight": tight,
        "cpu": cpu,
        "headroom_ctx": headroom_tokens(headroom, meta, cache),
        "speed_tps": estimate_speed(weight_mb, measured_tps),
        "speed_kind": "замер" if measured_tps else "оценка",
        "quant": quant,
        "downloads": downloads,
        "think": info.get("think"),
        "think_ok": think_ok,
        "architecture": info.get("architecture"),
        "kind": info.get("kind"),
        "expert_count": info.get("expert_count"),
        "context_length": native,
        "native_ctx_ok": native_ctx_ok,
        "verdict": verdict(
            fits_gpu=fits_gpu,
            tight=tight,
            cpu=cpu,
            profile=profile,
            ctx=ctx,
            native_ctx_ok=native_ctx_ok,
        ),
        "reason": "; ".join(reason),
        "hf": f"https://huggingface.co/{repo}" if repo else "",
    }


def offline_rows(local: list[dict], *, free_mb: float, ctx: int, cache: str, profile: str, think_filter: str) -> list[dict]:
    rows = []
    for item in local:
        row = score_candidate(
            name=str(item.get("name") or "GGUF"),
            weight_mb=float(item.get("size_mib") or item.get("weight_mib") or 0),
            meta=item.get("meta") or {},
            free_mb=free_mb,
            ctx=ctx,
            cache=cache,
            profile=profile,
            think_filter=think_filter,
            measured_tps=item.get("measured_tps"),
        )
        if row is not None:
            rows.append(row)
    if not rows:
        for preset in PRESETS:
            weight = float(preset["weight_gib"]) * 1024
            meta = {
                "block_count": preset["layers"],
                "embedding_length": preset["embd"],
                "head_count": preset["heads"],
                "head_count_kv": preset["kv_heads"],
                "context_length": 32768,
            }
            row = score_candidate(
                name=str(preset["label"]),
                weight_mb=weight,
                meta=meta,
                free_mb=free_mb,
                ctx=ctx,
                cache=cache,
                profile=profile,
                think_filter=think_filter,
            )
            if row is None:
                continue
            row["reason"] = "офлайн: ориентир по размерному классу, не карточка конкретной модели. " + row["reason"]
            rows.append(row)
    rows.sort(key=rank_key)
    return rows


def search_hub(client, *, limit: int = 24) -> list[dict]:
    response = client.get(
        HF_SEARCH,
        params={
            "filter": "gguf",
            "pipeline_tag": "text-generation",
            "sort": "downloads",
            "direction": "-1",
            "limit": limit,
        },
        timeout=8,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Hugging Face ответил {response.status_code}")
    payload = response.json()
    return payload if isinstance(payload, list) else []


def pick_gguf_files(tree: list) -> list[dict]:
    files = []
    for item in tree or []:
        if not isinstance(item, dict):
            continue
        path = str(item.get("path") or "")
        if not path.lower().endswith(".gguf"):
            continue
        if "mmproj" in path.lower():
            continue
        if not is_generative_llm({}, path):
            continue
        files.append({"path": path, "size": int(item.get("size") or 0)})
    files.sort(key=lambda row: row["size"])
    return files


def header_from_response(data: bytes, filename: str) -> dict:
    return profile_from_bytes(data[:HEADER_BYTES], filename=filename)


def template_think(template: str) -> str:
    return str(think_support(template).get("think") or "нет")
