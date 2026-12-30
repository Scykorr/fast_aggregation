"""Единый RAG-профиль: LLM + Embeddings + Reranker одной кнопкой."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def profiles_path(data_dir: Path) -> Path:
    return Path(data_dir) / "rag_profiles.json"


def load_profiles(data_dir: Path) -> dict[str, dict]:
    path = profiles_path(data_dir)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(name): dict(values) for name, values in raw.items() if isinstance(values, dict)}


def save_profile(data_dir: Path, name: str, profile: dict) -> dict:
    label = str(name or "").strip()
    if not label:
        raise ValueError("Укажите имя RAG-профиля")
    current = load_profiles(data_dir)
    cleaned = {
        "llm": _role_slice(profile.get("llm") if isinstance(profile.get("llm"), dict) else profile, kind="llm"),
        "embedding": _role_slice(profile.get("embedding"), kind="embedding"),
        "rerank": _role_slice(profile.get("rerank"), kind="rerank"),
        "sampling_preset": profile.get("sampling_preset") or "balanced",
        "sampling": profile.get("sampling") if isinstance(profile.get("sampling"), dict) else {},
        "ctx_size": int(profile.get("ctx_size") or (profile.get("llm") or {}).get("ctx_size") or 4096),
        "cache_type": str(profile.get("cache_type") or "f16"),
    }
    current[label] = cleaned
    path = profiles_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return cleaned


def delete_profile(data_dir: Path, name: str) -> dict[str, dict]:
    current = load_profiles(data_dir)
    current.pop(str(name or "").strip(), None)
    path = profiles_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return current


def estimate_profile_vram_mb(profile: dict, estimator) -> dict:
    """estimator(role, model_path, ctx_size, cache_type) -> mb"""

    pieces = {}
    total = 0.0
    for role in ("llm", "embedding", "rerank"):
        item = profile.get(role) if isinstance(profile.get(role), dict) else {}
        path = str(item.get("model_path") or "")
        if not path:
            pieces[role] = 0.0
            continue
        ctx = int(item.get("ctx_size") or profile.get("ctx_size") or 4096)
        cache = str(item.get("cache_type") or profile.get("cache_type") or "f16")
        need = float(estimator(role, path, ctx, cache) or 0)
        pieces[role] = need
        total += need
    return {"roles": pieces, "total_mb": total}


def fits_quota(total_mb: float, quota_mb: float | None) -> bool:
    if quota_mb is None:
        return True
    return float(total_mb) <= float(quota_mb) + 1e-6


def apply_profile(service: Any, name: str, *, start: bool = True) -> dict:
    profiles = load_profiles(service.data_dir)
    profile = profiles.get(str(name or "").strip())
    if profile is None:
        raise ValueError(f"RAG-профиль «{name}» не найден")

    def estimator(role, model_path, ctx_size, cache_type):
        hook = getattr(service, "estimate_role_vram_mb", None)
        if callable(hook):
            return hook(role, model_path, ctx_size=ctx_size, cache_type=cache_type)
        return float((profile.get(role) or {}).get("vram_mb") or 0)

    estimate = estimate_profile_vram_mb(profile, estimator)
    quota = None
    hook = getattr(service, "effective_cluster_vram_mb", None)
    if callable(hook):
        try:
            quota = hook()
        except Exception:
            quota = None
    if not fits_quota(estimate["total_mb"], quota):
        have = "н/д" if quota is None else f"{round(float(quota) / 1024, 1)} ГБ"
        need = round(float(estimate['total_mb']) / 1024, 1)
        raise ValueError(
            f"Суммарная оценка VRAM RAG-профиля {need} ГБ не входит в эффективную квоту ({have})."
        )

    # Сохранить профиль сэмплинга / контекста
    fields = {
        "model_path": (profile.get("llm") or {}).get("model_path") or "",
        "ctx_size": profile.get("ctx_size") or 4096,
        "cache_type": profile.get("cache_type") or "f16",
        "sampling_preset": profile.get("sampling_preset") or "balanced",
        "sampling": profile.get("sampling") or {},
    }
    if hasattr(service, "set_profile"):
        service.set_profile(fields)

    started = []
    if start:
        llm = profile.get("llm") or {}
        if llm.get("model_path") and hasattr(service, "start_cluster"):
            service.start_cluster(
                model_path=llm.get("model_path"),
                ctx_size=int(profile.get("ctx_size") or 4096),
                cache_type=str(profile.get("cache_type") or "f16"),
                parallel=1,
                allow_cpu=bool(llm.get("allow_cpu")),
                reserve_mb=int(llm.get("reserve_mb") or 512),
            )
            started.append("llm")
        for role in ("embedding", "rerank"):
            item = profile.get(role) or {}
            if not item.get("model_path"):
                continue
            prepare = getattr(service, "prepare_role", None)
            if callable(prepare):
                prepare(role, item.get("node_id") or None, item.get("device") or "auto")
                # assign model if helper exists
                assign = getattr(service, "assign_role_model", None)
                if callable(assign):
                    assign(role, item.get("model_path"))
                started.append(role)
    return {
        "profile": profile,
        "estimate": estimate,
        "quota_mb": quota,
        "started": started,
        "detail": f"RAG-профиль «{name}» применён",
    }


def _role_slice(raw: dict | None, *, kind: str) -> dict:
    data = raw if isinstance(raw, dict) else {}
    return {
        "model_path": str(data.get("model_path") or data.get("path") or ""),
        "node_id": data.get("node_id") or "",
        "device": data.get("device") or "auto",
        "ctx_size": int(data.get("ctx_size") or (4096 if kind == "llm" else 512)),
        "cache_type": str(data.get("cache_type") or "f16"),
        "vram_mb": data.get("vram_mb"),
        "allow_cpu": bool(data.get("allow_cpu")),
        "reserve_mb": int(data.get("reserve_mb") or 512),
    }
