"""Вспомогательные роли: эмбеддинги и реранкер на отдельном узле, не в RPC-разрезе.

Имена файлов проверены в репозиториях Hugging Face gpustack/bge-m3-GGUF
и gpustack/bge-reranker-v2-m3-GGUF.
"""

from __future__ import annotations

from dataclasses import dataclass

AUX_EMBED_PORT = 18081
AUX_RERANK_PORT = 18082
FAILOVER_TRIES = 3

# Оценка VRAM для Q8_0, чтобы планировщик вычел её из бюджета основного разреза.
SUGGESTED_ROLES: dict[str, dict] = {
    "embedding": {
        "role": "embedding",
        "embedding_model_id": "bge-m3-Q8_0",
        "gguf": "bge-m3-Q8_0.gguf",
        "quant": "Q8_0",
        "dim": 1024,
        "pooling": "mean",
        "normalized": True,
        "repo": "gpustack/bge-m3-GGUF",
        "url": "https://huggingface.co/gpustack/bge-m3-GGUF/resolve/main/bge-m3-Q8_0.gguf",
        "need_mb": 1400,
        "port": AUX_EMBED_PORT,
        "argv": ["--embedding", "--pooling", "mean", "-ngl", "0"],
        "max_batch": 32,
        "max_input_tokens": 512,
    },
    "rerank": {
        "role": "rerank",
        "embedding_model_id": "bge-reranker-v2-m3-Q8_0",
        "gguf": "bge-reranker-v2-m3-Q8_0.gguf",
        "quant": "Q8_0",
        "dim": None,
        "pooling": None,
        "normalized": False,
        "repo": "gpustack/bge-reranker-v2-m3-GGUF",
        "url": "https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF/resolve/main/bge-reranker-v2-m3-Q8_0.gguf",
        "need_mb": 1200,
        "port": AUX_RERANK_PORT,
        "argv": ["--reranking", "-ngl", "0"],
        "max_batch": 32,
        "max_input_tokens": 512,
    },
}


@dataclass(frozen=True)
class AuxCandidate:
    node_id: str
    free_mb: int
    backend: str
    split_weight: int = 0
    bandwidth_mbps: float | None = None


def place_auxiliary(candidates: list[AuxCandidate], need_mb: int) -> AuxCandidate | None:
    """Узел с запасом памяти, по возможности не тот, на ком лежит основной разрез.

    Если все подходящие узлы участвуют в разрезе, берётся узел с наименьшей долей.
    """

    fitting = [item for item in candidates if item.free_mb >= need_mb]
    if not fitting:
        return None
    from fast_aggregation.cluster.b74 import prefer_slow_aux

    fitting = prefer_slow_aux(fitting)
    outside = [item for item in fitting if item.split_weight <= 0]
    pool = outside or fitting
    return max(pool, key=lambda item: (item.split_weight <= 0, item.free_mb, item.backend != "cpu"))


def role_on_cpu(spec: dict) -> bool:
    """Роль на CPU-сборке: -ngl 0 не занимает VRAM."""

    argv = [str(item) for item in (spec.get("argv") or [])]
    for index, token in enumerate(argv):
        if token in {"-ngl", "--n-gpu-layers"} and index + 1 < len(argv) and argv[index + 1] == "0":
            return True
        if token in {"-ngl=0", "--n-gpu-layers=0"}:
            return True
    return str(spec.get("backend") or spec.get("device") or "").lower() == "cpu"


def role_holds_vram(spec: dict) -> bool:
    """Запущенная или назначенная GPU-роль занимает видеопамять в плане.

    -ngl 0 не занимает. Роль в down/failed уже не держит оценку.
    """

    if role_on_cpu(spec):
        return False
    state = str(spec.get("status") or spec.get("state") or "")
    return state in {"assigned", "starting", "replacing", "up", "available"}


def other_role_vram_mb(assignments: dict[str, dict], node_id: str, role: str) -> int:
    total = 0
    for spec in assignments.values():
        if str(spec.get("role") or "") == role:
            continue
        if str(spec.get("node_id") or "") != node_id:
            continue
        if not role_holds_vram(spec):
            continue
        total += int(spec.get("need_mb") or 0)
    return total


def role_is_starting(spec: dict) -> bool:
    """Память роли ещё не видна в nvidia-smi: процесс только запускается."""

    return str(spec.get("status") or spec.get("state") or "") in {"starting", "replacing"}


def reserve_mb(assignments: dict[str, dict]) -> dict[str, int]:
    """VRAM только у GPU-роли, которая уже запускается, но ещё не отражена в свободной памяти.

    CPU-роли и роли без процесса (assigned, failed, up) сюда не входят:
    у запущенной GPU-роли занятое уже сидит в memory.free.
    """

    totals: dict[str, int] = {}
    for spec in assignments.values():
        node_id = str(spec.get("node_id") or "")
        if not node_id or role_on_cpu(spec) or not role_is_starting(spec):
            continue
        totals[node_id] = totals.get(node_id, 0) + int(spec.get("need_mb") or 0)
    return totals


def reserve_ram_mb(assignments: dict[str, dict]) -> dict[str, int]:
    """ОЗУ CPU-роли, пока её процесс ещё не запущен и не уменьшил доступную память."""

    totals: dict[str, int] = {}
    for spec in assignments.values():
        node_id = str(spec.get("node_id") or "")
        if not node_id or not role_on_cpu(spec) or not role_is_starting(spec):
            continue
        totals[node_id] = totals.get(node_id, 0) + int(spec.get("need_mb") or 0)
    return totals


def cpu_aux_filename(name: str) -> bool:
    return any(role_on_cpu(spec) and spec.get("gguf") == name for spec in SUGGESTED_ROLES.values())
