"""Прогресс разреза, прогрев кэша, контекст, черновик и сторож."""

from __future__ import annotations


def median_mbps(samples: list[float]) -> float:
    values = sorted(float(item) for item in samples if item is not None)
    if not values:
        return 0.0
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def speed_from_samples(
    samples: list[tuple[float, int]],
    *,
    min_span_sec: float = 3.0,
    min_bytes: int = 8 * 1024 * 1024,
    window_sec: float = 10.0,
) -> float | None:
    """Скорость по последнему окну. None, пока мало времени или мало байт: рано считать ETA."""

    if len(samples) < 2:
        return None
    end_t = samples[-1][0]
    window = [item for item in samples if item[0] >= end_t - window_sec]
    if len(window) < 2:
        window = list(samples)
    span = window[-1][0] - window[0][0]
    delta = window[-1][1] - window[0][1]
    if span < min_span_sec or delta < min_bytes:
        return None
    return delta / span


def cache_hit_from_log(text: str) -> bool:
    lowered = (text or "").lower()
    return "cache hit" in lowered or "loaded from cache" in lowered or "using cached" in lowered


def node_transfer_rows(
    weight_bytes: float,
    sent_bytes: float,
    parts: list[dict],
    *,
    elapsed_sec: float,
) -> list[dict]:
    """Доля весов на узел. Если кэш уже держит тензоры, это попадание, а не передача."""

    elapsed = elapsed_sec if elapsed_sec > 0 else 0.001
    speed = max(0.0, sent_bytes) / elapsed
    rows = []
    for part in parts:
        share = float(part.get("share") or 0)
        goal = max(0.0, weight_bytes) * share
        cached = float(part.get("cache_bytes") or 0)
        hit = bool(part.get("cache_hit")) or (goal > 0 and cached >= goal * 0.8)
        name = str(part.get("name") or "узел")
        if hit:
            rows.append(
                {
                    "name": name,
                    "percent": 100,
                    "done_mib": round(goal / (1024 * 1024)),
                    "goal_mib": round(goal / (1024 * 1024)),
                    "cache_hit": True,
                    "eta_sec": 0,
                    "status": "кэш",
                }
            )
            continue
        if goal <= 0:
            rows.append(
                {
                    "name": name,
                    "percent": 0,
                    "done_mib": 0,
                    "goal_mib": 0,
                    "cache_hit": False,
                    "eta_sec": None,
                    "status": "на этой машине",
                }
            )
            continue
        done = max(0.0, sent_bytes) * share
        percent = min(99, int(done / goal * 100)) if goal else 0
        remaining = max(0.0, goal - done)
        eta = remaining / speed if speed and remaining else None
        rows.append(
            {
                "name": name,
                "percent": percent,
                "done_mib": round(done / (1024 * 1024)),
                "goal_mib": round(goal / (1024 * 1024)),
                "cache_hit": False,
                "eta_sec": None if eta is None else round(eta),
                "status": f"{percent}% · {round(done / (1024 * 1024))}/{round(goal / (1024 * 1024))} МиБ",
            }
        )
    return rows


def warmup_plan(nodes: list[dict]) -> list[dict]:
    """Сколько ещё везти на узел и хватает ли места на диске кэша."""

    rows = []
    for node in nodes:
        if node.get("skip"):
            rows.append({"name": str(node.get("name") or "узел"), "status": str(node["skip"]), "percent": 0, "need_mb": 0, "eta_sec": 0})
            continue
        share = float(node.get("share") or 0)
        need = max(0.0, float(node.get("weight_mb") or 0)) * share
        name = str(node.get("name") or "узел")
        cache_mb = float(node.get("cache_mb") or 0)
        free = node.get("free_mb")
        if need and cache_mb >= need * 0.8:
            rows.append({"name": name, "status": "кэш уже есть", "percent": 100, "need_mb": round(need), "eta_sec": 0})
            continue
        if free is not None and float(free) < need:
            rows.append(
                {
                    "name": name,
                    "status": f"мало места: свободно {int(free)} МиБ, нужно около {round(need)} МиБ",
                    "percent": 0,
                    "need_mb": round(need),
                    "eta_sec": None,
                }
            )
            continue
        speed = float(node.get("bandwidth_mbps") or 0) or 100.0
        seconds = need * 1024 * 1024 * 8 / (speed * 1_000_000) if need else 0
        rows.append(
            {
                "name": name,
                "status": f"нужно передать {round(need)} МиБ",
                "percent": 0,
                "need_mb": round(need),
                "eta_sec": round(seconds),
            }
        )
    return rows


def largest_context(*, usable_mib: float, weight_mib: float, bytes_per_token: int, parallel: int = 1) -> dict:
    """Самый большой контекст, который влезает в свободную память вместе с весами."""

    slots = max(1, int(parallel or 1))
    room_mib = float(usable_mib) - float(weight_mib)
    per = max(0, int(bytes_per_token)) * slots
    if room_mib <= 0 or per <= 0:
        return {
            "ctx": 0,
            "explanation": "Свободной памяти после весов не осталось или в GGUF нет размера KV. Контекст задайте вручную.",
        }
    raw = int(room_mib * 1024 * 1024 / per)
    ctx = max(0, raw - (raw % 256))
    return {
        "ctx": ctx,
        "explanation": (
            f"После весов свободно около {room_mib:.0f} МиБ. "
            f"KV на токен {per} байт, поэтому контекст до {ctx}. Можно вписать меньше."
        ),
    }


def draft_family(name: str) -> str:
    import re

    stem = (name or "").lower().rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    if stem.endswith(".gguf"):
        stem = stem[:-5]
    match = re.match(r"([a-z]+(?:\d+(?:\.\d+)?)?)", stem)
    return match.group(1) if match else ""


def draft_compatible(main_name: str, draft_name: str) -> dict:
    left = draft_family(main_name)
    right = draft_family(draft_name)
    if not left or not right:
        return {"ok": False, "warning": "Не удалось сравнить семейство. Черновик может не подойти."}
    if left == right or left.startswith(right) or right.startswith(left):
        return {"ok": True, "warning": ""}
    return {
        "ok": False,
        "warning": "Похоже на другой токенизатор. llama-server может отвергнуть черновик.",
    }


def watchdog_delay(attempt: int) -> float:
    """5 с, потом 15 с, потом 45 с."""

    step = max(1, int(attempt))
    return float(5 * (3 ** (step - 1)))


def filter_log_lines(lines: list[str], *, errors_only: bool = False, limit: int = 200) -> list[str]:
    chosen = list(lines or [])
    if errors_only:
        keys = ("error", "ошиб", "fail", "exception", "traceback")
        chosen = [line for line in chosen if any(key in line.lower() for key in keys)]
    return chosen[-max(1, limit) :]
