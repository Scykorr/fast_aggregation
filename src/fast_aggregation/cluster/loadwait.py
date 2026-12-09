"""Ожидание загрузки llama-server, пока передача весов ещё движется.

Фиксированные 180 с обрывали раздачу по каналу 100 Мбит/с: 12 ГиБ идут
около 17 минут. Ждём, пока есть движение, и останавливаемся только если
движение пропало или вышел расчётный предел.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from fast_aggregation.models import PlacementPlan

SLOW_LINK_MBPS = 1000.0
ASSUMED_SLOW_MBPS = 100.0
STALL_SEC = 300.0
MIN_CAP_SEC = 600.0
CAP_MARGIN_SEC = 180.0
CAP_FACTOR = 2.0


@dataclass(frozen=True)
class LoadPolicy:
    stall_sec: float = STALL_SEC
    min_cap_sec: float = MIN_CAP_SEC
    margin_sec: float = CAP_MARGIN_SEC
    factor: float = CAP_FACTOR
    poll_sec: float = 0.5


@dataclass(frozen=True)
class LoadOutcome:
    status: str
    reason: str


def hard_cap_sec(weight_bytes: float, mbps: float | None, policy: LoadPolicy | None = None) -> float:
    """weights / throughput * 2 + запас, но не меньше 10 минут.

    Нет замера — считаем канал 100 Мбит/с, чтобы медленный Ethernet не упирался в короткий предел.
    """

    rules = policy or LoadPolicy()
    speed = float(mbps) if mbps and mbps > 0 else ASSUMED_SLOW_MBPS
    bytes_per_sec = speed * 1_000_000 / 8
    scaled = (max(0.0, weight_bytes) / bytes_per_sec) * rules.factor + rules.margin_sec
    return max(rules.min_cap_sec, scaled)


def progress_moved(before: dict, after: dict) -> bool:
    if int(after.get("log_lines") or 0) > int(before.get("log_lines") or 0):
        return True
    if int(after.get("io_bytes") or 0) > int(before.get("io_bytes") or 0) + 256 * 1024:
        return True
    if int(after.get("net_sent") or 0) > int(before.get("net_sent") or 0) + 256 * 1024:
        return True
    previous_free = before.get("vram_free_mb")
    current_free = after.get("vram_free_mb")
    if previous_free is not None and current_free is not None and previous_free - current_free >= 32:
        return True
    return False


def format_duration(seconds: float) -> str:
    whole = max(0, int(seconds))
    if whole < 60:
        return f"{whole} с"
    minutes = whole // 60
    if minutes < 60:
        return f"{minutes} мин"
    hours, rest = divmod(minutes, 60)
    if rest:
        return f"{hours} ч {rest} мин"
    return f"{hours} ч"


def slow_link_text(
    plan: PlacementPlan,
    weight_mb: float,
    local_node_id: str | None,
    bandwidth_mbps: dict[str, float | None],
) -> str:
    """Оценка до нажатия «Развернуть», если до узла медленнее 1 Гбит/с."""

    notes: list[str] = []
    seen: set[str] = set()
    for device in plan.devices:
        if device.node_id in seen or device.node_id == local_node_id:
            continue
        seen.add(device.node_id)
        share = sum(item.share for item in plan.devices if item.node_id == device.node_id)
        payload_mb = max(0.0, weight_mb) * share
        measured = bandwidth_mbps.get(device.node_id)
        assumed = measured is None or measured <= 0
        speed = ASSUMED_SLOW_MBPS if assumed else float(measured)
        if not assumed and speed >= SLOW_LINK_MBPS:
            continue
        seconds = payload_mb * 1024 * 1024 * 8 / (speed * 1_000_000)
        if assumed:
            notes.append(
                f"{device.node_name}: скорость не измерена, при 100 Мбит/с передача весов около {format_duration(seconds)}"
            )
        else:
            notes.append(
                f"{device.node_name}: канал {speed:.0f} Мбит/с, передача весов около {format_duration(seconds)}"
            )
    return " ".join(notes)


def watch_load(
    *,
    alive: Callable[[], bool],
    exit_code: Callable[[], int | None],
    healthy: Callable[[], bool],
    sample: Callable[[], dict],
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    policy: LoadPolicy,
    weight_bytes: float,
    mbps: float | None,
    on_tick: Callable[[dict], None] | None = None,
) -> LoadOutcome:
    """Ждёт /health. Не возвращает stall, пока выборка прогресса растёт."""

    started = clock()
    cap = hard_cap_sec(weight_bytes, mbps, policy)
    last_move = started
    previous = sample()
    while True:
        if healthy():
            return LoadOutcome("ready", "")
        if not alive():
            code = exit_code()
            if code in (None, 0):
                text = "процесс завершился до /health"
                if code is not None:
                    text += f", код выхода {code}"
                return LoadOutcome("exited", text)
            return LoadOutcome("exited", f"процесс завершился, код выхода {code}")
        now = clock()
        current = sample()
        if progress_moved(previous, current):
            last_move = now
            previous = current
        if on_tick is not None:
            on_tick(
                {
                    "elapsed": now - started,
                    "cap": cap,
                    "since_move": now - last_move,
                    "sample": current,
                    "previous": previous,
                }
            )
        if now - last_move >= policy.stall_sec:
            return LoadOutcome("stall", f"нет движения {format_duration(policy.stall_sec)}")
        if now - started >= cap:
            return LoadOutcome("cap", f"предел ожидания {format_duration(cap)}")
        sleep(policy.poll_sec)
