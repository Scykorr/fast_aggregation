"""1.1.9: живая проверка роли и пауза перед повторным перезапуском."""

from __future__ import annotations

from fast_aggregation.cluster.role_health import (
    BACKOFF_BASE_SEC,
    FAILS_BEFORE_RESTART,
    MAX_RESTARTS,
    fresh_check,
    mark_restart,
    note_result,
    restart_due,
)
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.cluster.registry import NodeRegistry


def test_three_failures_restart_then_backoff_stops():
    row = fresh_check()
    now = 1_000.0
    for _ in range(FAILS_BEFORE_RESTART - 1):
        row = note_result(row, ok=False, error="таймаут", now=now, latency_ms=None)
        assert restart_due(row, now) is False
        now += 1
    row = note_result(row, ok=False, error="Узел DOD-VC:18081 не отвечает (таймаут)", now=now, latency_ms=None)
    assert row["state"] == "down"
    assert restart_due(row, now) is True
    row = mark_restart(row, now)
    assert restart_due(row, now) is False
    later = now + BACKOFF_BASE_SEC
    for _ in range(FAILS_BEFORE_RESTART):
        row = note_result(row, ok=False, error="таймаут", now=later, latency_ms=None)
    assert restart_due(row, later) is True
    row = mark_restart(row, later)
    third = later + BACKOFF_BASE_SEC * 3
    for _ in range(FAILS_BEFORE_RESTART):
        row = note_result(row, ok=False, error="таймаут", now=third, latency_ms=None)
    assert restart_due(row, third) is True
    row = mark_restart(row, third)
    assert row["restart_blocked"] is True
    assert len(row["restarts"]) == MAX_RESTARTS
    for _ in range(FAILS_BEFORE_RESTART):
        row = note_result(row, ok=False, error="таймаут", now=third + 100, latency_ms=None)
    assert restart_due(row, third + 100) is False


def test_probe_restarts_embedding_after_three_failures(tmp_path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service._roles = {"embedding": {"role": "embedding", "status": "up", "node_id": "dod", "node_label": "DOD-VC", "port": 18081, "host": "10.32.237.73"}}
    calls = []

    def restart(key):
        calls.append(key)

    service._restart_checked_role = restart
    now = 5_000.0
    for index in range(3):
        service.probe_roles_once(
            now=now + index,
            results={
                "embedding": (False, "Узел DOD-VC:18081 оборвал связь", None),
                "rerank": (True, "", 12.0),
                "llm": (True, "", 8.0),
            },
        )
    assert calls == ["embedding"]
    check = service._role_checks["embedding"]
    assert check["state"] == "checking"
    assert check["restarts"] == [now + 2]
    again = service.probe_roles_once(
        now=now + 3,
        results={"embedding": (False, "Узел DOD-VC:18081 оборвал связь", None), "rerank": (True, "", 1), "llm": (True, "", 1)},
    )
    assert calls == ["embedding"]
    assert again["embedding"]["fails"] == 1
