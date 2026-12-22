"""b74: медленный линк, история контекста, слоты, версии, GGUF и диагностика."""

from __future__ import annotations

from pathlib import Path

from fast_aggregation.cluster.b74 import (
    calibrate_context,
    check_gguf,
    prefer_fast_rpc,
    record_launch,
    summarize_slots,
    version_warnings,
)
from fast_aggregation.cluster.diagnostics import redact
from fast_aggregation.cluster.planner import plan_placement
from fast_aggregation.cluster.roles import AuxCandidate, place_auxiliary
from fast_aggregation.cluster.rollout import cluster_rows
from fast_aggregation.models import ClusterNode, PlacementPlan, PlannedDevice
from tests.helpers import gpu, machine


def _cluster(node_id, name, resources, **kwargs):
    return ClusterNode(
        node_id=node_id,
        name=name,
        host=kwargs.get("host", "10.0.0.2"),
        http_port=47000,
        rpc_port=50052,
        online=True,
        resources=resources,
        preferred_backend="cuda",
        bandwidth_mbps=kwargs.get("bandwidth_mbps"),
        rtt_ms=kwargs.get("rtt_ms"),
    )


def test_slow_100_mbit_node_stays_out_of_rpc_when_fast_nodes_fit():
    fast = _cluster("fast", "fast", machine(gpus=[gpu(free=16000, total=16000)]), bandwidth_mbps=1000)
    slow = _cluster("slow", "slow", machine(gpus=[gpu(name="wifi", free=8000, total=8000)]), host="10.0.0.3", bandwidth_mbps=100)
    plan = plan_placement([fast, slow], reserve_mb=0, need_mb=4000)
    assert [device.node_id for device in plan.devices] == ["fast"]
    assert any("вспомогательных" in item for item in plan.warnings)


def test_slow_node_joins_rpc_only_when_fast_nodes_cannot_hold_the_model():
    fast = _cluster("fast", "fast", machine(gpus=[gpu(free=4000, total=4000)]), bandwidth_mbps=1000)
    slow = _cluster("slow", "slow", machine(gpus=[gpu(name="wifi", free=8000, total=8000)]), host="10.0.0.3", bandwidth_mbps=100)
    plan = plan_placement([fast, slow], reserve_mb=0, need_mb=9000)
    assert {device.node_id for device in plan.devices} == {"fast", "slow"}
    assert any("не помещается" in item for item in plan.warnings)


def test_aux_role_prefers_the_slow_node():
    picked = place_auxiliary(
        [
            AuxCandidate("fast", 8000, "cuda", 0, 1000),
            AuxCandidate("slow", 4000, "cuda", 0, 100),
        ],
        1400,
    )
    assert picked is not None and picked.node_id == "slow"


def test_launch_history_corrects_max_context(tmp_path: Path):
    record_launch(tmp_path, {"model": "qwen.gguf", "cache": "q8_0", "nodes": "a", "ctx_size": 8192, "result": "ok"})
    record_launch(tmp_path, {"model": "qwen.gguf", "cache": "q8_0", "nodes": "a", "ctx_size": 16384, "result": "oom_or_fail"})
    from fast_aggregation.cluster.b74 import load_history

    adjusted, note = calibrate_context(20000, load_history(tmp_path), model="qwen.gguf", cache="q8_0", nodes="a")
    assert adjusted < 16384
    assert "уточнена" in note


def test_hung_slot_is_flagged_after_the_timeout():
    summary = summarize_slots(
        [{"id": 0, "is_processing": True}],
        started_at=0,
        now=2000,
        timeout=60,
    )
    assert summary["busy"] == 1
    assert summary["hung"] is True


def test_current_nodes_are_not_updated_again():
    rows = cluster_rows(
        "desk",
        "10.0.0.1",
        "1.1.10+73",
        [
            {"name": "same", "host": "10.0.0.2", "version": "1.1.10+73", "node_id": "a", "online": True},
            {"name": "old", "host": "10.0.0.3", "version": "1.1.10+70", "node_id": "b", "online": True},
        ],
    )
    assert rows[1]["action"] == "skip"
    assert rows[1]["detail"] == "уже актуален"
    assert rows[2]["action"] == "remote"


def test_gguf_header_is_required(tmp_path: Path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE")
    try:
        check_gguf(bad)
        raise AssertionError("ожидалась ошибка заголовка")
    except ValueError as exc:
        assert "GGUF" in str(exc)
    good = tmp_path / "good.gguf"
    good.write_bytes(b"GGUF" + b"\x00" * 8)
    check_gguf(good)


def test_diagnostics_redact_password_and_token():
    text = redact('password=secret token "token":"abcd" FASTAGG_TOKEN=xyz')
    assert "secret" not in text
    assert "abcd" not in text
    assert "xyz" not in text


def test_version_warning_names_the_lagging_node():
    notes = version_warnings("1.1.10+73", [{"name": "DOD-VC", "version": "1.1.10+69"}])
    assert notes and "DOD-VC" in notes[0] and "1.1.10+69" in notes[0]


def test_updates_table_uses_live_version_and_clears_stale_rollback(tmp_path: Path, monkeypatch):
    import json

    from fast_aggregation.cluster.registry import NodeRegistry
    from fast_aggregation.coordinator.service import CoordinatorService
    from fast_aggregation.version import full_version, version_is_newer

    monkeypatch.setenv("FASTAGG_BUILD", "69")
    live = full_version()
    (tmp_path / "update-job.json").write_text(
        json.dumps(
            {
                "status": "error",
                "stage": "error",
                "detail": "1.1.4+48 → 1.1.4+48: Остановлено на узле DOD-VC. SSL: WRONG_VERSION_NUMBER. откат не выполнен",
                "percent": 0,
                "target": "1.1.4+48",
                "from": "1.1.4+48",
                "nodes": {
                    "DOD-VC · 10.32.237.73": {
                        "status": "rolled_back",
                        "detail": "откат",
                        "percent": 0,
                        "version": "1.1.3+47",
                        "host": "10.32.237.73",
                    }
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "update-history.json").write_text(
        json.dumps(
            [
                {
                    "from": "1.1.4+48",
                    "to": "1.1.4+48",
                    "summary": "Остановлено на узле DOD-VC. SSL: WRONG_VERSION_NUMBER. откат не выполнен",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    registry = NodeRegistry(ttl=60)
    registry.upsert_details("dod", name="DOD-VC", host="10.32.237.73", http_port=47000, version=live)
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    service.public_host = "10.32.237.25"
    view = service.cluster_update_view()
    row = next(item for item in view["rows"] if item.get("role") == "node")
    assert row["version"] == live
    job = view["job"] or {}
    node = (job.get("nodes") or {}).get("DOD-VC · 10.32.237.73") or {}
    assert node.get("version") == live
    assert node.get("status") != "rolled_back"
    assert node.get("percent") != 0
    assert "откат" not in str(node.get("detail") or "")
    assert "WRONG_VERSION_NUMBER" not in str(job.get("detail") or "")
    assert view["history"] == []
    checked = service.check_cluster_updates()
    checked_row = next(item for item in checked["rows"] if item.get("role") == "node")
    assert checked_row["version"] == live
    assert (checked.get("job") or {}).get("status") != "error"
    assert version_is_newer("1.1.11", "1.1.10+69")
    assert not version_is_newer("1.1.10", "1.1.10+69")


def test_prefer_fast_rpc_keeps_unknown_links():
    devices = [
        PlannedDevice("a", "a", "10.0.0.2", 1, 2, 0, "cuda", "gpu", "gpu", 8000, 0.5, 8000, None),
        PlannedDevice("b", "b", "10.0.0.3", 1, 2, 0, "cuda", "gpu", "gpu", 8000, 0.5, 8000, None),
    ]
    warnings: list[str] = []
    kept = prefer_fast_rpc(devices, warnings, 1000)
    assert len(kept) == 2
    assert warnings == []
    assert PlacementPlan(devices=kept).devices
