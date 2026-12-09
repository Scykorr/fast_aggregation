"""Обновление кластера: старые узлы вручную, отказ останавливает очередь."""

from pathlib import Path

from fast_aggregation.cluster.rollout import (
    MANUAL,
    backup_machine,
    cluster_rows,
    file_sha256,
    run_rollout,
    verify_sha256,
    version_from_installer_name,
    versions_need_attention,
)
from fast_aggregation.errors import FastAggError
from fast_aggregation.version import accepts_cluster_update, version_is_newer


def test_transfer_progress_includes_bytes_already_on_disk():
    from fast_aggregation.cluster.rollout import transfer_progress

    snap = transfer_progress(4_000_000, 10_000_000, elapsed_sec=2, started_bytes=4_000_000)
    assert snap["percent"] == 40
    assert snap["done_bytes"] == 4_000_000
    assert snap["speed_bps"] == 0
    later = transfer_progress(6_000_000, 10_000_000, elapsed_sec=2, started_bytes=4_000_000)
    assert later["speed_bps"] == 1_000_000
    assert later["eta_sec"] == 4


def test_coordinator_with_another_id_is_not_listed_twice(tmp_path: Path):
    from fast_aggregation.cluster.registry import NodeRegistry
    from fast_aggregation.coordinator.service import CoordinatorService

    registry = NodeRegistry(ttl=60)
    registry.upsert_details("local-real", name="DESKTOP-AKTF4DT", host="10.32.237.25", http_port=47000, version="0.7.2+30")
    registry.upsert_details("other-id", name="10.32.237.25", host="10.32.237.25", http_port=47000, version="0.7.2+30")
    registry.upsert_details("dod", name="DOD-TC1", host="10.32.237.50", http_port=47000, version="0.8.0+32")
    service = CoordinatorService(registry=registry, data_dir=tmp_path, node=None, background=False)
    service.public_host = "10.32.237.25"
    rows = service.cluster_update_view()["rows"]
    assert [row["host"] for row in rows].count("10.32.237.25") == 1
    assert rows[0]["role"] == "coordinator"
    assert [row["name"] for row in rows if row["role"] == "node"] == ["DOD-TC1 · 10.32.237.50"]
    assert sum(1 for row in service.cluster_panel() if row["host"] == "10.32.237.25") == 1
    assert sum(1 for row in service.listed_nodes() if row["host"] == "10.32.237.25") == 1
    assert service.state()["nodes"][0]["host"] == "10.32.237.25"
    assert len([row for row in service.state()["nodes"] if row["host"] == "10.32.237.25"]) == 1


def test_interrupted_coordinator_install_says_it_is_restarting(tmp_path: Path):
    import json

    from fast_aggregation.cluster.registry import NodeRegistry
    from fast_aggregation.coordinator.service import CoordinatorService

    (tmp_path / "update-job.json").write_text(
        json.dumps({"status": "running", "stage": "restarting", "target": "99.0.0", "detail": ""}),
        encoding="utf-8",
    )
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    assert service.cluster_update_view()["job"]["detail"] == "координатор перезапускается…"


def test_unreachable_ghost_is_skipped_and_the_rest_still_update():
    rows = cluster_rows(
        "DESKTOP-AKTF4DT",
        "10.32.237.25",
        "0.7.2+30",
        [
            {
                "name": "10.32.237.25",
                "host": "10.32.237.25",
                "version": "0.7.2+30",
                "node_id": "coordinator",
                "online": False,
                "limits": {"excluded": True},
            },
            {"name": "DOD-VC", "label": "DOD-VC", "host": "10.32.237.73", "version": "0.7.2+30", "node_id": "vc", "online": True},
        ],
    )
    assert rows[1]["action"] == "skip"
    assert rows[1]["detail"] == "skipped: недоступен"
    order: list[str] = []
    results = run_rollout(
        rows=rows,
        target="0.8.1",
        backup=lambda name: order.append("backup " + name),
        install_remote=lambda row: order.append("install " + row["name"]),
        wait_remote=lambda row: True,
        rollback_remote=lambda row: order.append("rollback " + row["name"]),
        install_local=lambda: order.append("coordinator"),
    )
    assert "install 10.32.237.25" not in order
    assert "install DOD-VC" in order
    assert order[-1] == "coordinator"
    assert results[0]["result"] == "skipped"
    assert "недоступен" in results[0]["detail"]
    assert results[-1]["result"] == "updated"


def test_same_host_keeps_the_live_coordinator_and_drops_the_ghost():
    from fast_aggregation.cluster.registry import NodeRegistry
    from tests.helpers import gpu, machine

    registry = NodeRegistry(ttl=60)
    registry.upsert_details(
        "coordinator",
        name="coordinator",
        host="10.32.237.25",
        http_port=18090,
        version="0.7.2+30",
        now=10,
    )
    registry.upsert_details(
        "real-1",
        name="DESKTOP-AKTF4DT",
        host="10.32.237.25",
        http_port=18090,
        version="0.7.2+30",
        resources=machine(gpus=[gpu(name="RTX", free=15000, total=16000)]),
        now=20,
    )
    rows = registry.public_nodes(now=21)
    assert [row["node_id"] for row in rows] == ["real-1"]
    assert rows[0]["name"] == "DESKTOP-AKTF4DT"
    from fast_aggregation.models import Announce

    registry.upsert_announce(
        Announce(
            node_id="coordinator",
            name="coordinator",
            advertise_host="10.32.237.25",
            http_port=18090,
            rpc_port=50052,
            os_name="",
            arch="",
            role="coordinator",
            fingerprint="same-fp",
            version="0.7.2+30",
        ),
        now=30,
    )
    # Маяк без ресурсов не вытесняет живую запись с тем же адресом.
    assert [row["node_id"] for row in registry.public_nodes(now=31)] == ["real-1"]
    assert registry.expire(now=20 + 15 * 60 + 5, keep={"real-1"}) == []
    registry.upsert_details("old", name="old", host="10.1.1.1", http_port=47000, now=1)
    assert "old" in registry.expire(now=1 + 15 * 60 + 1, keep={"real-1"})


def test_old_node_is_manual_and_new_node_is_remote():
    rows = cluster_rows(
        "DESKTOP-AKTF4DT",
        "10.32.237.25",
        "0.7.1+27",
        [
            {"name": "DOD-TC1", "label": "DOD-TC1 · 10.32.237.50", "host": "10.32.237.50", "version": "0.6.0+23", "node_id": "hidden"},
            {"name": "DOD-VC", "label": "DOD-VC · 10.32.237.73", "host": "10.32.237.73", "version": "0.7.1", "node_id": "hidden-2"},
        ],
    )
    assert rows[0]["name"]
    assert "hidden" not in rows[1]["name"]
    assert rows[1]["action"] == "manual"
    assert rows[1]["detail"] == MANUAL
    assert rows[2]["action"] == "remote"
    assert not accepts_cluster_update("0.6.0+23")
    assert accepts_cluster_update("0.7.1+1")
    assert version_is_newer("0.7.1", "0.7.0+27")
    assert versions_need_attention(rows, "0.7.1", "0.7.0+27")


def test_rollout_updates_nodes_before_coordinator_and_stops_on_rollback():
    rows = cluster_rows(
        "DESKTOP",
        "10.32.237.25",
        "0.7.0",
        [
            {"name": "DOD-VC", "host": "10.32.237.73", "version": "0.7.1", "node_id": "a"},
            {"name": "DOD-TC1", "host": "10.32.237.50", "version": "0.7.1", "node_id": "b"},
        ],
    )
    order: list[str] = []

    def install_remote(row):
        order.append("install " + row["name"])

    def wait_remote(row):
        order.append("wait " + row["name"])
        return row["name"] != "DOD-TC1"

    def rollback_remote(row):
        order.append("rollback " + row["name"])

    def install_local():
        order.append("coordinator")

    results = run_rollout(
        rows=rows,
        target="0.7.1",
        backup=lambda name: order.append("backup " + name),
        install_remote=install_remote,
        wait_remote=wait_remote,
        rollback_remote=rollback_remote,
        install_local=install_local,
    )
    assert order[0] == "backup coordinator"
    assert "coordinator" not in order
    assert order[-1] == "rollback DOD-TC1"
    assert results[-1]["result"] == "rolled_back"
    assert results[0]["result"] == "updated"


def test_sha256_and_backup(tmp_path: Path):
    payload = tmp_path / "fastagg-setup-0.7.1-b28.exe"
    payload.write_bytes(b"setup-bytes")
    digest = file_sha256(payload)
    verify_sha256(payload, digest)
    try:
        verify_sha256(payload, "0" * 64)
    except FastAggError as exc:
        assert "не сошлась" in str(exc)
    else:
        raise AssertionError("bad hash")
    data = tmp_path / "data"
    data.mkdir()
    (data / "roles.json").write_text("{}", encoding="utf-8")
    (data / "tls").mkdir()
    (data / "tls" / "cert.pem").write_text("cert", encoding="utf-8")
    saved = backup_machine(data, tmp_path / "backup")
    assert "roles.json" in saved and "tls" in saved
    assert version_from_installer_name(payload.name) == "0.7.1+28"
