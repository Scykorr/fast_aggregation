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
