"""b69: встроенный узел не убивает llama-server координатора, дубль порта всё ещё снимается."""

from __future__ import annotations

import os
from pathlib import Path

from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.node.service import NodeService, NodeSettings
from fast_aggregation.runtime.supervisor import reconcile_processes


def _roots(tmp_path: Path) -> tuple[Path, str, str]:
    root = tmp_path / "runtimes"
    root.mkdir()
    return root, str(root / "llama-server.exe"), str(root / "ggml-rpc-server.exe")


def test_loading_engine_without_a_port_is_not_killed(tmp_path: Path):
    root, llama, rpc = _roots(tmp_path)
    seen = [
        {"pid": 50, "exe": llama, "argv": ["llama-server", "--model", "qwen"], "ports": [], "ppid": 7, "age_sec": 12},
        {"pid": 20, "exe": rpc, "argv": ["ggml-rpc-server", "--port", "50160"], "ports": [50160], "ppid": 7, "age_sec": 40},
    ]
    expected = [
        {"role": "llm", "pid": 50, "port": 18080},
        {"role": "rpc", "pid": 20, "port": 50160},
        {"role": "agent", "pid": 7, "port": 47080},
    ]
    result = reconcile_processes(expected, seen, roots=[root], parent_pid=7, launching=True, mode="duplicate")
    assert result["stops"] == []

    node = NodeService(
        NodeSettings("desk", "DESKTOP-AKTF4DT", 47080, 50052, "127.0.0.1", tmp_path / "node", release="b12359"),
        prober=lambda: __import__("fast_aggregation.models", fromlist=["MachineResources"]).MachineResources(
            cpu_model="cpu", cpu_threads=4, ram_total_mb=16000, ram_available_mb=8000, os_name="windows", arch="x64"
        ),
    )
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=node, background=False)
    service.phase = "starting"
    service.deploy = {"stage": "load", "label": "", "detail": "", "percent": 10, "nodes": []}
    service.engine = type("E", (), {"pid": lambda self: 50, "running": lambda self: True})()
    service.engine_port = 18080
    killed: list[int] = []
    service._process_kill = killed.append
    service._process_snapshot = lambda: seen
    service.supervise_once()
    node._process_snapshot = lambda: seen
    node._process_kill = killed.append
    node.supervise_once()
    assert killed == []
    assert service._expected_processes()[0]["role"] == "agent" or any(row["role"] == "llm" and row["pid"] == 50 for row in service._expected_processes())


def test_duplicate_aux_on_the_same_port_is_killed_and_rpc_on_another_port_stays(tmp_path: Path):
    root, llama, rpc = _roots(tmp_path)
    seen = [
        {"pid": 1, "exe": llama, "argv": ["llama-server", "--embedding"], "ports": [18081], "ppid": 1, "age_sec": 400},
        {"pid": 2, "exe": llama, "argv": ["llama-server", "--embedding"], "ports": [18081], "ppid": 1, "age_sec": 400},
        {"pid": 3, "exe": llama, "argv": ["llama-server", "--embedding"], "ports": [18081], "ppid": 1, "age_sec": 400},
        {"pid": 8, "exe": rpc, "argv": ["ggml-rpc-server"], "ports": [50052], "ppid": 1, "age_sec": 400},
        {"pid": 9, "exe": rpc, "argv": ["ggml-rpc-server"], "ports": [50160], "ppid": 9, "age_sec": 30},
    ]
    expected = [
        {"role": "embedding", "pid": 1, "port": 18081},
        {"role": "rpc", "pid": 8, "port": 50052},
    ]
    result = reconcile_processes(expected, seen, roots=[root], parent_pid=1, mode="duplicate")
    assert {item["pid"] for item in result["stops"]} == {2, 3}
    assert 8 not in {item["pid"] for item in result["stops"]}
    assert 9 not in {item["pid"] for item in result["stops"]}


def test_old_orphan_is_reported_by_default_and_killed_only_in_enforce(tmp_path: Path):
    root, llama, _rpc = _roots(tmp_path)
    seen = [{"pid": 77, "exe": llama, "argv": ["llama-server"], "ports": [18110], "ppid": 1, "age_sec": 900}]
    quiet = reconcile_processes([], seen, roots=[root], parent_pid=5, mode="duplicate")
    assert quiet["stops"] == []
    assert quiet["reports"] and quiet["reports"][0]["pid"] == 77
    loud = reconcile_processes([], seen, roots=[root], parent_pid=5, mode="enforce")
    assert {item["pid"] for item in loud["stops"]} == {77}
    off = reconcile_processes([], seen, roots=[root], parent_pid=5, mode="off")
    assert off["stops"] == []


def test_young_child_and_launch_are_kept_even_in_enforce(tmp_path: Path):
    root, llama, _rpc = _roots(tmp_path)
    loading = [{"pid": 60, "exe": llama, "argv": ["llama-server"], "ports": [], "ppid": 5, "age_sec": 20}]
    assert reconcile_processes([], loading, roots=[root], parent_pid=5, launching=True, mode="enforce")["stops"] == []
    child = [{"pid": 61, "exe": llama, "argv": ["llama-server"], "ports": [18080], "ppid": 5, "age_sec": 400}]
    kept = reconcile_processes([{"role": "llm", "pid": 10, "port": 18080}], child, roots=[root], parent_pid=5, mode="enforce")
    assert {item["pid"] for item in kept["stops"]} == {61}


def test_foreign_process_and_panel_without_a_port_stay(tmp_path: Path):
    root, _llama, _rpc = _roots(tmp_path)
    seen = [
        {"pid": 99, "exe": str(tmp_path / "other" / "llama-server.exe"), "argv": ["llama-server"], "ports": [18080], "ppid": 1, "age_sec": 999},
        {"pid": 41, "exe": str(tmp_path / "fastagg.exe"), "argv": ["fastagg"], "ports": [], "ppid": 41, "age_sec": 999},
    ]
    result = reconcile_processes([{"role": "agent", "pid": 7, "port": 47080}], seen, roots=[root], parent_pid=7, mode="enforce")
    assert result["stops"] == []


def test_env_switch_and_three_node_rpc_ports(tmp_path: Path, monkeypatch):
    root, llama, rpc = _roots(tmp_path)
    monkeypatch.setenv("FASTAGG_SUPERVISOR", "off")
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    assert service.supervisor_mode() == "off"
    monkeypatch.setenv("FASTAGG_SUPERVISOR", "duplicate")
    seen = [
        {"pid": 10, "exe": llama, "argv": ["llama-server"], "ports": [], "ppid": os.getpid(), "age_sec": 5},
        {"pid": 8, "exe": rpc, "argv": ["ggml-rpc-server"], "ports": [50052], "ppid": os.getpid(), "age_sec": 20},
        {"pid": 18, "exe": rpc, "argv": ["ggml-rpc-server"], "ports": [50053], "ppid": 18, "age_sec": 20},
        {"pid": 28, "exe": rpc, "argv": ["ggml-rpc-server"], "ports": [50054], "ppid": 28, "age_sec": 20},
    ]
    killed: list[int] = []
    service.phase = "starting"
    service.deploy = {"stage": "load"}
    service.engine = type("E", (), {"pid": lambda self: 10, "running": lambda self: True})()
    service._process_kill = killed.append
    service._process_snapshot = lambda: seen
    service._expected_extra = [
        {"role": "rpc", "pid": 8, "port": 50052},
        {"role": "rpc", "pid": 18, "port": 50053},
        {"role": "rpc", "pid": 28, "port": 50054},
    ]
    original = service._expected_processes

    def expected():
        return original() + service._expected_extra

    service._expected_processes = expected
    service.supervise_once()
    assert killed == []
    monkeypatch.delenv("FASTAGG_SUPERVISOR", raising=False)
    saved = service.set_supervisor_mode("enforce")
    assert saved["supervisor"] == "enforce"
    assert "supervisor" in (tmp_path / "roles.json").read_text(encoding="utf-8")


def test_standalone_node_still_kills_its_own_duplicate_and_writes_audit(tmp_path: Path):
    root, llama, _rpc = _roots(tmp_path)
    node = NodeService(
        NodeSettings("heilerin", "heilerin", 47000, 50052, "192.168.1.13", tmp_path / "node", release="b12359"),
        prober=lambda: __import__("tests.helpers", fromlist=["machine"]).machine(),
    )
    node.settings.data_dir = tmp_path
    killed: list[int] = []
    node._process_kill = killed.append
    node._process_snapshot = lambda: [
        {"pid": 1, "exe": llama, "argv": ["llama-server", "--embedding"], "ports": [18081], "ppid": 9, "age_sec": 400},
        {"pid": 2, "exe": llama, "argv": ["llama-server", "--embedding"], "ports": [18081], "ppid": 9, "age_sec": 400},
    ]
    node._process = type("R", (), {"running": lambda self: True, "pid": lambda self: 8})()
    node._aux = {"embedding": {"process": type("A", (), {"running": lambda self: True, "pid": lambda self: 1})(), "port": 18081}}
    node.supervise_once()
    assert killed == [2]
    audit = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert "дубль на порту" in audit and "pid 2" in audit


def test_weak_single_machine_and_rag_run_are_not_restarted(tmp_path: Path):
    from fast_aggregation.cluster.ladder import walk_ladder

    card = walk_ladder(weight_mb=4800, kv_f16_mb=1600, base_ctx=8192, ctx=8192, cache="f16", free_mb=3800, min_ctx=8192, ram_mb=16000)
    assert card["ctx_size"] >= 4096
    assert card["cache_type"] != "q4_0"
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.phase = "running"
    service.engine = type("E", (), {"pid": lambda self: 15, "running": lambda self: True})()
    service.engine_port = 18080
    service._launch = {"model_path": "Qwen3-8B-Q4_K_M.gguf", "ctx_size": 8192, "cache_type": "f16"}
    service.begin_run(600)
    service.set_requirements(8192)
    killed: list[int] = []
    service._process_kill = killed.append
    root, llama, _rpc = _roots(tmp_path)
    service._process_snapshot = lambda: [
        {"pid": 15, "exe": llama, "argv": ["llama-server"], "ports": [], "ppid": os.getpid(), "age_sec": 8}
    ]
    service.supervise_once()
    assert killed == []
    assert service._launch["ctx_size"] == 8192
    assert service._client_min_ctx() == 8192
    service.end_run()
