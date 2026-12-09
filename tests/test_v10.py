"""Выпуск 1.0: вход, каталог, прогрев, черновик, диагностика и лимиты."""

import time

from fast_aggregation.cluster.accounts import authenticate, hash_password, reset_admin, verify_password
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.cluster.v10 import (
    catalog_with_fit,
    check_limit,
    diagnose_node,
    downsample,
    find_mmproj,
    slot_plan,
    telegram_status,
    tool_stream,
)
from fast_aggregation.coordinator.service import CoordinatorService


def test_default_admin_password_and_reset(tmp_path):
    stored = hash_password("admin")
    assert verify_password("admin", stored)
    assert not verify_password("other", stored)
    reset_admin(tmp_path / "accounts.json", "secret")
    from fast_aggregation.cluster.accounts import load_accounts

    rows = load_accounts(tmp_path / "accounts.json")
    assert authenticate(rows, "admin", "secret")["role"] == "admin"
    assert authenticate(rows, "admin", "admin") is None


def test_wizard_names_the_firewall_and_catalog_fits():
    verdict = diagnose_node({"ping_ok": False, "ports": {"47000": "timeout"}, "http_port": 47000, "local": False, "link_mbps": 100, "service_running": False})
    assert "ping" in verdict["verdict"]
    assert any("netsh" in line for line in verdict["fixes"])
    assert verdict["local_fix"] is False
    rows = catalog_with_fit(1000)
    assert any(item["kind"] == "embedding" and item["fits"] for item in rows)
    assert any(item["kind"] == "chat" and not item["fits"] for item in rows)


def test_slots_tools_limits_and_graphs():
    plan = slot_plan([{"name": "a.gguf", "need_mib": 9000, "node": "DOD-VC"}, {"name": "b.gguf", "need_mib": 9000, "node": "DOD-TC1"}], 16000)
    assert plan["fits"] is False
    chunk = tool_stream("weather", "{\"city\":\"MSK\"}")
    assert "tool_calls" in chunk[0]
    assert check_limit({"requests": 3, "tokens": 10}, {"requests_per_day": 3, "tokens_per_day": 100})
    assert downsample([{"n": i} for i in range(1000)], limit=10).__len__() == 10
    assert telegram_status(False, False)["detail"] == "Бот выключен"
    assert telegram_status(True, False)["ok"] is False


def test_prewarm_starts_and_draft_comparison_reports_speedup(tmp_path):
    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    seen = []
    service._prewarm_runner = lambda path: seen.append(path)
    service._start_prewarm("D:/models/qwen.gguf")
    for _ in range(20):
        if seen:
            break
        time.sleep(0.05)
    assert seen == ["D:/models/qwen.gguf"]
    service._draft_measure = lambda with_draft: {"generation_tps": 40 if with_draft else 20, "ttft_ms": 100}
    compared = service.compare_draft("draft.gguf")
    assert compared["speedup"] == 2.0
    assert compared["with"]["generation_tps"] == 40


def test_mmproj_pair_is_found_beside_the_model(tmp_path):
    (tmp_path / "qwen-mmproj-f16.gguf").write_bytes(b"mm")
    assert find_mmproj(str(tmp_path / "qwen-7b-q4.gguf"), [str(tmp_path)]).endswith("qwen-mmproj-f16.gguf")
