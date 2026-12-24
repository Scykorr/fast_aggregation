"""Сводка кластера, скан /hello, замер канала и контекст одного запроса."""

from __future__ import annotations

from fast_aggregation.cluster.health import network_factor
from fast_aggregation.cluster.ladder import choose_parallel
from fast_aggregation.cluster.netwatch import fitting_context, parse_nvidia_apps, parse_ping
from fast_aggregation.discovery.scan import fetch_hello, probe_host


def test_slots_do_not_cut_the_requested_context():
    picked = choose_parallel(16000, 8192, min_ctx=4096)
    assert picked["parallel"] == 1
    assert picked["ctx"] == 8192
    wide = choose_parallel(30000, 4096, min_ctx=4096)
    assert wide["parallel"] == 1


def test_local_max_context_is_not_the_selected_one():
    assert fitting_context(4000, 800, 4096, 12000) > 4096


def test_ping_unavailable_is_not_invented():
    assert parse_ping("Request timed out.")["available"] is False
    assert parse_ping("Request timed out.")["detail"] == "ping недоступен"
    sample = parse_ping("4 packets transmitted, 0 received, 100% packet loss")
    assert sample["available"] is False
    ok = parse_ping("rtt min/avg/max/mdev = 0.210/0.430/0.900/0.1 ms\n0% packet loss")
    assert ok["available"] is True
    assert ok["ms"] < 1


def test_planner_does_not_penalize_missing_ping():
    assert network_factor(None, 1000) == 1.0


def test_scan_hello_timeout_is_longer_than_the_old_false_negative():
    import inspect

    assert inspect.signature(probe_host).parameters["http_timeout"].default >= 2.5
    assert inspect.signature(fetch_hello).parameters["timeout"].default >= 2.5


def test_nvidia_apps_parse_pid_and_memory():
    rows = parse_nvidia_apps("4242, llama-server.exe, 14052")
    assert rows == [{"pid": 4242, "name": "llama-server.exe", "vram_mb": 14052}]
