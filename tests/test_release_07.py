"""Выпуск 0.7.0: роли, папки, докачка, интерфейс, установщик."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

from fast_aggregation.bindpick import Adapter, choose_fastest_for_nodes
from fast_aggregation.cluster.fetchfile import download_resume
from fast_aggregation.cluster.identity import node_label, resolve_node
from fast_aggregation.cluster.modelfolders import candidate_dirs, find_gguf
from fast_aggregation.cluster.program_update import choose_update_source, silent_install_argv
from fast_aggregation.cluster.roles import other_role_vram_mb
from fast_aggregation.models import ClusterNode


def _node(node_id: str, name: str, host: str) -> ClusterNode:
    return ClusterNode(node_id, name, host, 47000, 50052, True, None)


def test_user_never_needs_the_uuid_to_pick_a_node():
    nodes = [
        _node("abc123", "DOD-VC", "10.32.237.73"),
        _node("def456", "DOD-TC1", "10.32.237.50"),
    ]
    assert resolve_node(nodes, "10.32.237.73").node_id == "abc123"
    assert resolve_node(nodes, "DOD-TC1").node_id == "def456"
    assert resolve_node(nodes, "abc123").name == "DOD-VC"
    assert "abc123" not in node_label("DOD-VC", "10.32.237.73", "abc123")


def test_running_gpu_role_is_subtracted_and_cpu_role_is_not():
    roles = {
        "embedding": {
            "role": "embedding",
            "node_id": "desk",
            "status": "up",
            "argv": ["-ngl", "99"],
            "need_mb": 1400,
        },
        "idle-cpu": {
            "role": "rerank",
            "node_id": "desk",
            "status": "up",
            "argv": ["-ngl", "0"],
            "need_mb": 1200,
        },
    }
    assert other_role_vram_mb(roles, "desk", "rerank") == 1400
    assert other_role_vram_mb(roles, "desk", "embedding") == 0


def test_gguf_is_found_by_name_in_any_known_folder(tmp_path: Path):
    extra = tmp_path / "elsewhere"
    extra.mkdir()
    (extra / "bge-m3-Q8_0.gguf").write_bytes(b"GGUF")
    folders = candidate_dirs(tmp_path / "data", [], [extra])
    found = find_gguf(folders, "bge-m3-Q8_0.gguf")
    assert found == extra / "bge-m3-Q8_0.gguf"


def test_download_progress_counts_the_resumed_part(tmp_path: Path):
    from fast_aggregation.cluster.fetchfile import download_resume
    from fast_aggregation.errors import FastAggError

    class Response:
        status_code = 206
        headers = {"content-range": "bytes 4-9/10", "content-length": "6"}

        def iter_bytes(self, size):
            del size
            yield b"abcdef"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def opener(method, url, headers=None, timeout=None, follow_redirects=True, trust_env=False):
        assert headers["Range"] == "bytes=4-"
        return Response()

    dest = tmp_path / "setup.exe"
    part = Path(str(dest) + ".part")
    part.write_bytes(b"0123")
    seen = []
    download_resume("http://127.0.0.1/setup.exe", dest, opener=opener, on_progress=lambda done, total: seen.append((done, total)))
    assert seen[0] == (4, 10)
    assert seen[-1] == (10, 10)
    assert dest.read_bytes() == b"0123abcdef"

    def stop():
        return True

    part.write_bytes(b"0123")
    try:
        download_resume("http://127.0.0.1/setup.exe", dest, opener=opener, cancelled=stop)
    except FastAggError as exc:
        assert "отменено" in str(exc)
    else:
        raise AssertionError("скачивание должно было остановиться")
    assert part.read_bytes() == b"0123"


def test_download_resumes_with_range(tmp_path: Path):
    payload = b"abcdefghijklmnopqrstuvwxyz"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            header = self.headers.get("Range")
            if header and header.startswith("bytes="):
                start = int(header.split("=", 1)[1].split("-", 1)[0])
                body = payload[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
            else:
                body = payload
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        dest = tmp_path / "model.gguf"
        part = Path(str(dest) + ".part")
        part.write_bytes(payload[:4])
        download_resume(f"http://127.0.0.1:{port}/model.gguf", dest, opener=httpx.stream)
        assert dest.read_bytes() == payload
    finally:
        server.shutdown()


def test_update_prefers_a_local_installer_and_stays_silent(tmp_path: Path):
    installer = tmp_path / "fastagg-setup-0.7.0-b26.exe"
    installer.write_bytes(b"setup")
    choice = choose_update_source(local=installer, lan_url="http://10.32.237.25:47080/updates/setup.exe", online=False)
    assert choice["source"] == "file"
    assert silent_install_argv(installer)[1:] == ["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"]
    offline = choose_update_source(local=None, lan_url="", online=False)
    assert offline["source"] == "none"


def test_pre_release_with_installer_beats_older_stable():
    from fast_aggregation.cluster.program_update import select_installer_release

    chosen = select_installer_release([
        {
            "draft": False,
            "prerelease": False,
            "tag_name": "v0.7.0",
            "assets": [{"name": "fastagg-setup-0.7.0-b26.exe", "browser_download_url": "https://example.invalid/old"}],
        },
        {
            "draft": False,
            "prerelease": True,
            "tag_name": "v0.7.1",
            "assets": [{"name": "fastagg-setup-0.7.1-b28.exe", "browser_download_url": "https://example.invalid/pre"}],
        },
        {
            "draft": True,
            "prerelease": True,
            "tag_name": "v9.9.9",
            "assets": [{"name": "fastagg-setup-9.9.9.exe", "browser_download_url": "https://example.invalid/draft"}],
        },
    ])
    assert chosen["url"] == "https://example.invalid/pre"
    assert chosen["prerelease"] is True


def test_unreachable_reasons():
    from fast_aggregation.cluster.reach import explain_unreachable, firewall_command
    from fast_aggregation.cluster.diagnostics import redact

    assert explain_unreachable(ping_ok=False, tcp="timeout")["code"] == "network"
    assert explain_unreachable(ping_ok=True, tcp="timeout")["code"] == "firewall"
    assert explain_unreachable(ping_ok=True, tcp="refused")["code"] == "down"
    assert explain_unreachable(ping_ok=True, tcp="open", version_mismatch=True)["code"] == "version"
    assert "47000" in firewall_command()
    assert "secret" not in redact('{"token": "secret-value", "ok": true}')
    assert "***" in redact("Authorization: Bearer secret-value")


def test_chats_stay_on_the_coordinator_and_diagnostics_hide_the_token(tmp_path):
    import io
    import zipfile

    from fast_aggregation.cluster.registry import NodeRegistry
    from fast_aggregation.coordinator.service import CoordinatorService

    service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    service.save_chats([{"id": "1", "title": "Диалог", "messages": [{"role": "user", "content": "привет"}]}])
    assert service.chats_view()[0]["messages"][0]["content"] == "привет"
    (tmp_path / "coordinator.json").write_text('{"token": "secret-value"}', encoding="utf-8")
    with zipfile.ZipFile(io.BytesIO(service.diagnostics_zip())) as archive:
        text = archive.read("coordinator/coordinator.json").decode("utf-8")
    assert "secret-value" not in text
    remote = service.fix_firewall("10.32.237.50")
    assert remote["applied"] is False
    assert "netsh" in remote["command"]


def test_github_release_picks_the_small_installer(monkeypatch):
    from fast_aggregation.cluster.program_update import github_small_installer_url

    class Response:
        status_code = 200

        def json(self):
            return {
                "assets": [
                    {"name": "fastagg-setup-cuda-0.7.0-b26.exe", "browser_download_url": "https://example.invalid/cuda"},
                    {"name": "fastagg-setup-0.7.0-b26.exe", "browser_download_url": "https://example.invalid/small"},
                ]
            }

    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: Response())
    assert github_small_installer_url() == "https://example.invalid/small"


def test_fastest_interface_that_sees_the_nodes_wins():
    slow = Adapter("Ethernet", "192.168.1.10", speed=100)
    direct = Adapter("Link", "10.32.237.25", speed=2500)
    vpn = Adapter("WireGuard", "10.8.0.2", vpn=True, speed=10000)
    chosen = choose_fastest_for_nodes([slow, direct, vpn], ["10.32.237.73", "10.32.237.50"])
    assert chosen is not None
    assert chosen.ip == "10.32.237.25"
