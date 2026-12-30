"""1.1.3: повтор запуска, поздний узел, списки, диагностика и установщик."""

from __future__ import annotations

import time
import zipfile
from io import BytesIO
from pathlib import Path

from fast_aggregation.cluster.program_update import find_light_installer, local_installer
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError, RuntimeError_
from fast_aggregation.node.service import NodeService, NodeSettings
from tests.helpers import gpu, machine

ROOT = Path(__file__).resolve().parents[1]
HEALTH = "llama-server не ответил на /health. Причина: процесс завершился, код выхода 1"


def _service(tmp_path: Path) -> CoordinatorService:
    return CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)


def _remember(service: CoordinatorService, model: str) -> None:
    service.phase = "error"
    service._persisted_llm = {
        "model_path": model,
        "hf_repo": None,
        "ctx_size": 512,
        "parallel": 1,
        "allow_cpu": False,
        "reserve_mb": 512,
        "moe": False,
        "tune": False,
    }


def test_transient_restore_retries_and_missing_file_gives_up(tmp_path: Path):
    service = _service(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    _remember(service, str(model))
    service.registry.upsert_details("n1", name="DOD-VC", host="10.32.237.73", http_port=9, rpc_port=50052)
    calls = []

    def fail(**_kwargs):
        calls.append(1)
        raise FastAggError(HEALTH)

    service.start_cluster = fail
    service.restore_once()
    assert calls == [1]
    assert getattr(service, "_llm_restore_give_up", False) is False
    assert getattr(service, "_watch_stopped", False) is False
    service.restore_once()
    assert calls == [1]
    service._restore_not_before = 0
    service.restore_once()
    assert calls == [1, 1]

    fatal = _service(tmp_path / "fatal")
    _remember(fatal, str(tmp_path / "missing.gguf"))
    fatal.registry.upsert_details("n1", name="DOD-VC", host="10.32.237.73", http_port=9, rpc_port=50052)
    fatal.restore_once()
    assert fatal._llm_restore_give_up is True
    assert "не найден" in fatal._llm_restore_error

    ot = _service(tmp_path / "ot")
    _remember(ot, str(model))
    ot.registry.upsert_details("n1", name="DOD-VC", host="10.32.237.73", http_port=9, rpc_port=50052)
    ot._ot_retried = True

    def ot_fail(**_kwargs):
        raise FastAggError('error while handling argument "-ot": unknown buffer type RPC0')

    ot.start_cluster = ot_fail
    ot.restore_once()
    assert ot._llm_restore_give_up is True
    assert ot._watch_stopped is True


def test_missing_node_then_node_appears(tmp_path: Path):
    service = _service(tmp_path)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    _remember(service, str(model))
    service.restore_once()
    assert service._llm_restore_error == "Ждём появления узла"
    assert getattr(service, "_llm_restore_give_up", False) is False
    service.registry.upsert_details("n1", name="DOD-VC", host="10.32.237.73", http_port=9, rpc_port=50052)
    seen = []

    def start(**kwargs):
        seen.append(kwargs["model_path"])
        service.phase = "running"

    service.start_cluster = start
    service._resume_after_node("DOD-VC")
    assert seen == [str(model)]
    assert service.phase == "running"


def test_watchdog_does_not_count_a_silent_node(tmp_path: Path):
    service = _service(tmp_path)
    service.phase = "running"
    service.registry.upsert_details(
        "n1",
        name="DOD-VC",
        host="10.32.237.73",
        http_port=9,
        rpc_port=50052,
        now=time.time() - 1000,
    )

    class Dead:
        def running(self):
            return False

    service.engine = Dead()
    service._watchdog()
    service._watchdog()
    assert getattr(service, "_watch_attempts", 0) == 0
    assert getattr(service, "_watch_stopped", False) is False
    assert "не считается" in service._watch_banner


def test_models_fetch_keeps_the_previous_list():
    html = (ROOT / "src" / "fast_aggregation" / "web" / "index.html").read_text(encoding="utf-8")
    guard = html.index("if (!files.ok)")
    assign = html.index("models = body.models || []")
    assert guard < assign
    assert 'showFetchError("#models-error"' in html
    assert 'showFetchError("#nodes-error"' in html
    assert 'showFetchError("#overview-error"' in html
    assert "http://" not in html and "https://" not in html


def test_diagnostics_zip_includes_program_logs(tmp_path: Path, monkeypatch):
    logs = tmp_path / "applogs"
    logs.mkdir()
    (logs / "coordinator.log").write_text("coord-marker", encoding="utf-8")
    (logs / "node.log").write_text("node-marker", encoding="utf-8")
    monkeypatch.setattr("fast_aggregation.instance.log_dir", lambda: logs)
    service = _service(tmp_path / "data")
    blob = service.diagnostics_zip()
    archive = zipfile.ZipFile(BytesIO(blob))
    names = set(archive.namelist())
    assert "program-logs/coordinator.log" in names
    assert "program-logs/node.log" in names
    assert "coord-marker" in archive.read("program-logs/coordinator.log").decode("utf-8")
    assert "node-marker" in archive.read("program-logs/node.log").decode("utf-8")


def test_installer_search_and_setup_copies_itself(tmp_path: Path):
    updates = tmp_path / "updates"
    updates.mkdir()
    old = updates / "fastagg-setup-1.1.2-b46.exe"
    new = updates / "fastagg-setup-1.1.3-b47.exe"
    cuda = updates / "fastagg-setup-cuda-1.1.3-b47.exe"
    previous = updates / "previous.exe"
    for path in (old, new, cuda, previous):
        path.write_bytes(b"MZ")
    newer = new.stat().st_mtime + 50
    import os

    os.utime(old, (newer, newer))
    home = tmp_path / "home"
    home.mkdir()
    assert local_installer(updates) == old
    assert find_light_installer(tmp_path, home=home) == new
    downloads = home / "Downloads"
    downloads.mkdir()
    fresh = downloads / "fastagg-setup-1.1.3-b48.exe"
    fresh.write_bytes(b"MZ")
    assert find_light_installer(tmp_path, home=home).name == fresh.name
    quiet = tmp_path / "quiet-home"
    quiet.mkdir()
    assert find_light_installer(tmp_path / "empty", home=quiet) is None
    iss = (ROOT / "packaging" / "fastagg.iss").read_text(encoding="utf-8")
    assert '{srcexe}' in iss
    assert r"{%USERPROFILE}\.fast_aggregation\updates" in iss
    assert "uninsneveruninstall" in iss
    workflow = (ROOT / ".github" / "workflows" / "windows-installer.yml").read_text(encoding="utf-8")
    assert "cuda-12.4" in workflow
    assert "github.ref_type == 'tag'" not in workflow
    assert "inputs.cuda" in workflow
    assert "cuda-v*" in workflow
    assert "refs/tags/cuda-v" in workflow
    assert "publish-cuda" in workflow
    release = (ROOT / ".github" / "workflows" / "release-installer.yml").read_text(encoding="utf-8")
    assert 'tags:' in release and '"v*"' in release
    assert "cuda-v*" not in release
    assert "pick_installer.py" in release
    assert "fastagg-setup-cuda" in workflow
    notes = (ROOT / "packaging" / "release-notes.md").read_text(encoding="utf-8")
    assert "установщик CUDA" in notes
    assert "CUDA и Android в этот выпуск не входят" not in notes
    assert "packaging\\fastagg.iss" in workflow
    android = (ROOT / ".github" / "workflows" / "android-apk.yml").read_text(encoding="utf-8")
    assert "if: false" in android


def test_missing_cuda_archive_falls_back_to_cpu(tmp_path: Path):
    folder = tmp_path / "cpu"
    folder.mkdir()
    (folder / "ggml-rpc-server.exe").write_bytes(b"rpc")
    seen = []

    def fetcher(_release, backend):
        seen.append(backend)
        if backend == "cuda":
            raise RuntimeError_("Для этой машины нужны архивы llama.cpp")
        return folder

    class Proc:
        def __init__(self, argv, cwd, log_path):
            self.args = argv
            self.env = None
            self._running = False

        def start(self):
            self._running = True

        def running(self):
            return self._running

        def stop(self, timeout=8):
            del timeout
            self._running = False

        def tail(self, limit=80):
            del limit
            return []

        def exit_code(self):
            return None

        def pid(self):
            return 4

    service = NodeService(
        NodeSettings(
            node_id="local-1",
            name="DOD-VC",
            http_port=47000,
            rpc_port=50052,
            advertise_host="10.32.237.73",
            data_dir=tmp_path,
            preferred_backend="cuda",
        ),
        prober=lambda: machine(os_name="Windows", gpus=[gpu()]),
        runtime_fetcher=fetcher,
        process_factory=lambda argv, cwd, log_path: Proc(argv, cwd, log_path),
        port_ready=lambda _port: True,
    )
    view = service.start_rpc("b12359", "cuda")
    assert seen == ["cuda", "cpu"]
    assert view["backend"] == "cpu"
    assert "CPU" in (service.rpc_error or "")
    assert service.describe()["rpc"]["running"] is True
