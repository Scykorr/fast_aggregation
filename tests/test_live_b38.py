"""Живые операции 1.0 на смеси 16 ГиБ, 4 ГиБ, CPU и телефона."""

import io
import json
import os
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

from fastapi.testclient import TestClient

from fast_aggregation.cluster.launch_extras import warmup_plan
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.coordinator.app import create_coordinator_app
from fast_aggregation.coordinator.live import (
    ask_slots,
    diagnose_live,
    download_catalog,
    enforce_quota,
    probe_rag,
    record_metrics,
    restore_backup,
    save_rag_url,
    set_quota,
    start_model_slot,
    stop_model_slot,
    telegram_tick,
    transcribe,
)
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.errors import FastAggError
from fast_aggregation.runtime.commands import llama_server_argv
from tests.helpers import gpu, machine


class _Proc:
    def __init__(self, argv, cwd, log_path):
        self.argv = list(argv)
        self.cwd = cwd
        self.log_path = log_path
        self.started = False

    def start(self):
        self.started = True

    def stop(self, timeout=8):
        self.started = False

    def running(self):
        return self.started


class _Body:
    def __init__(self, payload: bytes):
        self.status_code = 200
        self.headers = {"content-length": str(len(payload))}
        self._payload = payload

    def iter_bytes(self, _chunk):
        yield self._payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _service(tmp_path) -> CoordinatorService:
    return CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)


def _seed(service: CoordinatorService) -> None:
    service.registry.upsert_details(
        "strong",
        name="strong-pc",
        host="10.0.0.2",
        http_port=47000,
        rpc_port=50052,
        resources=machine(gpus=[gpu(name="5060", free=16000, total=16000)], ram=32000),
        version="1.0.0",
    )
    service.registry.upsert_details(
        "weak",
        name="laptop",
        host="10.0.0.3",
        http_port=47000,
        rpc_port=50052,
        resources=machine(gpus=[gpu(name="3050", free=3500, total=4096)], ram=16000),
        version="1.0.0",
    )
    service.registry.upsert_details(
        "cpu",
        name="cpu-box",
        host="10.0.0.4",
        http_port=47000,
        rpc_port=50052,
        resources=machine(gpus=[], cuda=False, ram=16000),
        version="1.0.0",
    )
    phone = machine(os_name="Android", gpus=[], cuda=False, ram=6000)
    phone.device_class = "phone"
    service.registry.upsert_details(
        "phone",
        name="pixel",
        host="10.0.0.5",
        http_port=47000,
        rpc_port=50052,
        resources=phone,
        version="1.0.0",
    )


def test_slots_follow_real_cards_and_a_miss_does_not_drop_the_rest(tmp_path, monkeypatch):
    service = _service(tmp_path)
    _seed(service)
    made = []

    def factory(argv, cwd, log_path):
        proc = _Proc(argv, cwd, log_path)
        made.append(proc)
        return proc

    service._process_factory = factory
    small = tmp_path / "tiny.gguf"
    small.write_bytes(b"x")
    os.truncate(small, 2000 * 1024 * 1024)
    big = tmp_path / "big.gguf"
    big.write_bytes(b"x")
    os.truncate(big, 12000 * 1024 * 1024)
    huge = tmp_path / "huge.gguf"
    huge.write_bytes(b"x")
    os.truncate(huge, 20000 * 1024 * 1024)
    first = start_model_slot(service, "tiny.gguf", str(small))
    assert first["slots"][0]["node"].startswith("laptop")
    assert any("10.0.0.3:50052" in arg for arg in made[0].argv)
    second = start_model_slot(service, "big.gguf", str(big))
    assert any(slot["name"] == "big.gguf" and slot["node"].startswith("strong-pc") for slot in second["slots"])
    try:
        start_model_slot(service, "huge.gguf", str(huge))
        raised = False
    except FastAggError as exc:
        raised = True
        assert "не запускается" in str(exc)
    assert raised
    assert len(service._model_slots) == 2
    assert any("только CPU" in note for note in second["plan"]["notes"])
    assert any("телефон" in note for note in second["plan"]["notes"])
    stopped = stop_model_slot(service, "tiny.gguf")
    assert all(slot["name"] != "tiny.gguf" for slot in stopped["slots"])
    monkeypatch.setattr("fast_aggregation.coordinator.live.probe_host", lambda host, port: (True, "open"))
    report = diagnose_live(service, "laptop")
    assert report["host"] == "10.0.0.3"
    assert "10.32.237.50" not in json.dumps(report, ensure_ascii=False)
    assert "слабая карта" in " ".join(report["notes"])


def test_catalog_download_skips_cpu_and_phone(tmp_path):
    service = _service(tmp_path)
    _seed(service)
    uploaded = []

    def opener(method, url, **kwargs):
        return _Body(b"GGUF")

    def upload(host, port, path, digest, on_progress=None):
        uploaded.append(host)

    service._catalog_opener = opener
    service.client.upload_model = upload
    service.models_dir = tmp_path / "models"
    job = download_catalog(service, "bge-m3-q8")
    for _ in range(50):
        if service._catalog_job.get("status") in {"done", "error"}:
            break
        time.sleep(0.05)
    assert service._catalog_job["status"] == "done"
    assert (service.models_dir / "bge-m3-Q8_0.gguf").is_file()
    assert "10.0.0.4" not in uploaded
    assert "10.0.0.5" not in uploaded
    assert "10.0.0.2" in uploaded
    assert job["status"] == "running" or service._catalog_job["status"] == "done"


def test_admin_login_from_a_lan_address_and_user_rights(tmp_path):
    service = _service(tmp_path)
    app = create_coordinator_app(service)
    with TestClient(app, client=("10.32.237.25", 50000)) as client:
        assert client.get("/api/state").status_code == 200
        service.set_auth_enabled(True)
        denied = client.get("/api/state")
        assert denied.status_code == 401
        login = client.post("/api/login", json={"name": "admin", "password": "admin"})
        assert login.status_code == 200
        assert client.get("/api/state").status_code == 200
        created = client.post("/api/admin/users", json={"name": "mira", "password": "secret", "role": "user"})
        assert created.status_code == 200
        assert any(row["name"] == "mira" for row in created.json()["users"])
        client.post("/api/account/password", json={"name": "admin", "old": "admin", "new": "new-secret"})
        blocked = client.delete("/api/admin/users/admin")
        assert blocked.status_code == 400
    with TestClient(app, client=("10.32.237.25", 50000)) as client:
        assert client.post("/api/login", json={"name": "admin", "password": "admin"}).status_code == 401
        user = client.post("/api/login", json={"name": "mira", "password": "secret"})
        assert user.status_code == 200
        forbidden = client.post("/api/admin/users", json={"name": "other", "password": "x", "role": "user"})
        assert forbidden.status_code == 403
        off = client.post("/api/login", json={"name": "mira", "password": "secret"})
        assert off.status_code == 200


def test_restore_metrics_rag_and_quota(tmp_path, monkeypatch):
    service = _service(tmp_path)
    _seed(service)
    record_metrics(service)
    again = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=tmp_path, node=None, background=False)
    assert again._metrics
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as archive:
        archive.writestr("manifest.json", "{}")
        archive.writestr("prompts.json", json.dumps([{"title": "код", "text": "Пиши коротко"}], ensure_ascii=False))
    restored = restore_backup(service, blob.getvalue())
    assert restored["restart"] is False
    assert "подхвачены" in restored["detail"]
    assert "prompts.json" in restored["applied"]
    bad = io.BytesIO()
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("secrets.txt", "no")
    try:
        restore_backup(service, bad.getvalue())
        failed = False
    except FastAggError:
        failed = True
    assert failed

    class Response:
        status_code = 200

    monkeypatch.setattr("httpx.get", lambda *args, **kwargs: Response())
    save_rag_url(service, "http://10.0.0.9:8080")
    probed = probe_rag(service)
    assert probed["alive"] is True
    set_quota(service, "user", "mira", 1, 10)
    assert enforce_quota(service, "mira", 4) == ""
    assert "исчерпан" in enforce_quota(service, "mira", 4)
    rows = warmup_plan([{"name": "pixel", "skip": "телефон не прогревается: мало памяти, остальные узлы готовятся дальше"}])
    assert "телефон" in rows[0]["status"]


def test_tools_image_whisper_side_lora_prompts_and_telegram(tmp_path):
    service = _service(tmp_path)
    _seed(service)
    captured = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            captured["body"] = self.rfile.read(length)
            payload = (
                b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"cluster_status","arguments":"{}"}}]}}]}\n\n'
                b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    service.phase = "running"
    service.engine_port = port
    service._launch = {"model_path": str(tmp_path / "local.gguf"), "jinja": True}
    app = create_coordinator_app(service)
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "local",
                "messages": [{"role": "user", "content": "статус"}],
                "tools": [{"type": "function", "function": {"name": "cluster_status"}}],
            },
        )
        assert response.status_code == 200
        assert b"cluster_status" in captured["body"]
        assert b"tool_calls" in response.content
        picture = client.post(
            "/v1/chat/completions",
            json={"model": "local", "messages": [{"role": "user", "content": [{"type": "text", "text": "что на фото"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,aa"}}]}]},
        )
        assert picture.status_code == 200
    argv = llama_server_argv("llama-server", service.plan or __import__("fast_aggregation.models", fromlist=["PlacementPlan"]).PlacementPlan(devices=[]), model_path="model.gguf", hf_repo=None, port=18080, enable_jinja=True, mmproj_path="mmproj.gguf", lora_path="adapter.gguf", lora_scale=0.5)
    assert "--jinja" in argv
    assert "--mmproj" in argv
    assert "--lora" in argv
    weak = _service(tmp_path / "weak")
    phone = machine(os_name="Android", gpus=[], cuda=False, ram=2000)
    phone.device_class = "phone"
    weak.registry.upsert_details("phone", name="pixel", host="10.0.0.5", http_port=47000, rpc_port=50052, resources=phone, version="1.0.0")
    weak.phase = "running"
    weak._launch = {"model_path": "x.gguf"}
    weak_app = create_coordinator_app(weak)
    with TestClient(weak_app) as client:
        refused = client.post(
            "/v1/chat/completions",
            json={"model": "local", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,aa"}}]}]},
        )
        assert refused.status_code == 400
        assert "VRAM" in refused.json()["detail"] or "картин" in refused.json()["detail"]
    try:
        transcribe(weak, b"audio", "ru")
        heard = True
    except FastAggError as exc:
        heard = False
        assert "распознаван" in str(exc).lower() or "памят" in str(exc).lower()
    assert heard is False
    service._transcriber = lambda audio, lang: "привет"
    assert transcribe(service, b"wav", "ru")["text"] == "привет"
    service._compare_runner = lambda name, prompt: {"text": name + ":" + prompt, "seconds": 0.2}
    compared = ask_slots(service, "вопрос", "big.gguf", "tiny.gguf")
    assert compared["left"]["text"].startswith("big.gguf")
    assert compared["right"]["seconds"] == 0.2
    folder = tmp_path / "models"
    folder.mkdir()
    (folder / "style.lora").write_bytes(b"lora")
    service.models_dir = folder
    from fast_aggregation.coordinator.live import lora_list, save_prompt

    assert any(path.endswith("style.lora") for path in lora_list(service))
    save_prompt(service, "код", "Пиши коротко")
    with TestClient(app) as client:
        saved = client.post("/api/chats", json={"chats": [{"id": "1", "title": "Общий", "shared": True, "messages": []}]})
        assert saved.status_code == 200
        listed = client.get("/api/chats")
        assert listed.json()["chats"][0]["shared"] is True
        prompts = client.get("/api/prompts")
        assert prompts.json()["prompts"][0]["title"] == "код"

    calls = []

    def opener(method, url, **kwargs):
        if method == "GET":
            raise OSError("offline")
        calls.append(url)
        class Ok:
            status_code = 200
            def json(self):
                return {"ok": True}
        return Ok()

    service._telegram_opener = opener
    from fast_aggregation.coordinator.live import save_telegram

    save_telegram(service, False, "", [])
    assert telegram_tick(service)["detail"] == "Бот выключен"
    service._telegram_opener = opener
    (service.data_dir / "telegram.json").write_text(json.dumps({"enabled": True, "token": "token", "allowed": ["anton"]}), encoding="utf-8")
    silent = telegram_tick(service)
    assert silent["ok"] is False
    assert calls == []

    def online(method, url, **kwargs):
        calls.append((method, kwargs.get("json")))
        class Ok:
            status_code = 200
            def json(self):
                if method == "GET":
                    return {"result": [{"update_id": 1, "message": {"text": "/status", "chat": {"id": 7}, "from": {"username": "anton"}}}, {"update_id": 2, "message": {"text": "привет", "chat": {"id": 8}, "from": {"username": "stranger"}}}]}
                return {"ok": True}
        return Ok()

    service._telegram_opener = online
    service._bot_reply = lambda text: "ответ"
    heard_bot = telegram_tick(service)
    assert heard_bot["ok"] is True
    sent = [item for item in calls if item[0] == "POST"]
    assert len(sent) == 1
    assert "Кластер" in sent[0][1]["text"]
    server.shutdown()
