"""HTTP координатора: дашборд, реестр и прокси OpenAI API к llama-server."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from fast_aggregation.constants import DEFAULT_VRAM_RESERVE_MB
from fast_aggregation.coordinator.service import CoordinatorService
from fast_aggregation.discovery.udp import DiscoveryService
from fast_aggregation.errors import FastAggError
from fast_aggregation.node.app import AuxStartBody, AuxStopBody, RpcStartBody

_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"


class ManualNodeBody(BaseModel):
    address: str = Field(min_length=1)


class RolePrepareBody(BaseModel):
    role: str = Field(min_length=1)
    node_id: str = ""
    device: str = ""


class AdapterBody(BaseModel):
    ip: str = Field(min_length=1)


class ProgramUpdateBody(BaseModel):
    url: str = ""


class StartBody(BaseModel):
    model_path: str | None = None
    hf_repo: str | None = None
    ctx_size: int | None = None
    parallel: int = 1
    allow_cpu: bool = False
    reserve_mb: int = DEFAULT_VRAM_RESERVE_MB
    cache_type: str = "f16"
    placement: str = "auto"
    slot_save_path: str = ""
    restart: bool = False
    draft_path: str = ""
    lora_path: str = ""
    lora_scale: float | None = None
    jinja: bool = False
    moe: bool | None = None
    tune: bool = False
    disable_thinking: bool = False
    think_mode: str = ""


class PairBody(BaseModel):
    code: str = Field(min_length=1)
    node_id: str = ""
    name: str = ""
    advertise_host: str = ""
    http_port: int = 0
    rpc_port: int = 0
    cert_pem: str = ""


class LimitsBody(BaseModel):
    excluded: bool = False
    max_temp_c: float | None = None
    min_battery_percent: float | None = None
    memory_reserve_mb: int | None = None
    memory_cap_mb: int | None = None
    max_vram_gb: float | None = None


class ModelQuery(BaseModel):
    path: str
    ctx_size: int = 4096
    allow_cpu: bool = False
    reserve_mb: int = DEFAULT_VRAM_RESERVE_MB


class ScanBody(BaseModel):
    cidr: str = Field(min_length=1)
    port: int = 47000


class HfInspectBody(BaseModel):
    url: str = Field(min_length=1)
    token: str = ""


class HfTokenBody(BaseModel):
    token: str = ""


class ModelsDirBody(BaseModel):
    path: str = Field(min_length=1)


class ModelFoldersBody(BaseModel):
    paths: list[str] = Field(default_factory=list)
    download: str = ""


class RagSettingsBody(BaseModel):
    path: str = ""
    distro: str = "Ubuntu-24.04"
    autostart: bool = False


class RagToggleBody(BaseModel):
    enabled: bool = False


class RagProfileBody(BaseModel):
    profile: str = "core"


class HfPullBody(BaseModel):
    files: list[dict]


class OfferBody(BaseModel):
    host: str = Field(min_length=1)
    port: int = 47000


class PlanQuery(BaseModel):
    allow_cpu: bool = False
    reserve_mb: int = DEFAULT_VRAM_RESERVE_MB
    model_path: str | None = None
    hf_repo: str | None = None
    ctx_size: int | None = None
    parallel: int = 1


def create_coordinator_app(
    service: CoordinatorService,
    discovery: DiscoveryService | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        import asyncio

        from fast_aggregation.runtime.loop import install_quiet_reset

        install_quiet_reset(asyncio.get_running_loop())
        service.start_background()
        if discovery is not None:
            discovery.start()
        try:
            yield
        finally:
            if discovery is not None:
                discovery.stop()
            service.shutdown()

    app = FastAPI(title="fastagg coordinator", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    user_writes = {"/api/login", "/api/logout", "/api/chats", "/api/presets", "/api/documents", "/api/documents/context", "/api/keys", "/api/account/password", "/api/prompts", "/api/transcribe", "/api/compare-models", "/api/collections", "/api/locale", "/api/infill"}

    @app.middleware("http")
    async def dashboard_roles(request: Request, call_next):
        path = request.url.path
        host = request.client.host if request.client else ""
        ollama = path in {"/api/tags", "/api/generate", "/api/chat", "/api/show", "/api/embeddings", "/api/infill"}
        if host == "testclient" or ollama or path.startswith("/v1/") or path.startswith("/updates/") or path in {"/health", "/hello", "/favicon.ico", "/", "/api/login", "/api/session", "/api/i18n"}:
            return _maybe_translate(request, await call_next(request))
        if not getattr(service, "auth_enabled", False):
            request.state.actor = {"name": "admin", "role": "admin", "must_change": False}
            return _maybe_translate(request, await call_next(request))
        header = request.headers.get("authorization") or ""
        bearer = header.split(" ", 1)[1].strip() if header.lower().startswith("bearer ") else ""
        token = request.cookies.get("fastagg_session") or bearer
        actor = (getattr(service, "_sessions", {}) or {}).get(token)
        if actor is None and path.startswith("/api/"):
            return _maybe_translate(request, JSONResponse({"detail": "Нужен вход"}, status_code=401))
        if actor and actor.get("role") != "admin" and request.method != "GET" and path not in user_writes and not path.startswith("/api/keys/"):
            return _maybe_translate(request, JSONResponse({"detail": "Недостаточно прав"}, status_code=403))
        request.state.actor = actor
        response = await call_next(request)
        return _maybe_translate(request, response)

    @app.get("/api/i18n")
    def i18n_catalog() -> dict:
        from fast_aggregation.i18n import pairs as i18n_pairs

        return {"map": i18n_pairs()}

    @app.post("/api/login")
    def login(body: dict, request: Request) -> JSONResponse:
        from fast_aggregation.cluster.accounts import authenticate, load_accounts
        import secrets as _secrets

        rows = load_accounts(service.data_dir / "accounts.json")
        actor = authenticate(rows, str(body.get("name") or ""), str(body.get("password") or ""))
        if actor is None:
            raise HTTPException(status_code=401, detail="Неверное имя или пароль")
        token = _secrets.token_hex(16)
        service._sessions = getattr(service, "_sessions", {})
        service._sessions[token] = actor
        from fast_aggregation.cluster.v11 import append_audit

        append_audit(service.data_dir, "login", "вход", actor.get("name") or "")
        service._save_sessions()
        response = JSONResponse({**actor, "token": token, "auth_enabled": True})
        _set_session_cookie(response, request, token)
        return response

    @app.get("/api/session")
    def session_view(request: Request) -> dict:
        host = request.client.host if request.client else ""
        if host == "testclient" or not getattr(service, "auth_enabled", False):
            return {"name": "admin", "role": "admin", "must_change": False, "auth_enabled": bool(getattr(service, "auth_enabled", False)) and host != "testclient"}
        token = request.cookies.get("fastagg_session") or ""
        actor = (getattr(service, "_sessions", {}) or {}).get(token)
        if actor is None:
            raise HTTPException(status_code=401, detail="Нужен вход")
        return {**actor, "auth_enabled": True}

    @app.post("/api/auth")
    def set_auth(body: dict, request: Request) -> JSONResponse:
        import secrets as _secrets

        enabled = bool(body.get("enabled"))
        view = service.set_auth_enabled(enabled)
        response = JSONResponse(view)
        if enabled:
            token = _secrets.token_hex(16)
            service._sessions[token] = {"name": "admin", "role": "admin", "must_change": False}
            service._save_sessions()
            _set_session_cookie(response, request, token)
        return response

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return _INDEX.read_text(encoding="utf-8")

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "phase": service.phase}

    @app.get("/api/state")
    def state(request: Request) -> dict:
        host = request.client.host if request.client else ""
        return service.state(reveal_pair=host in {"127.0.0.1", "::1"})

    @app.post("/api/pair")
    def pair(body: PairBody) -> dict:
        if not service.pair_code_ok(body.code):
            raise HTTPException(status_code=401, detail="Неверный код сопряжения")
        if body.cert_pem:
            _remember_node_cert(service, body.node_id or body.name or "node", body.cert_pem)
        if body.node_id and body.advertise_host and body.http_port:
            service.registry.upsert_details(
                body.node_id,
                name=body.name or body.node_id,
                host=body.advertise_host,
                http_port=body.http_port,
                rpc_port=body.rpc_port,
                manual=True,
            )
        return {"token": service.token, "fingerprint": service.fingerprint}

    @app.get("/api/pair/qr.svg")
    def pair_qr(request: Request, host: str = "") -> Response:
        client = request.client.host if request.client else ""
        if client not in {"127.0.0.1", "::1", "testclient"}:
            raise HTTPException(status_code=403, detail="QR сопряжения доступен только с этого компьютера")
        view = service.state(reveal_pair=True).get("pairing") or {}
        svg = view.get("qr_svg")
        if not svg:
            raise HTTPException(status_code=404, detail="Сопряжение выключено")
        return Response(content=svg, media_type="image/svg+xml")

    @app.post("/api/pair/rotate")
    def rotate_pair(request: Request) -> dict:
        host = request.client.host if request.client else ""
        if host not in {"127.0.0.1", "::1"}:
            raise HTTPException(status_code=403, detail="Новый код можно выпустить только на этом компьютере")
        return service.rotate_pairing_code() or {}

    @app.get("/api/capacity")
    def capacity(
        ctx: int = 4096,
        allow_cpu: bool = False,
        reserve_mb: int = DEFAULT_VRAM_RESERVE_MB,
        cache: str = "f16",
    ) -> dict:
        return service.capacity_report(allow_cpu=allow_cpu, reserve_mb=reserve_mb, ctx=max(0, ctx), cache=cache)

    @app.post("/api/models/dir")
    def save_models_dir(body: ModelsDirBody) -> dict:
        try:
            return service.set_models_dir(body.path)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/models/dirs")
    def save_model_dirs(body: ModelFoldersBody) -> dict:
        try:
            return service.set_model_folders(body.paths, body.download)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/rag")
    def rag_state() -> dict:
        return service.rag_state()

    @app.post("/api/rag/prepare")
    def rag_prepare() -> dict:
        try:
            return service.prepare_rag()
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/roles/prepare")
    def role_prepare(body: RolePrepareBody) -> dict:
        try:
            return service.prepare_role(body.role, body.node_id or None, body.device)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/fit/confirm")
    def confirm_fit() -> dict:
        try:
            return service.confirm_fit()
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/roles/move")
    def role_move(body: RolePrepareBody) -> dict:
        try:
            return service.move_role_to_coordinator(body.role)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/adapter")
    def set_adapter(body: AdapterBody) -> dict:
        try:
            return service.set_adapter(body.ip)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/program/update")
    def program_update(body: ProgramUpdateBody) -> dict:
        try:
            return service.begin_program_update(body.url)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _installer_auth(request: Request) -> None:
        if service.token and request.headers.get("authorization") != f"Bearer {service.token}":
            raise HTTPException(status_code=401, detail="Нужен токен кластера")

    @app.get("/updates/setup.exe")
    @app.get("/v1/updates/installer")
    def serve_setup(request: Request) -> FileResponse:
        _installer_auth(request)
        path = service.installer_file()
        if path is None:
            raise HTTPException(status_code=404, detail="Установщик ещё не лежит в папке updates")
        return FileResponse(path, filename=path.name)

    @app.get("/api/chats")
    def chats_get() -> dict:
        return {"chats": service.chats_view()}

    @app.post("/api/chats")
    def chats_save(body: dict) -> dict:
        chats = body.get("chats") if isinstance(body, dict) else None
        if not isinstance(chats, list):
            raise HTTPException(status_code=400, detail="Нужен список диалогов")
        return service.save_chats(chats)

    @app.get("/api/presets")
    def presets_get() -> dict:
        return {"presets": service.presets_view()}

    @app.post("/api/presets")
    def presets_save(body: dict) -> dict:
        try:
            return service.save_preset(str(body.get("model") or ""), body.get("preset") if isinstance(body.get("preset"), dict) else {})
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/documents")
    async def documents_upload(request: Request) -> dict:
        name = request.headers.get("x-file-name") or "file.txt"
        data = await request.body()
        if not data:
            raise HTTPException(status_code=400, detail="Нужен файл")
        try:
            return service.ingest_document(name, data)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/documents/context")
    def documents_context(body: dict) -> dict:
        try:
            return service.document_context(str(body.get("query") or ""), collection=str(body.get("collection") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/keys")
    def keys_list() -> dict:
        return {"keys": service.api_keys_view()}

    @app.post("/api/keys")
    def keys_create(body: dict) -> dict:
        return service.create_api_key(str(body.get("name") or ""))

    @app.delete("/api/keys/{key_id}")
    def keys_revoke(key_id: str) -> dict:
        return service.revoke_api_key(key_id)

    @app.post("/api/context")
    def context_hint(body: dict) -> dict:
        try:
            return service.suggest_context(
                str(body.get("path") or ""),
                cache=str(body.get("cache") or "f16"),
                parallel=int(body.get("parallel") or 1),
                allow_cpu=bool(body.get("allow_cpu")),
                reserve_mb=int(body.get("reserve_mb") or 512),
            )
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/prepare")
    def prepare(body: dict) -> dict:
        try:
            return service.prepare_nodes(str(body.get("path") or ""), str(body.get("when") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/logs")
    def logs(name: str = "", role: str = "llama", errors: int = 0) -> dict:
        try:
            return service.read_logs(name, role, errors_only=bool(errors))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/diagnose")
    def diagnose(body: dict) -> dict:
        from fast_aggregation.coordinator.live import diagnose_live

        try:
            return diagnose_live(service, str(body.get("name") or body.get("host") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/catalog")
    def catalog() -> dict:
        from fast_aggregation.coordinator.live import catalog_view

        return catalog_view(service)

    @app.post("/api/catalog/download")
    def catalog_download(body: dict) -> dict:
        from fast_aggregation.coordinator.live import download_catalog

        try:
            return download_catalog(service, str(body.get("id") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/slots")
    def slots_get() -> dict:
        from fast_aggregation.coordinator.live import slot_state

        return slot_state(service)

    @app.post("/api/slots")
    def slots(body: dict) -> dict:
        from fast_aggregation.coordinator.live import start_model_slot, stop_model_slot

        try:
            if body.get("stop"):
                return stop_model_slot(service, str(body.get("name") or ""))
            return start_model_slot(service, str(body.get("name") or ""), str(body.get("path") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/backup")
    def backup_export() -> Response:
        import io
        import json
        import zipfile

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for name in ("accounts.json", "presets.json", "api-keys.json", "roles.json", "rpc-cache.json", "prepare.json", "node-limits.json"):
                path = service.data_dir / name
                if path.is_file():
                    archive.writestr(name, path.read_text(encoding="utf-8", errors="replace"))
            archive.writestr("manifest.json", json.dumps({"version": "1.0.0"}, ensure_ascii=False))
        return Response(content=buffer.getvalue(), media_type="application/zip", headers={"Content-Disposition": "attachment; filename=fastagg-backup.zip"})

    @app.post("/api/backup")
    async def backup_restore(request: Request) -> dict:
        from fast_aggregation.coordinator.live import restore_backup

        try:
            return restore_backup(service, await request.body())
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/metrics")
    def metrics() -> dict:
        from fast_aggregation.cluster.v10 import downsample

        return {"samples": downsample(list(getattr(service, "_metrics", []) or []))}

    @app.get("/api/rag/link")
    def rag_link() -> dict:
        from fast_aggregation.coordinator.live import probe_rag

        return probe_rag(service)

    @app.post("/api/rag/link")
    def rag_link_save(body: dict) -> dict:
        from fast_aggregation.coordinator.live import save_rag_url

        return save_rag_url(service, str(body.get("url") or ""))

    @app.get("/api/admin/users")
    def admin_users() -> dict:
        from fast_aggregation.coordinator.live import admin_users as list_users

        return list_users(service)

    @app.post("/api/admin/users")
    def admin_user_save(body: dict) -> dict:
        from fast_aggregation.coordinator.live import admin_save_user

        try:
            disabled = body.get("disabled")
            return admin_save_user(
                service,
                str(body.get("name") or ""),
                password=str(body.get("password") or ""),
                role=str(body.get("role") or "user"),
                disabled=None if disabled is None else bool(disabled),
            )
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/admin/users/{name}")
    def admin_user_delete(name: str) -> dict:
        from fast_aggregation.coordinator.live import admin_delete_user

        try:
            return admin_delete_user(service, name)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/account/password")
    def own_password(body: dict) -> dict:
        from fast_aggregation.coordinator.live import change_own_password

        try:
            return change_own_password(service, str(body.get("name") or "admin"), str(body.get("old") or ""), str(body.get("new") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/admin/limits")
    def admin_limits(body: dict) -> dict:
        from fast_aggregation.coordinator.live import quota_view, set_quota

        if body.get("name"):
            set_quota(service, str(body.get("kind") or "user"), str(body.get("name")), int(body.get("requests_per_day") or 0), int(body.get("tokens_per_day") or 0))
        return quota_view(service)

    @app.get("/api/loras")
    def loras() -> dict:
        from fast_aggregation.coordinator.live import lora_list

        from fast_aggregation.coordinator.live import lora_details

        return {"loras": lora_list(service), "items": lora_details(service)}

    @app.post("/api/whisper/download")
    def whisper_download() -> dict:
        from fast_aggregation.coordinator.live import download_whisper

        try:
            return download_whisper(service)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/split")
    def split_view() -> dict:
        from fast_aggregation.cluster.v11 import tune_split

        plan = service.plan
        devices = []
        if plan is not None:
            devices = [
                {"name": device.name, "node_name": device.node_name, "memory_mb": device.memory_mb, "kind": device.kind}
                for device in plan.devices
            ]
        tuned = tune_split(devices)
        return {"tensor_split": list(plan.tensor_split) if plan is not None else [], "tuned": tuned}

    @app.post("/api/split/tune")
    def split_tune(body: dict) -> dict:
        from fast_aggregation.cluster.v11 import apply_tuned_weights, tune_split

        if service.plan is None:
            raise HTTPException(status_code=400, detail="Сначала пересчитайте план")
        samples = body.get("samples") if isinstance(body.get("samples"), list) else None
        notes = apply_tuned_weights(service.plan, samples)
        devices = [
            {"name": device.name, "node_name": device.node_name, "memory_mb": device.memory_mb, "kind": device.kind}
            for device in service.plan.devices
        ]
        return {"tensor_split": list(service.plan.tensor_split), "tuned": tune_split(devices, samples=samples), "notes": notes}

    @app.get("/api/moe")
    def moe_view(path: str = "") -> dict:
        from fast_aggregation.cluster.fit import read_gguf_metadata
        from fast_aggregation.cluster.v11 import detect_moe

        meta = {}
        if path:
            try:
                meta = read_gguf_metadata(Path(path))
            except (OSError, ValueError):
                meta = {}
        found = detect_moe(Path(path).name if path else "", meta)
        return {"moe": found, "detail": "Файл похож на MoE. Эксперты можно увести на CPU." if found else "Это не MoE. Флаг -ot не нужен."}

    @app.post("/api/kv/save")
    def kv_save() -> dict:
        launch = service._launch or {}
        folder = str(launch.get("slot_save_path") or "")
        if not folder:
            raise HTTPException(status_code=400, detail="Кэш KV ещё не задан. Запустите модель, папка создастся сама.")
        hook = getattr(service, "_slot_save", None)
        if hook is not None:
            hook(folder)
        Path(folder).mkdir(parents=True, exist_ok=True)
        return {"path": folder, "detail": "Папка слота сохранена. При следующем запуске той же модели llama-server прочитает её."}

    @app.get("/api/collections")
    def collections_get() -> dict:
        from fast_aggregation.cluster.v11 import list_collections

        return {"collections": list_collections(service)}

    @app.post("/api/collections")
    async def collections_add(request: Request) -> dict:
        name = request.query_params.get("name") or ""
        filename = request.headers.get("x-file-name") or "document.txt"
        try:
            return service.add_collection_file(name, filename, await request.body())
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/net/test")
    def net_test() -> dict:
        from fast_aggregation.cluster.v11 import append_audit, link_advice

        measured = service.measure_links()
        split = bool(service.plan and len({device.node_id for device in service.plan.devices}) > 1)
        rows = []
        for row in measured:
            mbps = row.get("mbps")
            rows.append({**row, "detail": row.get("detail") or link_advice(mbps, split=split)})
        append_audit(service.data_dir, "settings", "замер сети")
        return {"rows": rows}

    @app.post("/api/supervisor")
    def supervisor_mode(body: dict) -> dict:
        try:
            return service.set_supervisor_mode(str((body or {}).get("mode") or "duplicate"))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/roles/restart")
    def restart_role(body: dict) -> dict:
        try:
            return service.restart_role(str((body or {}).get("role") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/rag/bundle")
    def rag_bundle() -> dict:
        return service.rag_bundle()

    @app.post("/api/power")
    def power_save(body: dict) -> dict:
        from fast_aggregation.cluster.v11 import append_audit, save_power_settings

        saved = save_power_settings(service.data_dir, body if isinstance(body, dict) else {})
        append_audit(service.data_dir, "settings", "режим простоя и питания")
        return saved

    @app.get("/api/power")
    def power_get() -> dict:
        from fast_aggregation.cluster.v11 import power_settings

        return power_settings(service.data_dir)

    @app.get("/api/admin/audit")
    def audit_get(kind: str = "", text: str = "") -> dict:
        from fast_aggregation.cluster.v11 import read_audit

        return {"rows": read_audit(service.data_dir, kind, text)}

    @app.post("/api/locale")
    def locale_save(body: dict) -> dict:
        import json

        from fast_aggregation.cluster.v11 import append_audit, load_json

        lang = "en" if str(body.get("lang") or "ru").lower().startswith("en") else "ru"
        path = service.data_dir / "locales.json"
        data = load_json(path, {})
        if not isinstance(data, dict):
            data = {}
        name = str(body.get("name") or "admin")
        data[name] = lang
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        append_audit(service.data_dir, "settings", f"язык {lang}", name)
        return {"lang": lang}

    @app.post("/api/grammar")
    def grammar_route(body: dict) -> dict:
        from fast_aggregation.cluster.v11 import schema_to_gbnf

        schema = body.get("schema") if isinstance(body.get("schema"), dict) else {}
        grammar = schema_to_gbnf(schema)
        return {"grammar": grammar, "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}

    @app.post("/api/infill")
    def infill(body: dict) -> dict:
        return _infill(service, body)

    @app.post("/api/ocr")
    async def ocr_route(request: Request) -> dict:
        from fast_aggregation.cluster.v11 import ocr_text

        try:
            text = ocr_text(await request.body(), lang=str(request.query_params.get("lang") or "rus+eng"), runner=getattr(service, "_ocr", None), binary=_ocr_binary_app(service))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"text": text}

    @app.post("/api/ocr/download")
    def ocr_download() -> dict:
        return _download_tesseract(service)

    @app.get("/api/whisper")
    def whisper_job() -> dict:
        return getattr(service, "_whisper_job", None) or {"status": "idle", "detail": "Распознавание ещё не скачивалось"}

    @app.post("/api/transcribe")
    async def transcribe(request: Request) -> dict:
        from fast_aggregation.coordinator.live import transcribe as run_transcribe

        try:
            return run_transcribe(service, await request.body(), str(request.query_params.get("lang") or "ru"))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/compare-models")
    def compare_models(body: dict) -> dict:
        from fast_aggregation.coordinator.live import ask_slots

        try:
            return ask_slots(service, str(body.get("prompt") or ""), str(body.get("left") or ""), str(body.get("right") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/prompts")
    def prompts_get() -> dict:
        from fast_aggregation.coordinator.live import prompt_library

        return {"prompts": prompt_library(service)}

    @app.post("/api/prompts")
    def prompts_save(body: dict) -> dict:
        from fast_aggregation.coordinator.live import save_prompt

        return {"prompts": save_prompt(service, str(body.get("title") or ""), str(body.get("text") or ""))}

    @app.post("/api/admin/telegram")
    def telegram_save(body: dict) -> dict:
        from fast_aggregation.coordinator.live import save_telegram, telegram_tick

        save_telegram(service, bool(body.get("enabled")), str(body.get("token") or ""), list(body.get("allowed") or []))
        return telegram_tick(service)

    @app.post("/api/draft/compare")
    def draft_compare(body: dict) -> dict:
        try:
            return service.compare_draft(str(body.get("draft") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/bench/modes")
    def bench_modes() -> dict:
        return service.compare_placement_modes()

    @app.post("/api/nodes/rpc-cache")
    def rpc_cache_save(body: dict) -> dict:
        try:
            return service.set_node_rpc_cache(str(body.get("name") or ""), str(body.get("path") or ""), bool(body.get("enabled", True)))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/nodes/rpc-cache/move")
    def rpc_cache_move(body: dict) -> dict:
        try:
            return service.move_node_rpc_cache(str(body.get("name") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/nodes/rpc-cache/clear")
    def rpc_cache_clear(body: dict) -> dict:
        try:
            return service.clear_node_rpc_cache(str(body.get("name") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/nodes/wake")
    def wake(body: dict) -> dict:
        try:
            return service.wake_node(str(body.get("node_id") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/diagnostics/text")
    def diagnostics_text() -> PlainTextResponse:
        return PlainTextResponse(service.diagnostics_text())

    @app.get("/api/diagnostics")
    def diagnostics() -> Response:
        payload = service.diagnostics_zip()
        return Response(content=payload, media_type="application/zip", headers={"Content-Disposition": "attachment; filename=fastagg-diagnostics.zip"})

    @app.post("/api/nodes/firewall")
    def firewall(body: dict) -> dict:
        try:
            return service.fix_firewall(str(body.get("host") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/updates/check")
    def updates_check() -> dict:
        return service.check_cluster_updates()

    @app.post("/api/updates/cancel")
    def updates_cancel() -> dict:
        try:
            return service.cancel_cluster_rollout()
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/updates/roll")
    def updates_roll() -> dict:
        try:
            return service.start_cluster_rollout()
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/nodes/rpc-restart")
    def rpc_restart(body: dict) -> dict:
        try:
            return service.restart_node_rpc(str(body.get("node_id") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/slots/reset")
    def slots_reset() -> dict:
        return service.reset_hung_slot()

    @app.post("/api/cache/clear")
    def cache_clear() -> dict:
        try:
            return service.clear_cluster_cache()
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/rag")
    def rag_save(body: RagSettingsBody) -> dict:
        return service.save_rag_settings(body.path, body.distro, body.autostart)

    @app.post("/api/rag/cluster")
    def rag_cluster(body: RagToggleBody) -> dict:
        try:
            return service.rag_set_cluster(body.enabled)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/rag/up")
    def rag_up(body: RagProfileBody) -> dict:
        try:
            return service.rag_compose(body.profile, down=False)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/rag/local")
    def rag_local() -> dict:
        try:
            return service.rag_use_local()
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/rag/down")
    def rag_down(body: RagProfileBody) -> dict:
        try:
            return service.rag_compose(body.profile, down=True)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/models")
    def models(ctx: int = 4096, allow_cpu: bool = False, reserve_mb: int = DEFAULT_VRAM_RESERVE_MB, moe: bool = False, place: str = "auto", cache: str = "f16") -> dict:
        rows = service.list_local_models(ctx, allow_cpu, reserve_mb, moe=moe, place=place, cache=cache)
        usable = sum(int(device.get("memory_mb") or 0) for device in ((service.plan.to_dict() if service.plan else {}).get("devices") or []))
        if not usable:
            for node in service.registry.public_nodes():
                for gpu in ((node.get("resources") or {}).get("gpus") or []):
                    usable += int(gpu.get("vram_total_mb") or 0)
        return {
            "directory": str(service.models_dir) if service.models_dir else None,
            "directories": [str(folder) for folder in service.model_folders()],
            "models": rows,
            "advice": service.quant_advice([{"name": row.get("name"), "size_mib": row.get("size_mib")} for row in rows], usable, ctx),
        }

    @app.get("/api/models/hf/token")
    def hf_token_state() -> dict:
        from fast_aggregation.models_pull import load_token

        return {"saved": bool(load_token(service.data_dir))}

    @app.post("/api/models/hf/token")
    def hf_token_save(body: HfTokenBody) -> dict:
        from fast_aggregation.models_pull import save_token

        save_token(service.data_dir, body.token)
        return {"saved": bool(body.token.strip())}

    @app.post("/api/models/hf/inspect")
    def hf_inspect(body: HfInspectBody) -> dict:
        from fast_aggregation.models_pull import save_token

        if body.token.strip():
            save_token(service.data_dir, body.token)
        try:
            return service.model_puller().inspect(body.url)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/models/pull")
    def hf_pull(body: HfPullBody) -> dict:
        from fast_aggregation.models_pull import files_from_payload

        try:
            files = files_from_payload(body.files)
            return service.pull_queue().start(files)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/models/pull")
    def hf_pull_state() -> dict:
        puller = getattr(service, "_model_puller", None)
        if puller is None:
            return {"status": "idle", "directory": str(service.models_dir) if service.models_dir else None}
        return puller.view()

    @app.post("/api/models/pull/pause")
    def hf_pause() -> dict:
        return service.pull_queue().pause()

    @app.post("/api/models/pull/resume")
    def hf_resume() -> dict:
        return service.pull_queue().resume()

    @app.post("/api/models/pull/cancel")
    def hf_cancel() -> dict:
        return service.model_puller().cancel()

    @app.post("/api/models/preview")
    def preview_model(body: ModelQuery) -> dict:
        return service.describe_model(body.path, ctx=body.ctx_size, allow_cpu=body.allow_cpu, reserve_mb=body.reserve_mb)

    @app.post("/api/nodes/{node_id}/limits")
    def limits(node_id: str, body: LimitsBody) -> dict:
        try:
            payload = body.model_dump()
            if payload.get("max_vram_gb") is not None and payload.get("memory_cap_mb") is None:
                from fast_aggregation.cluster.vramquota import gb_to_mb

                payload["memory_cap_mb"] = gb_to_mb(payload.get("max_vram_gb"))
            payload.pop("max_vram_gb", None)
            saved = service.set_limits(node_id, payload)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return saved

    @app.get("/api/engine")
    def engine() -> dict:
        return service.engine_snapshot()

    @app.get("/runtime/{asset_name}")
    def runtime_asset(asset_name: str, request: Request) -> FileResponse:
        if service.token:
            if request.headers.get("authorization") != f"Bearer {service.token}":
                raise HTTPException(status_code=401, detail="Нужен токен кластера")
        from fast_aggregation.runtime.downloads import find_staged_archive

        found = find_staged_archive(service.data_dir / "runtimes", asset_name)
        if found is None:
            raise HTTPException(
                status_code=404,
                detail="Сборка не подготовлена на координаторе. Импортируйте архив локально.",
            )
        return FileResponse(found, filename=asset_name)

    @app.post("/api/scan")
    def scan(body: ScanBody) -> dict:
        try:
            return service.begin_scan(body.cidr, body.port)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/scan")
    def scan_state() -> dict:
        return service.scan_view()

    @app.post("/api/nodes/offer")
    def offer_node(body: OfferBody) -> dict:
        try:
            return service.push_offer(body.host, body.port)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/plan")
    def plan(body: PlanQuery) -> dict:
        try:
            placement = service.preview_plan(allow_cpu=body.allow_cpu, reserve_mb=body.reserve_mb)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "plan": placement.to_dict(),
            "command": service.command_preview(
                placement,
                model_path=body.model_path,
                hf_repo=body.hf_repo,
                ctx_size=body.ctx_size,
                parallel=body.parallel,
            ),
        }

    @app.post("/api/nodes")
    def add_node(body: ManualNodeBody) -> dict:
        try:
            return service.add_manual(body.address)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/nodes/{node_id}")
    def delete_node(node_id: str) -> dict[str, bool]:
        try:
            service.remove_node(node_id)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True}

    @app.get("/api/cluster/status")
    def cluster_status() -> dict:
        return service.deploy_view()

    @app.get("/api/profile")
    def profile() -> dict:
        return service.profile_view()

    @app.post("/api/profile")
    def save_profile(body: dict) -> dict:
        return service.set_profile(body if isinstance(body, dict) else {})

    @app.post("/api/cluster/start")
    def start_cluster(body: StartBody) -> dict:
        try:
            return service.start_cluster(
                model_path=_blank(body.model_path),
                hf_repo=_blank(body.hf_repo),
                ctx_size=body.ctx_size,
                parallel=body.parallel,
                allow_cpu=body.allow_cpu,
                reserve_mb=body.reserve_mb,
                cache_type=body.cache_type or "f16",
                placement=body.placement or "auto",
                slot_save_path=body.slot_save_path or None,
                restart=bool(body.restart),
                draft_path=body.draft_path or None,
                lora_path=body.lora_path or None,
                lora_scale=body.lora_scale,
                jinja=bool(body.jinja),
                moe=body.moe,
                tune=bool(body.tune),
                disable_thinking=bool(body.disable_thinking),
            )
            if body.think_mode:
                service.set_profile({"think_mode": body.think_mode, "disable_thinking": body.think_mode == "выкл" or bool(body.disable_thinking)})
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/cluster/switch")
    def switch_model(body: StartBody) -> dict:
        if not body.model_path:
            raise HTTPException(status_code=400, detail="Нужен путь к GGUF")
        try:
            return service.switch_model(
                body.model_path,
                ctx_size=body.ctx_size,
                cache_type=body.cache_type,
                placement=body.placement,
                moe=body.moe,
                allow_cpu=body.allow_cpu,
                reserve_mb=body.reserve_mb,
                disable_thinking=body.disable_thinking,
            )
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/cluster/stop")
    def stop_cluster() -> dict:
        return service.stop_cluster(reason="Остановить всё", actor="пользователь")

    @app.get("/api/sampling/presets")
    def sampling_presets() -> dict:
        return service.sampling_presets_view()

    @app.post("/api/sampling/presets")
    def save_sampling_preset(body: dict) -> dict:
        try:
            return service.save_sampling_preset(str((body or {}).get("name") or ""), (body or {}).get("values") or body or {})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/sampling/presets/{name}")
    def delete_sampling_preset(name: str) -> dict:
        return service.delete_sampling_preset(name)

    @app.get("/api/rag-profiles")
    def rag_profiles() -> dict:
        return service.rag_profiles_view()

    @app.post("/api/rag-profiles")
    def save_rag_profile(body: dict) -> dict:
        try:
            return service.save_rag_profile(str((body or {}).get("name") or ""), (body or {}).get("profile") or body or {})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/rag-profiles/apply")
    def apply_rag_profile(body: dict) -> dict:
        try:
            return service.apply_rag_profile(str((body or {}).get("name") or ""), start=bool((body or {}).get("start", True)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FastAggError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.delete("/api/rag-profiles/{name}")
    def delete_rag_profile(name: str) -> dict:
        return service.delete_rag_profile(name)

    @app.post("/api/linux-service")
    def linux_service(body: dict | None = None) -> dict:
        return service.install_linux_service(body or {})

    @app.get("/api/live")
    def live_monitor() -> dict:
        return service.live_monitor_view()

    @app.post("/api/cluster/shutdown")
    def shutdown_cluster() -> dict:
        return service.shutdown_coordinator()

    if service.node is not None:
        node = service.node

        @app.get("/v1/node")
        def local_node() -> dict:
            node.refresh_resources()
            described = node.describe()
            service.apply_payload(described, manual=False)
            return described

        @app.post("/v1/rpc/start")
        def local_rpc_start(body: RpcStartBody) -> dict:
            try:
                mem = getattr(body, "mem_mb", None)
                result = node.start_rpc(body.release, body.backend, body.cache, mem)
            except FastAggError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            service.publish_local()
            return result

        @app.post("/v1/rpc/stop")
        def local_rpc_stop() -> dict:
            result = node.stop_rpc()
            service.publish_local()
            return result

        @app.post("/v1/aux/start")
        def local_aux_start(body: AuxStartBody) -> dict:
            try:
                return node.start_aux(body.role, body.model_path, body.port, body.extra_args)
            except FastAggError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @app.post("/v1/aux/stop")
        def local_aux_stop(body: AuxStopBody) -> dict:
            return node.stop_aux(body.role)

        @app.post("/v1/models/status")
        def local_model_status(body: dict) -> dict:
            return node.model_status(str(body.get("name") or ""), int(body.get("size") or 0), str(body.get("sha256") or ""))

        @app.post("/v1/models/upload")
        async def local_model_upload(request: Request) -> dict:
            name = request.headers.get("x-file-name") or "model.gguf"
            sha = request.headers.get("x-sha256") or ""
            partial = node.open_model_partial(name)
            try:
                with partial.open("wb") as handle:
                    async for chunk in request.stream():
                        handle.write(chunk)
                return node.finish_model_upload(name, partial, sha)
            except FastAggError as exc:
                partial.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @app.post("/v1/replica/start")
        def local_replica_start(body: dict) -> dict:
            try:
                return node.start_replica(str(body.get("model_path") or ""), int(body.get("port") or 0))
            except FastAggError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/infill")
    def v1_infill(body: dict) -> dict:
        return _infill(service, body)

    @app.get("/api/tags")
    def ollama_tags(request: Request) -> dict:
        _ollama_auth(service, request)
        data = service.openai_models()
        return {"models": [{"name": item["id"], "model": item["id"], "details": {"family": "llama"}} for item in data.get("data") or []]}

    @app.post("/api/show")
    def ollama_show(body: dict, request: Request) -> dict:
        _ollama_auth(service, request)
        name = str(body.get("name") or body.get("model") or "local")
        plan = service.plan
        return {
            "model": name,
            "details": {"family": "llama", "parameter_size": ""},
            "parameters": "tensor_split " + ",".join(str(part) for part in (plan.tensor_split if plan else [])),
        }

    @app.post("/api/embeddings")
    def ollama_embeddings(body: dict, request: Request) -> dict:
        _ollama_auth(service, request)
        text = body.get("prompt") or body.get("input") or ""
        try:
            vectors = service._embed_texts([text] if isinstance(text, str) else [str(item) for item in text])
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"embedding": vectors[0] if vectors else []}

    @app.post("/api/generate")
    async def ollama_generate(request: Request) -> StreamingResponse:
        return await _ollama_stream(service, request, chat=False)

    @app.post("/api/chat")
    async def ollama_chat(request: Request) -> StreamingResponse:
        return await _ollama_stream(service, request, chat=True)

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def proxy_openai(path: str, request: Request) -> StreamingResponse:
        if not service.authorize_api(request.headers.get("authorization")):
            raise HTTPException(status_code=401, detail="Нужен ключ API. Создайте его на странице «Интеграции / API».")
        if path == "models" and request.method == "GET":
            return JSONResponse(service.openai_models())
        if path == "embeddings" and request.method == "POST":
            try:
                payload = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Нужен JSON") from exc
            raw = payload.get("input") if isinstance(payload, dict) else None
            texts = [raw] if isinstance(raw, str) else [str(item) for item in raw or []]
            try:
                vectors = service._embed_texts(texts)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            return JSONResponse(
                {
                    "object": "list",
                    "data": [{"object": "embedding", "index": index, "embedding": vector} for index, vector in enumerate(vectors)],
                }
            )
        import json

        body_peek = await request.body()
        model_name = ""
        token_guess = 256
        parsed: dict = {}
        if body_peek:
            try:
                parsed = json.loads(body_peek)
                model_name = str(parsed.get("model") or "")
                token_guess = int(parsed.get("max_tokens") or 256)
            except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
                parsed = {}
        from fast_aggregation.coordinator.live import enforce_quota, image_gate, slot_port

        identities = []
        header = request.headers.get("authorization") or ""
        if header.lower().startswith("bearer "):
            identities.append(header.split(" ", 1)[1].strip()[:12])
        cookie = request.cookies.get("fastagg_session") or ""
        actor = (getattr(service, "_sessions", {}) or {}).get(cookie) or {}
        if actor.get("name"):
            identities.append(str(actor["name"]))
        if path in {"chat/completions", "completions"}:
            for identity in identities:
                denied = enforce_quota(service, identity, token_guess)
                if denied:
                    raise HTTPException(status_code=429, detail=denied)
            blocked = image_gate(service, parsed if isinstance(parsed, dict) else {})
            if blocked:
                raise HTTPException(status_code=400, detail=blocked)
        chosen_port = slot_port(service, model_name)
        if path in {"chat/completions", "completions"}:
            service._last_request = __import__("time").time()
        if service.phase != "running" and chosen_port is None and getattr(service, "_idle_hold", None):
            hold = dict(service._idle_hold)
            service._idle_hold = None
            try:
                if hasattr(service, "_watchdog_vram_ok") and not service._watchdog_vram_ok():
                    service._idle_hold = hold
                    raise HTTPException(
                        status_code=503,
                        detail="Недостаточно свободной VRAM в пределах квоты, чтобы снова поднять модель после простоя. Освободите память соседней нагрузки и повторите запрос.",
                    )
                service._role_banner = "Поднимаем модель после простоя…"
                service.start_cluster(
                    model_path=hold.get("model_path"),
                    hf_repo=hold.get("hf_repo"),
                    ctx_size=hold.get("ctx_size"),
                    parallel=int(hold.get("parallel") or 1),
                    allow_cpu=bool(hold.get("allow_cpu")),
                    reserve_mb=int(hold.get("reserve_mb") or 512),
                    cache_type=str(hold.get("cache_type") or "f16"),
                    cache_reuse=int(hold.get("cache_reuse") or 256),
                    slot_save_path=hold.get("slot_save_path") or None,
                    placement=str(hold.get("placement") or "auto"),
                    draft_path=hold.get("draft_path") or None,
                    lora_path=hold.get("lora_path") or None,
                    lora_scale=hold.get("lora_scale"),
                    mmproj_path=hold.get("mmproj_path") or None,
                    jinja=bool(hold.get("jinja")),
                    moe=hold.get("moe"),
                    tune=bool(hold.get("tune")),
                )
            except HTTPException:
                raise
            except FastAggError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        if service.phase != "running" and chosen_port is None:
            raise HTTPException(
                status_code=503,
                detail="Кластер не запущен. На вкладке «Модели» выберите локальный GGUF и нажмите «Запустить».",
            )
        queue = service.generation_queue()
        service.tune_queue()
        client_name = (request.headers.get("x-fastagg-client") or "браузер")[:40]
        chat_post = request.method in {"POST", "PUT", "PATCH"} and path in {"chat/completions", "completions"}
        replica_id = None
        needs_slot = chat_post
        if needs_slot and not queue.acquire(client_name):
            raise HTTPException(status_code=429, detail=queue.full_message(), headers={"Retry-After": "2"})
        if needs_slot:
            service.note_chat(True)
        if service.uses_replicas():
            replica = service.acquire_replica()
            if replica is None:
                if needs_slot:
                    service.note_chat(False)
                    queue.release(client_name)
                raise HTTPException(status_code=503, detail="Нет доступной реплики. Узел недоступен или копия модели не готова.")
            replica_id = str(replica["node_id"])
            url = f"http://{replica['host']}:{replica['port']}/v1/{path}"
        else:
            url = f"http://127.0.0.1:{chosen_port or getattr(service, '_traffic_port', None) or service.engine_port}/v1/{path}"
        body = body_peek
        if path in {"chat/completions", "completions"} and body:
            body = _with_prompt_cache(body, service)
        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in {"host", "content-length", "connection"}
        }
        client = httpx.AsyncClient(timeout=None)
        try:
            upstream = await client.send(
                client.build_request(
                    request.method,
                    url,
                    content=body,
                    headers=headers,
                    params=request.query_params,
                ),
                stream=True,
            )
        except httpx.HTTPError as exc:
            await client.aclose()
            if replica_id:
                service.fail_replica(replica_id, "недоступен")
                nxt = service.acquire_replica()
                if nxt is None:
                    if needs_slot:
                        service.note_chat(False)
                        queue.release(client_name)
                    raise HTTPException(status_code=503, detail=f"Реплика недоступна: {exc}") from exc
                replica_id = str(nxt["node_id"])
                url = f"http://{nxt['host']}:{nxt['port']}/v1/{path}"
                client = httpx.AsyncClient(timeout=None)
                try:
                    upstream = await client.send(
                        client.build_request(request.method, url, content=body, headers=headers, params=request.query_params),
                        stream=True,
                    )
                except httpx.HTTPError as again:
                    await client.aclose()
                    service.fail_replica(replica_id, "недоступен")
                    if needs_slot:
                        service.note_chat(False)
                        queue.release(client_name)
                    raise HTTPException(status_code=503, detail=f"Реплики недоступны: {again}") from again
            else:
                if needs_slot:
                    service.note_chat(False)
                    queue.release(client_name)
                raise HTTPException(status_code=502, detail=f"llama-server недоступен: {exc}") from exc

        async def chunks() -> AsyncIterator[bytes]:
            from fast_aggregation.cluster.streamguard import (
                chunk_signals,
                empty_stream_message,
                should_emit_empty_error,
                sse_error_bytes,
            )

            got_bytes = 0
            saw_content = False
            saw_done = False
            chat_path = path in {"chat/completions", "completions"}
            try:
                async for chunk in upstream.aiter_raw():
                    if await request.is_disconnected():
                        break
                    got_bytes += len(chunk)
                    content_hit, done_hit = chunk_signals(chunk)
                    saw_content = saw_content or content_hit
                    saw_done = saw_done or done_hit
                    yield chunk
                if should_emit_empty_error(
                    got_bytes=got_bytes,
                    saw_content=saw_content,
                    saw_done=saw_done,
                    status_code=int(upstream.status_code or 200),
                    chat_path=chat_path,
                ):
                    yield sse_error_bytes(empty_stream_message("поток закрыт без токенов"))
            except httpx.HTTPError as stream_exc:
                if chat_path and not saw_content:
                    yield sse_error_bytes(empty_stream_message(f"обрыв связи: {stream_exc}"))
                else:
                    raise
            finally:
                await upstream.aclose()
                await client.aclose()
                if replica_id:
                    service.release_replica(replica_id)
                if needs_slot:
                    service.note_chat(False)
                    queue.release(client_name)

        media = upstream.headers.get("content-type")
        return StreamingResponse(chunks(), status_code=upstream.status_code, media_type=media)

    @app.get("/api/bench/history")
    def bench_history(sort: str = "measured_at") -> dict:
        return service.bench_history_view(sort)

    @app.post("/api/bench/history/clear")
    def bench_history_clear() -> dict:
        return service.clear_bench_history()

    @app.post("/api/models/copy")
    def copy_model(body: dict) -> dict:
        try:
            nodes = body.get("node_ids") if isinstance(body.get("node_ids"), list) else None
            return service.copy_model_to_nodes(str(body.get("path") or ""), nodes)
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/models/presence")
    def model_presence(path: str = "") -> dict:
        return service.model_presence(path)

    @app.post("/api/models/advise")
    def advise_models(body: dict) -> dict:
        try:
            return service.advise_models(
                profile=str(body.get("profile") or "chat"),
                ctx=int(body.get("ctx") or 16384),
                cache=str(body.get("cache") or "f16"),
                think=str(body.get("think") or "любые"),
                allow_cpu=bool(body.get("allow_cpu")),
            )
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/models/autodeploy")
    def autodeploy_model(body: dict) -> dict:
        try:
            return service.autodeploy_model(str(body.get("path") or body.get("model_path") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/models/autodeploy/preview")
    def autodeploy_preview(body: dict) -> dict:
        try:
            return service.suggest_autodeploy(str(body.get("path") or body.get("model_path") or ""))
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/bench/hardware")
    def hardware_bench() -> dict:
        try:
            return service.start_hardware_bench()
        except FastAggError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/bench/hardware")
    def hardware_bench_state() -> dict:
        return getattr(service, "_hardware_bench", None) or {"status": "idle"}

    @app.post("/api/models/pull/speed")
    def pull_speed(body: dict) -> dict:
        return service.pull_queue().set_speed(float(body.get("speed_mb_s") or 0))

    @app.post("/api/bench")
    def start_bench() -> dict:
        try:
            return service.start_bench(manual=True)
        except FastAggError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/bench")
    def bench_state() -> dict:
        return service.bench_view()

    @app.post("/api/bench/cancel")
    def cancel_bench() -> dict:
        return service.cancel_bench()

    @app.post("/api/update")
    def update_sources() -> dict:
        try:
            report = service.begin_update()
        except FastAggError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if report.get("restart"):
            import threading

            threading.Timer(0.4, service.restart_process).start()
        return report

    @app.get("/api/integration")
    def integration() -> dict:
        return service.integration_view()

    return app


def _set_session_cookie(response: JSONResponse, request: Request, token: str) -> None:
    """Кука на тот же адрес, с которого открыт дашборд. На HTTPS она помечается Secure."""

    response.set_cookie(
        "fastagg_session",
        token,
        httponly=True,
        samesite="lax",
        path="/",
        secure=request.url.scheme == "https",
    )


def _remember_node_cert(service: CoordinatorService, node_id: str, pem: str) -> None:
    if "BEGIN CERTIFICATE" not in pem:
        raise HTTPException(status_code=400, detail="Сертификат узла должен быть в PEM")
    bundle = getattr(service, "trusted_bundle", None)
    if bundle is None:
        return
    path = service.data_dir / "trusted" / f"{node_id}.pem"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pem, encoding="utf-8")
    existing = Path(bundle).read_text(encoding="utf-8") if Path(bundle).is_file() else ""
    if pem.strip() not in existing:
        with Path(bundle).open("a", encoding="utf-8") as handle:
            handle.write("\n" + pem.strip() + "\n")


def _maybe_translate(request: Request, response):
    import json

    lang = (request.headers.get("x-fastagg-lang") or "ru").split(",")[0].strip().lower()
    if not lang.startswith("en"):
        return response
    media = (response.headers.get("content-type") or "").lower()
    if "application/json" not in media or "text/event-stream" in media:
        return response
    body = getattr(response, "body", None)
    if body is None:
        return response
    try:
        data = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return response
    from fast_aggregation.i18n import localize

    translated = localize(data, "en")
    headers = {}
    cookies = []
    for key, value in response.raw_headers:
        if key.lower() == b"set-cookie":
            cookies.append(value)
        elif key.lower() not in {b"content-length", b"content-type"}:
            headers[key.decode("latin-1")] = value.decode("latin-1")
    fresh = JSONResponse(translated, status_code=response.status_code, headers=headers)
    for cookie in cookies:
        fresh.raw_headers.append((b"set-cookie", cookie))
    return fresh


def _ollama_auth(service, request: Request) -> None:
    if not service.authorize_api(request.headers.get("authorization")):
        raise HTTPException(status_code=401, detail="Нужен ключ API")


def _ocr_binary_app(service):
    from fast_aggregation.coordinator.service import _ocr_binary

    return _ocr_binary(service)


def _download_tesseract(service) -> dict:
    from fast_aggregation.cluster.hetero import heavy_gate
    from fast_aggregation.cluster.v11 import install_tesseract
    from fast_aggregation.coordinator.live import _nodes_for_mix

    gate = heavy_gate("whisper", _nodes_for_mix(service))
    if not gate["ok"]:
        raise HTTPException(status_code=400, detail="Для распознавания текста мало памяти. Кластер при этом работает.")
    folder = service.data_dir / "tesseract"
    folder.mkdir(parents=True, exist_ok=True)
    job = {"status": "running", "detail": "Скачивание Tesseract"}
    service._ocr_job = job

    def work() -> None:
        try:
            opener = getattr(service, "_ocr_opener", None)
            installed = install_tesseract(folder, opener=opener, runner=getattr(service, "_tesseract_runner", None))
            job["status"] = "done"
            job["exe"] = installed["exe"]
            job["detail"] = installed["detail"]
        except Exception as exc:
            job["status"] = "error"
            job["detail"] = f"Tesseract не скачался: {exc}"
        service._ocr_job = dict(job)

    __import__("threading").Thread(target=work, name="fa-ocr", daemon=True).start()
    return job


def _infill(service, body: dict) -> dict:
    from fast_aggregation.cluster.hetero import heavy_gate
    from fast_aggregation.coordinator.live import _nodes_for_mix, slot_port

    prefix = str(body.get("prefix") or body.get("prompt") or "")
    suffix = str(body.get("suffix") or "")
    model = str(body.get("model") or "coder")
    hook = getattr(service, "_infill", None)
    if hook is not None:
        return hook(prefix, suffix, model)
    port = slot_port(service, model) or (service.engine_port if service.phase == "running" else None)
    if port is None:
        gate = heavy_gate("several", _nodes_for_mix(service))
        if not gate["ok"]:
            raise HTTPException(status_code=400, detail=gate["detail"])
        raise HTTPException(status_code=503, detail="Модель для дополнения кода не запущена. Кластер при этом жив.")
    try:
        response = httpx.post(
            f"http://127.0.0.1:{port}/infill",
            json={"prompt": prefix, "suffix": suffix, "n_predict": int(body.get("n_predict") or 64)},
            timeout=60,
            trust_env=False,
        )
        data = response.json()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Дополнение кода не ответило: {exc}") from exc
    text = ""
    if isinstance(data, dict):
        text = str(data.get("content") or "")
        if not text:
            try:
                text = data["choices"][0]["text"]
            except (KeyError, IndexError, TypeError):
                text = str(data)[:500]
    return {"content": text, "model": model}


async def _ollama_stream(service, request: Request, *, chat: bool) -> StreamingResponse:
    import json

    _ollama_auth(service, request)
    if service.phase != "running" and not getattr(service, "_model_slots", None):
        raise HTTPException(status_code=503, detail="Модель не запущена")
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Нужен JSON") from exc
    model = str(payload.get("model") or "local")
    if chat:
        messages = payload.get("messages") or []
    else:
        messages = [{"role": "user", "content": str(payload.get("prompt") or "")}]
    body = json.dumps({"model": model, "messages": messages, "stream": True}).encode("utf-8")
    port = getattr(service, "_traffic_port", None) or service.engine_port

    async def generate():
        hook = getattr(service, "_ollama_chunks", None)
        if hook is not None:
            for piece in hook(payload):
                yield (json.dumps(piece, ensure_ascii=False) + "\n").encode("utf-8")
            return
        client = httpx.AsyncClient(timeout=None)
        try:
            upstream = await client.send(
                client.build_request("POST", f"http://127.0.0.1:{port}/v1/chat/completions", content=body),
                stream=True,
            )
            async for line in upstream.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    yield json.dumps({"model": model, "done": True}).encode("utf-8") + b"\n"
                    break
                try:
                    chunk = json.loads(raw)
                    delta = chunk["choices"][0]["delta"].get("content") or ""
                except (KeyError, IndexError, TypeError, json.JSONDecodeError):
                    delta = ""
                if delta:
                    piece = {"model": model, "done": False}
                    if chat:
                        piece["message"] = {"role": "assistant", "content": delta}
                    else:
                        piece["response"] = delta
                    yield json.dumps(piece, ensure_ascii=False).encode("utf-8") + b"\n"
        finally:
            await client.aclose()

    return StreamingResponse(generate(), media_type="application/x-ndjson")


def _with_prompt_cache(body: bytes, service=None) -> bytes:
    import json

    from fast_aggregation.cluster.autodeploy import (
        default_sampling_for_ctx,
        is_small_ctx,
        trim_messages_for_ctx,
    )
    from fast_aggregation.cluster.v11 import prefix_key

    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body
    if not isinstance(payload, dict):
        return body
    payload.setdefault("cache_prompt", True)
    ctx = 0
    if service is not None:
        try:
            ctx = int(service.effective_ctx() if hasattr(service, "effective_ctx") else 0)
        except Exception:
            ctx = int((getattr(service, "_launch", None) or {}).get("ctx_size") or 0)
        if not ctx:
            ctx = int((getattr(service, "_launch", None) or {}).get("ctx_size") or 0)
    if payload.get("messages") and is_small_ctx(ctx):
        payload["messages"] = trim_messages_for_ctx(list(payload.get("messages") or []), ctx)
        defaults = default_sampling_for_ctx(ctx)
        for key, value in defaults.items():
            if payload.get(key) is None:
                payload[key] = value
    fmt = payload.get("response_format") if isinstance(payload.get("response_format"), dict) else {}
    schema = fmt.get("json_schema") if isinstance(fmt.get("json_schema"), dict) else {}
    body_schema = schema.get("schema") if isinstance(schema.get("schema"), dict) else None
    if body_schema and not payload.get("grammar"):
        from fast_aggregation.cluster.v11 import schema_to_gbnf

        payload["grammar"] = schema_to_gbnf(body_schema)
    if service is not None:
        key = prefix_key(payload.get("messages") or [])
        if key and key == getattr(service, "_prefix", ""):
            payload["cache_prompt"] = True
        if key:
            service._prefix = key
    return json.dumps(payload).encode("utf-8")


def _blank(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
