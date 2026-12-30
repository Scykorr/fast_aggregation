"""Оркестрация: опрос узлов, план памяти, запуск RPC и llama-server."""

from __future__ import annotations

import hmac
import json
import logging
import platform
import re
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path

import httpx

from fast_aggregation.cluster.catalog import recommend, summarize_capacity
from fast_aggregation.cluster.fit import assert_fits, estimate_need
from fast_aggregation.cluster.health import shed_reasons
from fast_aggregation.cluster.planner import plan_placement
from fast_aggregation.cluster.registry import NodeRegistry
from fast_aggregation.constants import COORDINATOR_PORT, DEFAULT_LLAMA_RELEASE, ENGINE_PORT, NODE_HTTP_PORT
from fast_aggregation.version import full_version, product_version
from fast_aggregation.coordinator.client import HttpNodeClient, NodeClient
from fast_aggregation.discovery.scan import hosts_in_cidr, scan_tcp
from fast_aggregation.errors import FastAggError, PlacementError, RuntimeError_
from fast_aggregation.models import NodeLimits, PlacementPlan, limits_from_dict, resources_from_dict
from fast_aggregation.node.service import NodeService
from fast_aggregation.resources.probe import normalize_arch
from fast_aggregation.runtime.commands import llama_server_argv, preview_command
from fast_aggregation.runtime.downloads import ensure_runtime, executable, missing_runtime_message, required_runtime_names
from fast_aggregation.runtime.processes import ManagedProcess, kill_process_tree, pid_alive, reap_orphaned_servers
from fast_aggregation.runtime.releases import engine_backend

log = logging.getLogger("fast_aggregation")

ProcessFactory = Callable[[list[str], Path | None, Path], ManagedProcess]
HealthCheck = Callable[[], bool]


class CoordinatorService:
    def __init__(
        self,
        *,
        registry: NodeRegistry,
        data_dir: Path,
        release: str = DEFAULT_LLAMA_RELEASE,
        engine_port: int = ENGINE_PORT,
        node: NodeService | None = None,
        client: NodeClient | None = None,
        background: bool = True,
        process_factory: ProcessFactory | None = None,
        health_check: HealthCheck | None = None,
        runtime_fetcher: Callable[[str, str, str, str], Path] | None = None,
        poll_interval: float = 3.0,
        token: str = "",
        pairing_code: str = "",
        fingerprint: str = "",
    ) -> None:
        self.registry = registry
        self.data_dir = data_dir
        self.release = release
        self.engine_port = engine_port
        self.node = node
        if node is not None:
            node._supervisor_delegate = self.supervise_once
        self.client = client or HttpNodeClient(token=token)
        self.background = background
        self._process_factory = process_factory or _default_process
        self._health_check = health_check
        self._runtime_fetcher = runtime_fetcher
        self.poll_interval = poll_interval
        self.token = token
        self.pairing_code = pairing_code
        self.fingerprint = fingerprint
        self.phase = "idle"
        self.error: str | None = None
        self.deploy = {"stage": "idle", "label": "", "detail": "", "percent": None, "nodes": []}
        self.plan: PlacementPlan | None = None
        self.engine: ManagedProcess | None = None
        self._started_remote: list[tuple[str, int, str]] = []
        self._started_aux: list[tuple[str, int, str]] = []
        self._reap_orphans()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._launch: dict | None = None
        self._restarts = 0
        self._degrade_not_before = 0.0
        self._poll_ticks = 0
        self._pair_fails = 0
        self._pair_locked_until = 0.0
        self.public_host = "127.0.0.1"
        self.public_port = COORDINATOR_PORT
        self.trusted_bundle: Path | None = None
        self.models_dir: Path | None = None
        self.allow_download = False
        self._rollout_job = None
        self._load_rollout_job()
        from fast_aggregation.coordinator.live import load_metrics

        load_metrics(self)
        self.auth_enabled = False
        self._sessions: dict[str, dict] = {}
        self._running_gpu_mb = 0.0
        self._autostart = True
        self._profile: dict | None = None
        self._load_auth()
        self._load_sessions()

    def _load_auth(self) -> None:
        path = self.data_dir / "auth.json"
        if not path.is_file():
            self.auth_enabled = False
            return
        try:
            import json

            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.auth_enabled = False
            return
        self.auth_enabled = bool(data.get("enabled")) if isinstance(data, dict) else False

    def set_auth_enabled(self, enabled: bool) -> dict:
        import json

        self.auth_enabled = bool(enabled)
        path = self.data_dir / "auth.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"enabled": self.auth_enabled}, ensure_ascii=False), encoding="utf-8")
        return {"auth_enabled": self.auth_enabled}

    def _load_sessions(self) -> None:
        import json

        path = self.data_dir / "sessions.json"
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(data, dict):
            self._sessions = {str(key): value for key, value in data.items() if isinstance(value, dict)}

    def _save_sessions(self) -> None:
        import json

        path = self.data_dir / "sessions.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._sessions, ensure_ascii=False), encoding="utf-8")

    def _reap_orphans(self) -> None:
        try:
            reap_orphaned_servers(self.data_dir / "runtimes", pid_file=self.data_dir / "servers.pids")
        except Exception:
            log.exception("Проверка осиротевших процессов llama.cpp не выполнена")

    def start_background(self) -> None:
        self.publish_local()
        self._load_persisted_roles()
        if not self.background or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="fa-poll", daemon=True)
        self._thread.start()
        self._supervisor_thread = threading.Thread(target=self._supervisor_loop, name="fa-supervisor", daemon=True)
        self._supervisor_thread.start()
        self._schedule_restore()

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
        restore = getattr(self, "_restore_thread", None)
        if restore is not None:
            restore.join(timeout=2)
            self._restore_thread = None
        try:
            self.stop_cluster()
        except FastAggError:
            pass
        if self.node is not None:
            self.node.stop_rpc()

    def publish_local(self) -> None:
        if self.node is None:
            return
        described = self.node.describe()
        host = str(described.get("advertise_host") or "")
        own = str(described.get("node_id") or "")
        for tracked in list(self.registry.cluster_nodes()):
            if host and tracked.host == host and tracked.node_id != own:
                self.registry.remove(tracked.node_id)
        self.apply_payload(described, manual=False)
        if own:
            self.registry.mark_error(own, "")

    def refresh_local_node(self, *, deep: bool = False) -> None:
        """Освежить собственный узел без долгого опроса.

        После сна/смены Wi‑Fi ``last_seen`` мог протухнуть по TTL, и планировщик
        ошибочно писал «Узел … не в сети и пропущен». Лёгкий touch + кэш ресурсов
        достаточно, чтобы живой локальный узел снова участвовал в плане.
        """

        if self.node is None:
            return
        if deep:
            self.publish_local()
            return
        settings = self.node.settings
        own = str(getattr(settings, "node_id", "") or "")
        if not own:
            return
        host = str(
            getattr(settings, "advertise_host", None)
            or getattr(self, "public_host", "")
            or ""
        )
        resources = getattr(self.node, "resources", None)
        tracked = self.registry.get(own)
        if tracked is None and callable(getattr(self.node, "describe", None)):
            # Ещё нет записи — один раз зарегистрировать через describe.
            self.publish_local()
            return
        self.registry.upsert_details(
            own,
            name=str(getattr(settings, "name", None) or (tracked.name if tracked else own) or own),
            host=host or (tracked.host if tracked else "") or "127.0.0.1",
            http_port=int(getattr(settings, "http_port", 0) or (tracked.http_port if tracked else 0) or 0),
            rpc_port=int(getattr(settings, "rpc_port", 0) or (tracked.rpc_port if tracked else 0) or 0),
            resources=resources if resources is not None else (tracked.resources if tracked else None),
            preferred_backend=str(
                getattr(settings, "preferred_backend", None)
                or (tracked.preferred_backend if tracked else None)
                or "auto"
            ),
            max_vram_mb=getattr(settings, "max_vram_mb", None),
            set_max_vram=getattr(settings, "max_vram_mb", None) is not None,
            seen=True,
        )
        self.registry.touch(own)
        self.registry.mark_error(own, "")

    def listed_nodes(self) -> list[dict]:
        from fast_aggregation.cluster.rollout import collapse_nodes

        self.refresh_local_node()
        own = self.node.settings.node_id if self.node is not None else ""
        rows = collapse_nodes(self.registry.public_nodes(), own, str(getattr(self, "public_host", "") or ""))
        for row in rows:
            seen = getattr(self, "_link_seen", {}) or {}
            node_id = str(row.get("node_id") or "")
            if node_id in seen:
                row["bandwidth_at"] = seen[node_id]
            if own and str(row.get("node_id") or "") == own:
                row["local"] = True
                row["online"] = True
                row["availability"] = "ok" if (row.get("rpc") or {}).get("running") else "starting"
                rpc = row.get("rpc") if isinstance(row.get("rpc"), dict) else {}
                if not rpc.get("running"):
                    row["availability"] = "starting"
                    row["online"] = True
            view = (getattr(self, "_process_views", {}) or {}).get(node_id) or {}
            if view:
                row["processes"] = list(view.get("rows") or [])
                row["process_banner"] = view.get("banner") or ""
            if own and node_id == own:
                row["processes"] = list(getattr(self, "_process_rows", []) or [])
                row["process_banner"] = getattr(self, "_process_banner", "") or ""
                row["local"] = True
            extra = (getattr(self, "_net_notes", {}) or {}).get(node_id) or {}
            if extra:
                row["link_mbps"] = extra.get("link_mbps")
                row["health_ms"] = extra.get("health_ms")
                ping = extra.get("ping") or {}
                row["ping_ms"] = ping.get("ms")
                row["ping_detail"] = ping.get("detail") or ""
            warning = (getattr(self, "_rpc_mem_warnings", {}) or {}).get(node_id) or ""
            if own and node_id == own and self.node is not None:
                warning = warning or (getattr(self.node, "rpc_mem_warning", None) or "")
            if warning:
                rpc = dict(row.get("rpc") or {})
                rpc["mem_warning"] = warning
                row["rpc"] = rpc
        return rows

    def apply_payload(self, payload: dict, *, manual: bool) -> None:
        resources = None
        if isinstance(payload.get("resources"), dict):
            resources = resources_from_dict(payload["resources"])
        rpc = payload.get("rpc") if isinstance(payload.get("rpc"), dict) else {}
        node_id = str(payload.get("node_id") or "")
        if not node_id:
            raise FastAggError("Ответ узла не содержит node_id")
        self.registry.upsert_details(
            node_id,
            name=str(payload.get("name") or node_id),
            host=str(payload.get("advertise_host") or payload.get("host") or ""),
            http_port=int(payload.get("http_port") or 0),
            rpc_port=int(payload.get("rpc_port") or 0),
            resources=resources,
            preferred_backend=str(payload.get("preferred_backend") or "auto"),
            rpc_running=bool(rpc.get("running")),
            rpc_backend=rpc.get("backend"),
            rpc_error=rpc.get("error") or "",
            rpc_pid=int(rpc["pid"]) if rpc.get("pid") else 0,
            resource_error=str(payload.get("probe_error") or ""),
            manual=manual,
            paired=bool(payload["paired"]) if "paired" in payload else None,
            summary=str(payload.get("summary") or "") or None,
            version=str(payload["version"]) if payload.get("version") else None,
            mac=str(payload.get("mac") or "") or None,
            rpc_cache=payload.get("rpc_cache") if isinstance(payload.get("rpc_cache"), dict) else None,
            max_vram_mb=payload.get("max_vram_mb"),
            set_max_vram="max_vram_mb" in payload,
        )
        notes = getattr(self, "_firewall_notes", None)
        if not isinstance(notes, dict):
            notes = {}
            self._firewall_notes = notes
        banner = str(payload.get("firewall_banner") or "")
        if banner:
            notes[node_id] = banner
        else:
            notes.pop(node_id, None)
        if "processes" in payload or payload.get("process_banner"):
            views = getattr(self, "_process_views", None)
            if not isinstance(views, dict):
                views = {}
                self._process_views = views
            views[node_id] = {
                "rows": list(payload.get("processes") or []),
                "banner": str(payload.get("process_banner") or ""),
            }

    def add_manual(self, address: str) -> dict:
        host, port = parse_address(address)
        payload = self.client.fetch(host, port)
        payload["advertise_host"] = host
        payload["http_port"] = port
        self.apply_payload(payload, manual=True)
        node_id = str(payload.get("node_id"))
        tracked = self.registry.get(node_id)
        if tracked is None:
            raise FastAggError("Узел не попал в реестр")
        return tracked.to_public(time.time(), self.registry.ttl)

    def remove_node(self, node_id: str) -> None:
        if self.node is not None and node_id == self.node.settings.node_id:
            raise FastAggError("Локальный узел координатора остаётся в списке, пока координатор запущен")
        if not self.registry.remove(node_id):
            raise FastAggError("Узел не найден")

    def preview_plan(self, *, allow_cpu: bool, reserve_mb: int, need_mb: float | None = None) -> PlacementPlan:
        self.refresh_local_node()
        nodes = self._nodes_after_aux()
        notes = getattr(self, "_net_notes", {}) or {}
        for node in nodes:
            extra = notes.get(node.node_id) or {}
            link = extra.get("link_mbps")
            if link and not node.bandwidth_mbps:
                node.bandwidth_mbps = float(link)
            elif link and node.bandwidth_mbps:
                node.bandwidth_mbps = min(float(node.bandwidth_mbps), float(link))
        extra = int(float((getattr(self, "_profile", None) or {}).get("vram_reserve_gb") or 0) * 1024)
        return plan_placement(
            nodes,
            allow_cpu=allow_cpu,
            reserve_mb=int(reserve_mb or 0) + extra,
            need_mb=need_mb,
        )

    def generation_queue(self):
        from fast_aggregation.api.queue import GenerationQueue

        queue = getattr(self, "_gen_queue", None)
        if queue is None:
            queue = GenerationQueue()
            self._gen_queue = queue
        return queue

    def tune_queue(self) -> None:
        queue = self.generation_queue()
        if self.uses_replicas():
            replicas = getattr(self, "_replicas", []) or []
            ready = [item for item in replicas if item.get("state") == "available"]
            queue.limit = max(1, len(ready) or len(replicas) or 1)
        else:
            queue.limit = 1

    def _nodes_after_aux(self):
        from dataclasses import replace

        from fast_aggregation.cluster.roles import reserve_mb, reserve_ram_mb

        nodes = self.registry.cluster_nodes()
        roles = getattr(self, "_roles", {}) or {}
        vram_reserved = reserve_mb(roles)
        ram_reserved = reserve_ram_mb(roles)
        if not vram_reserved and not ram_reserved:
            return nodes
        adjusted = []
        for node in nodes:
            vram_take = vram_reserved.get(node.node_id, 0)
            ram_take = ram_reserved.get(node.node_id, 0)
            resources = node.resources
            if (vram_take <= 0 and ram_take <= 0) or resources is None:
                adjusted.append(node)
                continue
            left = vram_take
            gpus = []
            for gpu in resources.gpus:
                free = gpu.vram_free_mb or 0
                used = min(free, left)
                gpus.append(replace(gpu, vram_free_mb=free - used))
                left -= used
            ram = max(0, resources.ram_available_mb - ram_take)
            adjusted.append(replace(node, resources=replace(resources, gpus=gpus, ram_available_mb=ram)))
        return adjusted

    def _route_warnings(self) -> list[str]:
        from fast_aggregation.bindpick import egress_ip, lan_adapters, route_warning

        adapters = lan_adapters()
        warnings = []
        for node in self.registry.cluster_nodes():
            if not node.host or node.host.startswith("127."):
                continue
            text = route_warning(node.host, adapters, egress_ip(node.host))
            if text:
                warnings.append(text)
        return warnings

    def _local_rpc_host(self) -> str:
        if self.node is None:
            return "127.0.0.1"
        host = self.node.settings.bind_host
        return host if host and host != "0.0.0.0" else "127.0.0.1"

    def _prepare_local_for_plan(self) -> None:
        """Свой RPC должен успеть открыть порт. Иначе план теряет видеокарту координатора."""

        if self.node is None:
            return
        deadline = time.monotonic() + 12
        while True:
            self.publish_local()
            process = self.node._process
            if process is not None and process.running():
                return
            try:
                self.node.ensure_rpc_once(online=False)
            except Exception as exc:
                log.info("Локальный RPC ещё не поднялся: %s", exc)
            process = self.node._process
            if process is not None and process.running():
                self.publish_local()
                return
            if time.monotonic() >= deadline:
                raise FastAggError("Локальный RPC ещё запускается. План без этой видеокарты не строю.")
            time.sleep(0.4)

    def set_models_dir(self, path: str) -> dict:
        from fast_aggregation.instance import read_state, write_state

        folder = Path(path).expanduser()
        if not str(folder).strip():
            raise FastAggError("Укажите папку моделей")
        folder.mkdir(parents=True, exist_ok=True)
        self.models_dir = folder
        state = read_state(self.data_dir)
        state["models_dir"] = str(folder)
        write_state(self.data_dir, state)
        return {"directory": str(folder)}

    def rag_state(self) -> dict:
        from fast_aggregation.instance import read_state
        from fast_aggregation.ragstack import windows_to_wsl

        saved = read_state(self.data_dir)
        path = str(saved.get("rag_path") or r"D:\RAG 5060")
        return {
            "path": path,
            "wsl_path": windows_to_wsl(path),
            "distro": str(saved.get("rag_distro") or "Ubuntu-24.04"),
            "autostart": bool(saved.get("rag_autostart")),
            "enabled": bool(saved.get("rag_cluster")),
            "backend": str(getattr(self, "_rag_backend", "") or saved.get("rag_backend") or ""),
            "health": str(getattr(self, "_rag_health", "") or ""),
            "log": list(getattr(self, "_rag_log", []) or saved.get("rag_log") or []),
            "detected": self._rag_detected(),
            "docker_url": f"http://host.docker.internal:{int(getattr(self, 'api_port', 11435) or 11435)}",
            "listen_url": "http://127.0.0.1:28080",
        }

    def _rag_detected(self) -> bool:
        from fast_aggregation.instance import read_state

        saved = read_state(self.data_dir)
        saved_path = Path(str(saved.get("rag_path") or r"D:\RAG 5060"))
        if (saved_path / "docker-compose.yml").is_file() or (saved_path / "docker-compose.fastagg.yml").is_file():
            return True
        import httpx

        try:
            response = httpx.get("http://127.0.0.1:28080/", timeout=0.6, trust_env=False)
        except (httpx.HTTPError, OSError):
            return False
        return response.status_code < 500

    def prepare_rag(self) -> dict:
        """Один щелчок: чат, если его нет, плюс эмбеддинг и реранкер."""

        notes = [f"Для Docker: {self.rag_state()['docker_url']}"]
        if self.phase != "running":
            saved = dict(getattr(self, "_persisted_llm", None) or {})
            if saved.get("model_path") or saved.get("hf_repo"):
                try:
                    self.start_cluster(
                        model_path=saved.get("model_path"),
                        hf_repo=saved.get("hf_repo"),
                        ctx_size=saved.get("ctx_size"),
                        parallel=int(saved.get("parallel") or 1),
                        allow_cpu=bool(saved.get("allow_cpu")),
                        reserve_mb=int(saved.get("reserve_mb") or 512),
                        cache_type=str(saved.get("cache_type") or "f16"),
                        cache_reuse=int(saved.get("cache_reuse") or 256),
                        slot_save_path=saved.get("slot_save_path") or None,
                        placement=str(saved.get("placement") or "auto"),
                        moe=bool(saved.get("moe")),
                        tune=bool(saved.get("tune")),
                        disable_thinking=bool(saved.get("disable_thinking")),
                    )
                    notes.append(f"Запущена сохранённая модель {Path(str(saved.get('model_path') or saved.get('hf_repo'))).name}")
                except FastAggError as exc:
                    notes.append(str(exc))
            else:
                chat = self._first_chat_model()
                if chat is not None:
                    try:
                        self.start_cluster(
                            model_path=str(chat),
                            hf_repo=None,
                            ctx_size=4096,
                            parallel=1,
                            allow_cpu=False,
                            reserve_mb=512,
                        )
                        notes.append(f"Запущен {chat.name}")
                    except FastAggError as exc:
                        notes.append(str(exc))
                else:
                    notes.append("Чат-модели в папках нет")
        for role in ("embedding", "rerank"):
            try:
                spec = self.prepare_role(role)
                notes.append(f"{role}: {spec.get('detail') or spec.get('status')}")
            except FastAggError as exc:
                notes.append(f"{role}: {exc}")
        self._rag_note(" ".join(notes))
        state = self.rag_state()
        state["notes"] = notes
        return state

    def prepare_role(self, role: str, node_id: str | None = None, device: str = "") -> dict:
        from fast_aggregation.cluster.modelfolders import find_gguf
        from fast_aggregation.cluster.roles import SUGGESTED_ROLES

        if role not in SUGGESTED_ROLES:
            raise FastAggError("Роль должна быть embedding или rerank")
        self._reset_role_check(role)
        spec = SUGGESTED_ROLES[role]
        found = find_gguf(self.model_folders(), str(spec["gguf"]))
        if found is None:
            job = self.start_role_download(role)
            return {"role": role, "status": "downloading", "detail": job.get("detail") or "Скачивание", "job": job}
        chosen = None if not node_id or node_id == "auto" else node_id
        return self.assign_role(role, chosen, str(found), pin=bool(chosen), device=device)

    def start_role_download(self, role: str) -> dict:
        from fast_aggregation.cluster.roles import SUGGESTED_ROLES

        spec = SUGGESTED_ROLES[role]
        dest_dir = self.models_dir or (self.data_dir / "models")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / str(spec["gguf"])
        job = {"role": role, "file": dest.name, "done": 0, "total": 0, "status": "running", "detail": "Скачивание"}
        self._role_job = job

        def work() -> None:
            from fast_aggregation.cluster.fetchfile import download_resume

            try:
                def progress(done: int, total: int) -> None:
                    job["done"] = done
                    job["total"] = total
                    job["detail"] = f"{done // (1024 * 1024)} МиБ"

                download_resume(str(spec["url"]), dest, on_progress=progress)
                assigned = self.assign_role(role, None, str(dest))
                job["status"] = "done"
                job["detail"] = assigned.get("node_label") or "назначено"
            except Exception as exc:
                job["status"] = "error"
                job["detail"] = str(exc)

        threading.Thread(target=work, name="fa-role-download", daemon=True).start()
        return job

    def _first_chat_model(self) -> Path | None:
        from fast_aggregation.cluster.roles import SUGGESTED_ROLES

        skip = {str(item["gguf"]).lower() for item in SUGGESTED_ROLES.values()}
        files: list[Path] = []
        for folder in self.model_folders():
            if not folder.is_dir():
                continue
            files.extend(path for path in folder.rglob("*.gguf") if path.is_file() and path.name.lower() not in skip)
        if not files:
            return None
        files.sort(key=lambda path: path.stat().st_size)
        return files[0]

    def set_adapter(self, ip: str) -> dict:
        from fast_aggregation.bindpick import lan_adapters, pick_lan_adapter
        from fast_aggregation.instance import read_state, write_state

        chosen = pick_lan_adapter(lan_adapters(), ip)
        if chosen is None:
            raise FastAggError("Такой сетевой интерфейс не найден")
        self.public_host = chosen.ip
        self.adapter_name = chosen.name
        self.adapter_manual = True
        if self.node is not None:
            self.node.settings.advertise_host = chosen.ip
            self.node.settings.bind_host = chosen.ip
        state = read_state(self.data_dir)
        state["adapter_ip"] = chosen.ip
        state["adapter_name"] = chosen.name
        write_state(self.data_dir, state)
        return {"adapter": chosen.name, "ip": chosen.ip, "manual": True}

    def reconcile_adapter(self) -> None:
        if getattr(self, "adapter_manual", False) or self.phase == "running":
            return
        from fast_aggregation.bindpick import choose_fastest_for_nodes, lan_adapters

        ips = [node.host for node in self.registry.cluster_nodes() if node.host and not node.host.startswith("127.")]
        if not ips:
            return
        chosen = choose_fastest_for_nodes(lan_adapters(), ips)
        if chosen is None or chosen.ip == getattr(self, "public_host", ""):
            return
        self.public_host = chosen.ip
        self.adapter_name = chosen.name
        if self.node is not None:
            self.node.settings.advertise_host = chosen.ip
            self.node.settings.bind_host = chosen.ip

    def program_update_status(self) -> dict:
        from fast_aggregation.cluster.program_update import choose_update_source, local_installer

        folder = self.data_dir / "updates"
        local = local_installer(folder)
        lan = ""
        if getattr(self, "public_host", "") and local is not None:
            lan = f"{self._dashboard_scheme()}://{self.public_host}:{getattr(self, 'public_port', 47080)}/updates/setup.exe"
        plan = choose_update_source(local=local, lan_url="", github_url="", online=False)
        plan["job"] = getattr(self, "_update_job", None)
        plan["lan_url"] = lan
        return plan

    def begin_program_update(self, url: str = "") -> dict:
        from fast_aggregation.cluster.program_update import choose_update_source, local_installer, silent_install_argv

        folder = self.data_dir / "updates"
        folder.mkdir(parents=True, exist_ok=True)
        local = local_installer(folder)
        source = choose_update_source(
            local=None if url else local,
            lan_url=url,
            github_url="",
            online=False,
        )
        if source["source"] == "none" and not url:
            from fast_aggregation.cluster.program_update import github_small_installer_url
            from fast_aggregation.recovery import internet_open

            if internet_open(timeout=1.5):
                found = github_small_installer_url()
                if found:
                    source = {"source": "github", "url": found, "path": ""}
        if source["source"] == "none":
            raise FastAggError(source.get("detail") or "Установщик не найден")
        job = {"status": "running", "detail": source["source"], "source": source}
        self._update_job = job

        def work() -> None:
            try:
                installer = Path(source["path"]) if source.get("path") else folder / "fastagg-setup.exe"
                if source.get("url"):
                    from fast_aggregation.cluster.fetchfile import download_resume

                    download_resume(source["url"], installer)
                if not installer.is_file():
                    raise FastAggError("Файл установщика не появился")
                import subprocess

                subprocess.Popen(silent_install_argv(installer))
                job["status"] = "done"
                job["detail"] = "Установщик запущен. Программа перезапустится после установки."
            except Exception as exc:
                job["status"] = "error"
                job["detail"] = str(exc)

        threading.Thread(target=work, name="fa-setup-update", daemon=True).start()
        return job

    def _reach_reason(self, host: str, port: int, http_error: str) -> dict:
        from fast_aggregation.cluster.reach import explain_unreachable

        probe = getattr(self, "_reach_probe", None)
        if probe is not None:
            ping_ok, tcp = probe(host, port)
        else:
            from fast_aggregation.cluster.reach import probe_host

            ping_ok, tcp = probe_host(host, port)
        mismatch = False
        tracked = next((item for item in self.registry.cluster_nodes() if item.host == host), None)
        if tracked is not None and tracked.resources is not None:
            from fast_aggregation.version import versions_differ

            node = self.registry.get(tracked.node_id)
            if node is not None:
                mismatch = versions_differ(node.version)
        reason = explain_unreachable(ping_ok=ping_ok, tcp=tcp, http_error=http_error, version_mismatch=mismatch)
        if reason.get("code") == "firewall":
            from fast_aggregation.cluster.reach import firewall_command
            from fast_aggregation.netinfo import local_ipv4_addresses

            reason["command"] = firewall_command()
            reason["local"] = host in set(local_ipv4_addresses())
        return reason

    def fix_firewall(self, host: str) -> dict:
        from fast_aggregation.cluster.reach import firewall_command
        from fast_aggregation.netinfo import local_ipv4_addresses

        if host not in set(local_ipv4_addresses()):
            return {"applied": False, "command": firewall_command(), "detail": "Это чужой компьютер. Команду нужно выполнить на нём."}
        import subprocess

        command = firewall_command()
        completed = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=15)
        if completed.returncode != 0:
            raise FastAggError(completed.stderr.strip() or completed.stdout.strip() or "Не удалось добавить правило")
        return {"applied": True, "command": command, "detail": "Правило брандмауэра добавлено"}

    def chats_view(self) -> list:
        import json

        path = self.data_dir / "chats.json"
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return data if isinstance(data, list) else []

    def save_chats(self, chats: list) -> dict:
        import json

        path = self.data_dir / "chats.json"
        path.write_text(json.dumps(chats, ensure_ascii=False), encoding="utf-8")
        return {"saved": len(chats)}

    def presets_view(self) -> dict:
        import json

        path = self.data_dir / "presets.json"
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def save_preset(self, model: str, preset: dict) -> dict:
        import json

        name = (model or "").strip()
        if not name:
            raise FastAggError("Нужно имя модели")
        stored = self.presets_view()
        stored[name] = {
            "system": str(preset.get("system") or ""),
            "temperature": preset.get("temperature"),
            "top_p": preset.get("top_p"),
            "max_tokens": preset.get("max_tokens"),
            "ctx": preset.get("ctx"),
        }
        (self.data_dir / "presets.json").write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
        return stored[name]

    def cluster_panel(self) -> list[dict]:
        roles = getattr(self, "_roles", {}) or {}
        by_node: dict[str, list[str]] = {}
        for spec in roles.values():
            label = str(spec.get("node_label") or spec.get("node") or "")
            role = str(spec.get("role") or "")
            if label and role:
                by_node.setdefault(label, []).append(role)
        mode = "реплики" if self.uses_replicas() else ("разделение" if self.plan and len({d.node_id for d in self.plan.devices}) > 1 else "один узел")
        if self.plan is not None:
            for device in self.plan.devices:
                by_node.setdefault(device.node_name, [])
                if "llm" not in by_node[device.node_name]:
                    by_node[device.node_name].append("llm:" + mode)
        names = {"embedding": "эмбеддинги", "rerank": "ранжирование"}
        rows = []
        for node in self.listed_nodes():
            res = node.get("resources") or {}
            gpus = res.get("gpus") or []
            gpu = _discrete_gpu(gpus)
            label = str(node.get("label") or node.get("name") or node.get("host"))
            raw: list[str] = []
            for key in (str(node.get("name") or ""), label):
                for item in by_node.get(key, []):
                    if item not in raw:
                        raw.append(item)
            roles = []
            for item in raw:
                if item.startswith("llm:"):
                    roles.append("LLM, " + item.split(":", 1)[1])
                else:
                    roles.append(names.get(item, item))
            rows.append(
                {
                    "name": label,
                    "host": node.get("host"),
                    "online": node.get("online"),
                    "vram_free_mb": gpu.get("vram_free_mb"),
                    "vram_total_mb": gpu.get("vram_total_mb"),
                    "utilization": gpu.get("utilization"),
                    "temperature_c": gpu.get("temperature_c"),
                    "roles": roles,
                    "reach": node.get("reach"),
                    "last_error": node.get("last_error"),
                    "rpc_cache": node.get("rpc_cache"),
                }
            )
        return rows

    def diagnostics_text(self) -> str:
        """Один текст для буфера: версии, роли, журналы и форма запуска. Без паролей и токенов."""

        lines = [f"fastagg {full_version()}"]
        view = self.integration_view()
        for key, title in (("llm", "Модель"), ("embedding", "Эмбеддинги"), ("reranker", "Реранкер")):
            row = view.get(key) or {}
            check = row.get("check") or {}
            lines.append(
                f"{title}: state={row.get('state') or row.get('status') or ''} node={row.get('node_name') or row.get('node_label') or ''} error={row.get('error') or check.get('error') or ''}"
            )
            if check.get("detail"):
                lines.append(f"  проверка: {check.get('detail')}")
        lines.append("Узлы:")
        for node in self.listed_nodes():
            lines.append(
                f"- {node.get('label') or node.get('name')} {node.get('host')} версия {node.get('version') or 'н/д'} online={node.get('online')}"
            )
        update = self.cluster_update_view()
        if update.get("banner") or update.get("manual"):
            lines.append("Версии различаются.")
            if update.get("manual_text"):
                lines.append(str(update["manual_text"]))
        profile = self.profile_view()
        for secret in ("token", "password", "hf_token"):
            profile.pop(secret, None)
        lines.append("Форма запуска: " + ", ".join(f"{key}={profile.get(key)}" for key in ("ctx_size", "cache_type", "placement", "moe", "disable_thinking", "model_path")))
        cluster = self.cluster_view()
        lines.append("Состояние кластера: " + str(cluster.get("llm") or {}))
        slots = cluster.get("slots") or {}
        lines.append(f"Слоты: занято {slots.get('busy', 0)} из {slots.get('total', 0)}, {slots.get('elapsed_sec', 0)} с, зависание={slots.get('hung')}")
        try:
            from fast_aggregation.api.bridge import ServiceBridge

            lines.append("health: " + str(ServiceBridge(self).health()))
        except Exception as exc:
            lines.append(f"health: {exc}")
        props = self._engine_props() if hasattr(self, "_engine_props") else {}
        if props:
            lines.append("props: " + str({key: props.get(key) for key in ("n_ctx", "total_slots", "kv_unified", "model_path") if key in props or True}))
        snap = self.engine_snapshot()
        lines.append("slots: " + str(snap.get("slots") or []))
        launch = self._launch or {}
        lines.append("Последний запуск: " + ", ".join(f"{key}={launch.get(key)}" for key in ("model_path", "ctx_size", "parallel", "cache_type", "placement")))
        from fast_aggregation.cluster.crashlog import last_crash, load_crashes

        crash = last_crash(self.data_dir)
        if crash:
            lines.append(
                f"Последнее падение: {crash.get('at')} {crash.get('role')} код {crash.get('code')}"
            )
            if crash.get("tail"):
                lines.append(str(crash.get("tail")))
        history = load_crashes(self.data_dir)
        if history:
            lines.append(f"Сбоев в журнале: {len(history)}")
        logs = self.data_dir / "logs"
        for name in ("llama-server.log", "llama-server-next.log", "rpc-server.log"):
            path = logs / name
            if path.is_file():
                tail = path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
                lines.append(f"Хвост {name}:")
                lines.extend(tail)
        for role in ("embedding", "rerank", "llm"):
            excerpt = self._aux_log_excerpt(role) if role != "llm" else ""
            if role == "llm" and self.engine is not None:
                excerpt = " | ".join(self.engine.tail(8))
            if excerpt:
                lines.append(f"Журнал {role}: {excerpt}")
        roles = getattr(self, "_roles", {}) or {}
        for role, spec in roles.items():
            if spec.get("log_tail"):
                lines.append(f"Последний журнал запуска {role}: {spec.get('log_tail')}")
        from fast_aggregation.cluster.diagnostics import redact

        return redact("\n".join(lines))

    def diagnostics_zip(self) -> bytes:
        import io
        import json
        import zipfile

        from fast_aggregation.cluster.diagnostics import redact

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("coordinator/state.json", redact(json.dumps(self.cluster_update_view(), ensure_ascii=False, default=str)))
            logs = self.data_dir / "logs"
            if logs.is_dir():
                for path in logs.glob("*.log"):
                    try:
                        archive.writestr("coordinator/logs/" + path.name, redact(path.read_text(encoding="utf-8", errors="replace")[-20000:]))
                    except OSError:
                        continue
            from fast_aggregation.instance import log_dir

            program_logs = log_dir()
            if program_logs.is_dir():
                for name in ("coordinator.log", "node.log"):
                    path = program_logs / name
                    if not path.is_file():
                        continue
                    try:
                        archive.writestr(
                            "program-logs/" + name,
                            redact(path.read_text(encoding="utf-8", errors="replace")[-20000:]),
                        )
                    except OSError:
                        continue
            for name in ("coordinator.json", "roles.json", "membership.json", "node.json", "limits.json"):
                file = self.data_dir / name
                if file.is_file():
                    archive.writestr("coordinator/" + name, redact(file.read_text(encoding="utf-8", errors="replace")))
            for node in self.registry.public_nodes():
                label = str(node.get("host") or node.get("name") or "node")
                archive.writestr(
                    f"nodes/{label}.json",
                    redact(json.dumps({"name": node.get("label") or node.get("name"), "host": node.get("host"), "version": node.get("version"), "last_error": node.get("last_error"), "reach": node.get("reach"), "rpc": node.get("rpc")}, ensure_ascii=False)),
                )
        return buffer.getvalue()

    def documents_view(self) -> list[dict]:
        rows = []
        for item in self._doc_store():
            rows.append({"file": item.get("file"), "chunks": len(item.get("chunks") or [])})
        return rows

    def ingest_document(self, name: str, data: bytes) -> dict:
        from fast_aggregation.cluster.documents import chunk_document, extract_text

        safe = Path(name).name
        suffix = safe.lower().rsplit(".", 1)[-1]
        if suffix not in {"pdf", "txt", "md", "docx"}:
            raise FastAggError("Нужен файл PDF, TXT, MD или DOCX")
        pages = extract_text(safe, data)
        if not any(str(page.get("text") or "").strip() for page in pages):
            from fast_aggregation.cluster.v11 import ocr_text

            hook = getattr(self, "_ocr", None)
            binary = self.data_dir / "tesseract" / ("tesseract.exe" if __import__("os").name == "nt" else "tesseract")
            try:
                text = ocr_text(data, runner=hook, binary=_ocr_binary(self))
            except FastAggError as exc:
                raise FastAggError(str(exc)) from exc
            pages = [{"page": 1, "text": text}]
        chunks = chunk_document(safe, pages)
        if not chunks:
            raise FastAggError("В файле нет текста")
        vectors = self._embed_texts([chunk["text"] for chunk in chunks])
        if len(vectors) != len(chunks):
            raise FastAggError("Эмбеддинг вернул не все фрагменты")
        store = [item for item in self._doc_store() if item.get("file") != safe]
        store.append({"file": safe, "chunks": chunks, "vectors": vectors})
        self._write_docs(store)
        return {"file": safe, "pages": len(pages), "chunks": len(chunks)}

    def add_collection_file(self, name: str, filename: str, data: bytes) -> dict:
        from fast_aggregation.cluster.documents import chunk_document, extract_text
        from fast_aggregation.cluster.v11 import collection_docs, ocr_text, save_collection_docs

        safe = Path(filename).name
        suffix = safe.lower().rsplit(".", 1)[-1]
        if suffix in {"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"}:
            text = ocr_text(data, runner=getattr(self, "_ocr", None), binary=_ocr_binary(self))
            pages = [{"page": 1, "text": text}]
        elif suffix in {"pdf", "txt", "md", "docx"}:
            pages = extract_text(safe, data)
            if not any(str(page.get("text") or "").strip() for page in pages):
                text = ocr_text(data, runner=getattr(self, "_ocr", None), binary=_ocr_binary(self))
                pages = [{"page": 1, "text": text}]
        else:
            raise FastAggError("В коллекцию можно положить PDF, TXT, MD, DOCX или картинку")
        chunks = chunk_document(safe, pages)
        if not chunks:
            raise FastAggError("В файле нет текста")
        vectors = self._embed_texts([chunk["text"] for chunk in chunks])
        docs = [item for item in collection_docs(self, name) if item.get("file") != safe]
        docs.append({"file": safe, "chunks": chunks, "vectors": vectors})
        saved = save_collection_docs(self, name, docs)
        saved["chunks"] = len(chunks)
        return saved

    def document_context(self, query: str, k: int = 4, collection: str = "") -> dict:
        from fast_aggregation.cluster.documents import apply_rerank, citation_block, top_chunks

        chunks: list[dict] = []
        vectors: list[list[float]] = []
        if collection:
            from fast_aggregation.cluster.v11 import collection_docs

            source = collection_docs(self, collection)
        else:
            source = self._doc_store()
        for item in source:
            chunks.extend(item.get("chunks") or [])
            vectors.extend(item.get("vectors") or [])
        if not chunks:
            return {"chunks": [], "prompt": ""}
        query_vector = self._embed_texts([query])[0]
        picked = top_chunks(query_vector, chunks, vectors, k=8)
        hook = getattr(self, "_reranker", None)
        if hook is not None:
            picked = apply_rerank(picked, hook(query, [row["text"] for row in picked]))
        else:
            try:
                from fast_aggregation.api.bridge import _proxy_role

                picked = apply_rerank(picked, _proxy_role(self, "rerank", {"query": query, "documents": [row["text"] for row in picked]}, "rerank"))
            except Exception:
                pass
        top = picked[: max(1, k)]
        public = [
            {"file": row.get("file"), "page": row.get("page"), "text": row.get("text"), "score": row.get("score")}
            for row in top
        ]
        return {"chunks": public, "prompt": citation_block(public)}

    def _doc_store(self) -> list:
        import json

        cached = getattr(self, "_documents", None)
        if isinstance(cached, list):
            return cached
        path = self.data_dir / "documents.json"
        if not path.is_file():
            self._documents = []
            return self._documents
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = []
        self._documents = data if isinstance(data, list) else []
        return self._documents

    def _write_docs(self, store: list) -> None:
        import json

        self._documents = store
        (self.data_dir / "documents.json").write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        hook = getattr(self, "_embedder", None)
        if hook is not None:
            return hook(texts)
        from fast_aggregation.api.bridge import _proxy_role

        return _proxy_role(self, "embedding", {"input": texts}, "embeddings")

    def api_keys_view(self) -> list[dict]:
        from fast_aggregation.cluster.apikeys import public_key

        return [public_key(item) for item in self._load_api_keys()]

    def create_api_key(self, name: str) -> dict:
        from fast_aggregation.cluster.apikeys import new_key, public_key

        raw, record = new_key(name)
        rows = self._load_api_keys()
        rows.append(record)
        self._write_api_keys(rows)
        shown = public_key(record)
        shown["key"] = raw
        return shown

    def revoke_api_key(self, key_id: str) -> dict:
        rows = [item for item in self._load_api_keys() if item.get("id") != key_id]
        self._write_api_keys(rows)
        return {"keys": self.api_keys_view()}

    def authorize_api(self, header: str | None) -> bool:
        from fast_aggregation.cluster.apikeys import match_key

        keys = self._load_api_keys()
        if not keys:
            return True
        if not header or not header.lower().startswith("bearer "):
            return False
        token = header.split(" ", 1)[1].strip()
        if self.token and token == self.token:
            return True
        return match_key(keys, token) is not None

    def _load_api_keys(self) -> list[dict]:
        import json

        path = self.data_dir / "api-keys.json"
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return data if isinstance(data, list) else []

    def _write_api_keys(self, rows: list) -> None:
        import json

        (self.data_dir / "api-keys.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    def openai_models(self) -> dict:
        active = self.active_model() or {}
        name = str(active.get("name") or "local")
        rows = [{"id": name, "object": "model", "owned_by": "fastagg"}]
        seen = {name}
        for slot in getattr(self, "_model_slots", []) or []:
            slot_name = str(slot.get("name") or "")
            if slot.get("running") and slot_name and slot_name not in seen:
                rows.append({"id": slot_name, "object": "model", "owned_by": "fastagg"})
                seen.add(slot_name)
        return {"object": "list", "data": rows}

    def compare_placement_modes(self) -> dict:
        from fast_aggregation.cluster.modebench import compare_modes

        nodes = self.registry.public_nodes()
        speeds = [float(node["bandwidth_mbps"]) for node in nodes if node.get("bandwidth_mbps")]
        link = min(speeds) if speeds else None
        devices = self.plan.devices if self.plan is not None else []
        node_ids = {device.node_id for device in devices}
        biggest = 0
        per_node: dict[str, int] = {}
        for device in devices:
            per_node[device.node_id] = per_node.get(device.node_id, 0) + int(device.memory_mb or 0)
            biggest = max(biggest, per_node[device.node_id])
        model = self.active_model() or {}
        need = float(model.get("need_mib") or 0)
        replica_possible = bool(biggest and (not need or biggest >= need)) or len(node_ids) <= 1
        bench = self.bench_view() if hasattr(self, "bench_view") else {}
        latest = bench.get("latest") if isinstance(bench, dict) and isinstance(bench.get("latest"), dict) else {}
        result_row = latest.get("result") if isinstance(latest.get("result"), dict) else latest
        single = float(result_row.get("generation_tps") or result_row.get("tokens_per_second") or 25)
        ttft = float(result_row.get("ttft_ms") or 400)
        result = compare_modes(
            single_tps=single,
            single_ttft_ms=ttft,
            link_mbps=link,
            embd=4096,
            nodes=max(1, len(node_ids) or len(nodes) or 1),
            replica_possible=replica_possible,
        )
        self._mode_compare = result
        return result

    def quant_advice(self, models: list[dict], usable_mib: int, ctx: int = 4096, cache: str = "f16") -> list[dict]:
        from fast_aggregation.cluster.quants import suggest_quants

        kind = cache if cache in {"f16", "q8_0", "q4_0"} else str((getattr(self, "_profile", None) or {}).get("cache_type") or "f16")
        return suggest_quants(models, usable_mib, ctx=ctx, cache=kind)

    def _check_split_cache(self, plan, need) -> None:
        from fast_aggregation.cluster.rpccache import split_cache_error

        node_ids = {device.node_id for device in plan.devices}
        if len(node_ids) < 2 or need is None:
            return
        rows = []
        for node in self.registry.public_nodes():
            if node.get("node_id") not in node_ids:
                continue
            cache = node.get("rpc_cache") or {}
            rows.append(
                {
                    "name": node.get("label") or node.get("name"),
                    "enabled": cache.get("enabled", True),
                    "free_mb": cache.get("free_mb"),
                    "path": cache.get("path"),
                }
            )
        text = split_cache_error(rows, float(need.weight_mb or 0))
        if text:
            raise FastAggError(text)

    def _note_cached_weights(self, plan, model_path: str) -> None:
        """Дешёвый отпечаток файла или тёплый кэш RPC: повторно веса по 100 Мбит не везём."""

        from fast_aggregation.cluster.bench import file_fingerprint

        skip: dict[str, bool] = {}
        path = Path(model_path) if model_path else None
        if path is None or not path.is_file() or plan is None:
            self._weight_skip = skip
            return
        size = path.stat().st_size
        fingerprint = file_fingerprint(path)
        local = self.node.settings.node_id if self.node is not None else ""
        seen: set[str] = set()
        for device in plan.devices:
            if device.node_id in seen or (local and device.node_id == local):
                seen.add(device.node_id)
                continue
            seen.add(device.node_id)
            tracked = self.registry.get(device.node_id)
            present = False
            if tracked is not None:
                method = getattr(self.client, "weight_present", None)
                if method is not None and tracked.host and tracked.http_port:
                    try:
                        data = method(
                            tracked.host,
                            tracked.http_port,
                            {"name": path.name, "size": size, "fingerprint": fingerprint},
                        )
                        present = bool(isinstance(data, dict) and data.get("present"))
                    except FastAggError:
                        present = False
                cache = tracked.rpc_cache if isinstance(tracked.rpc_cache, dict) else {}
                share = sum(item.share for item in plan.devices if item.node_id == device.node_id)
                goal_mb = (size / (1024 * 1024)) * share
                if goal_mb > 0 and float(cache.get("size_mb") or 0) >= goal_mb * 0.8:
                    present = True
            if present:
                skip[device.node_id] = True
        self._weight_skip = skip

    def _stamp_engine_env(self, process) -> None:
        if not hasattr(process, "env"):
            return
        folder = ""
        if self.node is not None:
            folder = str(self.node.rpc_cache_public().get("path") or "")
        if not folder:
            folder = str(self.data_dir / "rpc-cache")
        Path(folder).mkdir(parents=True, exist_ok=True)
        current = dict(process.env or {})
        current["LLAMA_CACHE"] = folder
        process.env = current

    def _node_by_name(self, text: str):
        from fast_aggregation.cluster.identity import resolve_node

        found = resolve_node(self.registry.cluster_nodes(), text)
        if found is None:
            raise FastAggError("Узел не найден. Выберите его по имени компьютера или адресу.")
        return found

    def _push_rpc_cache(self, name: str, action: str, payload: dict | None = None) -> dict:
        node = self._node_by_name(name)
        label = node.name or node.host
        if self.node is not None and node.node_id == self.node.settings.node_id:
            if action == "set":
                result = self.node.apply_rpc_cache(str((payload or {}).get("path") or ""), bool((payload or {}).get("enabled", True)))
            elif action == "move":
                result = self.node.move_rpc_cache()
            else:
                result = self.node.clear_rpc_cache()
            self.publish_local()
            return result
        if not node.host or not node.http_port:
            raise FastAggError(f"У узла {label} нет адреса")
        try:
            if action == "set":
                result = self.client.set_rpc_cache(node.host, node.http_port, payload or {})
            elif action == "move":
                result = self.client.move_rpc_cache(node.host, node.http_port)
            else:
                result = self.client.clear_rpc_cache(node.host, node.http_port)
        except FastAggError as exc:
            if "404" in str(exc):
                raise FastAggError(
                    f"{label} ещё на сборке без папки кэша. Нажмите «Обновить кластер», затем сохраните папку снова."
                ) from exc
            raise
        cache = result.get("cache") if isinstance(result, dict) and isinstance(result.get("cache"), dict) else result
        if isinstance(cache, dict) and "path" in cache:
            self.registry.upsert_details(node.node_id, rpc_cache=cache, seen=False)
        return result

    def set_node_rpc_cache(self, name: str, path: str, enabled: bool) -> dict:
        return self._push_rpc_cache(name, "set", {"path": path, "enabled": enabled})

    def move_node_rpc_cache(self, name: str) -> dict:
        return self._push_rpc_cache(name, "move")

    def clear_node_rpc_cache(self, name: str) -> dict:
        return self._push_rpc_cache(name, "clear")

    def suggest_context(self, path: str, *, cache: str = "f16", parallel: int = 1, allow_cpu: bool = False, reserve_mb: int = 512) -> dict:
        from fast_aggregation.cluster.fit import kv_bytes_per_token, read_gguf_metadata
        from fast_aggregation.cluster.launch_extras import largest_context

        file = Path(path)
        weight = file.stat().st_size / (1024 * 1024) if file.is_file() else 0
        try:
            meta = read_gguf_metadata(file) if file.is_file() else {}
        except (OSError, ValueError):
            meta = {}
        per = kv_bytes_per_token(meta, cache)
        plan = self.preview_plan(allow_cpu=allow_cpu, reserve_mb=reserve_mb, need_mb=weight or None)
        usable = sum(device.memory_mb for device in plan.devices)
        picked = largest_context(usable_mib=usable, weight_mib=weight, bytes_per_token=per, parallel=parallel)
        per_node = []
        seen: set[str] = set()
        for device in plan.devices:
            if device.node_id in seen:
                continue
            seen.add(device.node_id)
            share = sum(item.memory_mb for item in plan.devices if item.node_id == device.node_id)
            row = largest_context(usable_mib=share, weight_mib=weight * max(device.share, 0), bytes_per_token=per, parallel=parallel)
            per_node.append({"name": device.node_name, "ctx": row.get("ctx") or 0, "memory_mb": round(share)})
        if per_node:
            picked["per_node"] = per_node
            bits = [f"{item['name']}: до {item['ctx']}" for item in per_node]
            picked["explanation"] = (picked.get("explanation") or "") + " По узлам: " + ", ".join(bits) + "."
        return picked

    def prepare_nodes(self, model_path: str, when: str = "") -> dict:
        from fast_aggregation.cluster.fit import estimate_need
        from fast_aggregation.cluster.launch_extras import warmup_plan

        need = estimate_need(model_path, ctx_size=4096, parallel=1)
        weight = need.weight_mb if need else 0
        plan = self.preview_plan(allow_cpu=False, reserve_mb=512, need_mb=weight or None)
        parts = []
        seen: set[str] = set()
        for device in plan.devices:
            if device.node_id in seen:
                continue
            seen.add(device.node_id)
            share = sum(item.share for item in plan.devices if item.node_id == device.node_id)
            tracked = self.registry.get(device.node_id)
            if tracked is not None and tracked.resources is not None and tracked.resources.device_class == "phone":
                parts.append(
                    {
                        "name": device.node_name,
                        "share": 0,
                        "weight_mb": 0,
                        "bandwidth_mbps": tracked.bandwidth_mbps,
                        "cache_mb": 0,
                        "free_mb": None,
                        "skip": "телефон не прогревается: мало памяти, остальные узлы готовятся дальше",
                    }
                )
                continue
            if device.kind == "cpu":
                parts.append(
                    {
                        "name": device.node_name,
                        "share": 0,
                        "weight_mb": 0,
                        "skip": "только CPU, прогрев весов пропускается, пока не включены CPU-узлы",
                    }
                )
                continue
            cache = tracked.rpc_cache if tracked is not None and isinstance(tracked.rpc_cache, dict) else {}
            parts.append(
                {
                    "name": device.node_name,
                    "share": share,
                    "weight_mb": weight,
                    "bandwidth_mbps": tracked.bandwidth_mbps if tracked is not None else None,
                    "cache_mb": cache.get("size_mb") or 0,
                    "free_mb": cache.get("free_mb"),
                }
            )
        rows = warmup_plan(parts)
        blocked = [row for row in rows if str(row.get("status") or "").startswith("мало места")]
        job = {
            "model": Path(model_path).name,
            "path": model_path,
            "when": (when or "").strip(),
            "rows": rows,
            "status": "scheduled" if (when or "").strip() else "loading",
        }
        self._prepare_job = job
        import json

        (self.data_dir / "prepare.json").write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        if blocked:
            job["status"] = "error"
            job["detail"] = blocked[0]["status"]
            return job
        if job["when"]:
            return job
        self._start_prewarm(model_path)
        return self._prepare_job or job

    def _start_prewarm(self, model_path: str) -> None:
        import threading

        runner = getattr(self, "_prewarm_runner", None)

        def work() -> None:
            current = dict(getattr(self, "_prepare_job", None) or {})
            current["status"] = "loading"
            current["detail"] = "Временный запуск передаёт веса в кэш RPC"
            self._prepare_job = current
            try:
                if runner is not None:
                    runner(model_path)
                else:
                    self.start_cluster(
                        model_path=model_path,
                        hf_repo=None,
                        ctx_size=4096,
                        parallel=1,
                        allow_cpu=False,
                        reserve_mb=512,
                        placement="split",
                    )
                    self.stop_cluster()
                done = dict(self._prepare_job or {})
                done["status"] = "done"
                done["detail"] = "Кэш прогрет, модель остановлена. Следующий «Развернуть» возьмёт тензоры из кэша."
                self._prepare_job = done
            except Exception as exc:
                failed = dict(self._prepare_job or {})
                failed["status"] = "error"
                failed["detail"] = str(exc)
                self._prepare_job = failed

        threading.Thread(target=work, name="fa-prewarm", daemon=True).start()

    def compare_draft(self, draft_path: str) -> dict:
        measure = getattr(self, "_draft_measure", None)

        def sample(with_draft: bool) -> dict:
            if measure is not None:
                return measure(with_draft)
            launch = dict(self._launch or {})
            if not launch.get("model_path"):
                raise FastAggError("Сначала выберите модель")
            self.start_cluster(
                model_path=launch.get("model_path"),
                hf_repo=launch.get("hf_repo"),
                ctx_size=launch.get("ctx_size"),
                parallel=int(launch.get("parallel") or 1),
                allow_cpu=bool(launch.get("allow_cpu")),
                reserve_mb=int(launch.get("reserve_mb") or 512),
                cache_type=str(launch.get("cache_type") or "f16"),
                placement=str(launch.get("placement") or "auto"),
                restart=self.phase == "running",
                draft_path=draft_path if with_draft else "",
            )
            return self._one_shot_timings()

        without = sample(False)
        with_draft = sample(True)
        base = float(without.get("generation_tps") or 0)
        faster = float(with_draft.get("generation_tps") or 0)
        speedup = round(faster / base, 2) if base else None
        result = {"without": without, "with": with_draft, "speedup": speedup, "draft": draft_path}
        self._draft_compare = result
        return result

    def _one_shot_timings(self) -> dict:
        response = httpx.post(
            f"http://127.0.0.1:{self.engine_port}/completion",
            json={"prompt": "Ответь одним словом.", "n_predict": 16},
            timeout=180,
            trust_env=False,
        )
        data = response.json()
        timings = data.get("timings") if isinstance(data, dict) else {}
        timings = timings or {}
        return {
            "generation_tps": float(timings.get("predicted_per_second") or 0),
            "ttft_ms": float(timings.get("prompt_ms") or 0),
        }

    def read_logs(self, name: str, role: str, *, errors_only: bool = False) -> dict:
        from fast_aggregation.cluster.identity import resolve_node
        from fast_aggregation.cluster.launch_extras import filter_log_lines

        role_name = (role or "llama").strip().lower()
        files = {
            "llama": self.data_dir / "logs" / "llama-server.log",
            "rpc": self.data_dir / "logs" / "rpc-server.log",
            "embedding": self.data_dir / "logs" / "aux-embedding.log",
            "rerank": self.data_dir / "logs" / "aux-rerank.log",
        }
        target = (name or "").strip()
        own = ""
        if self.node is not None:
            own = self.node.settings.name
        local = not target or target in {own, "координатор", "coordinator"}
        lines: list[str] = []
        if local and self.node is not None and role_name in {"rpc", "embedding", "rerank"}:
            path = self.node.settings.data_dir / "logs" / files[role_name].name
            lines = _read_log_tail(path)
        elif local:
            lines = _read_log_tail(files.get(role_name, files["llama"]))
        else:
            found = resolve_node(self.registry.cluster_nodes(), target)
            if found is None:
                raise FastAggError("Узел не найден. Выберите его по имени компьютера.")
            progress = getattr(self.client, "read_logs", None)
            if progress is None:
                raise FastAggError(f"{found.name} ещё не отдаёт журнал. Обновите узел.")
            try:
                payload = progress(found.host, found.http_port, role_name, errors_only)
            except FastAggError as exc:
                if "404" in str(exc):
                    raise FastAggError(f"{found.name} ещё не отдаёт журнал. Обновите узел.") from exc
                raise
            lines = list((payload or {}).get("lines") or [])
        return {"name": target or own or "координатор", "role": role_name, "lines": filter_log_lines(lines, errors_only=errors_only)}

    def watchdog_view(self) -> dict:
        return {
            "banner": getattr(self, "_watch_banner", "") or "",
            "stopped": bool(getattr(self, "_watch_stopped", False)),
            "history": list(getattr(self, "_watch_history", []) or [])[-20:],
        }

    def _watchdog(self) -> None:
        import time

        from fast_aggregation.cluster.launch_extras import watchdog_delay

        if getattr(self, "_user_stop", False) or self.phase != "running":
            return
        now = time.time()
        if now < float(getattr(self, "_watch_not_before", 0) or 0):
            return
        dead: list[str] = []
        if self.engine is not None and not self.engine.running():
            dead.append("llama-server")
        if self.node is not None:
            proc = self.node._process
            if proc is not None and not proc.running():
                dead.append("rpc-server")
            for role, item in (getattr(self.node, "_aux", {}) or {}).items():
                process = item.get("process") if isinstance(item, dict) else None
                if process is not None and not process.running():
                    dead.append(role)
        if not dead:
            if not getattr(self, "_watch_stopped", False):
                self._watch_attempts = 0
            return
        if getattr(self, "_watch_stopped", False):
            return
        self._record_dead_processes(dead)
        if "llama-server" in dead and self._remote_nodes_offline():
            stamp = time.strftime("%H:%M:%S")
            self._watch_banner = f"{stamp} Узел ещё не ответил. Повтор не считается в лимит."
            return
        attempt = int(getattr(self, "_watch_attempts", 0) or 0) + 1
        self._watch_attempts = attempt
        delay = watchdog_delay(attempt)
        self._watch_not_before = now + delay
        stamp = time.strftime("%H:%M:%S")
        text = f"{stamp} {', '.join(dead)} остановился. Повтор {attempt} через {int(delay)} с."
        if attempt > 3:
            last = (self.error or getattr(self, "_moe_note", "") or "").strip()
            text = f"{stamp} {', '.join(dead)} остановился. Лимит повторов исчерпан. {last}".rstrip()
            self._watch_stopped = True
        self._watch_banner = text
        history = list(getattr(self, "_watch_history", []) or [])
        history.append({"text": text, "attempt": attempt, "at": stamp})
        self._watch_history = history[-20:]
        if attempt > 3 or "llama-server" not in dead or not self._launch:
            return
        if self._work_busy():
            self._defer_model_change()
            return
        if not self._watchdog_vram_ok():
            stamp = time.strftime("%H:%M:%S")
            text = f"{stamp} Перезапуск отложен: недостаточно свободной VRAM в пределах квоты (защита от OOM-цикла)."
            self._watch_banner = text
            history = list(getattr(self, "_watch_history", []) or [])
            history.append({"text": text, "attempt": attempt, "at": stamp, "oom_guard": True})
            self._watch_history = history[-20:]
            return
        launch = dict(self._launch)
        self._spawn("llm-restart", lambda: self._restart_llm(launch, reason="llama-server остановился"))

    def _watchdog_vram_ok(self) -> bool:
        """Перед автоперезапуском сверить свободную VRAM с оценкой нужды модели."""

        launch = getattr(self, "_launch", None) or {}
        need = float(getattr(self, "_running_gpu_mb", 0) or 0)
        if need <= 0 and launch.get("model_path"):
            try:
                need = float(self.estimate_role_vram_mb("llm", str(launch.get("model_path")), ctx_size=int(launch.get("ctx_size") or 4096), cache_type=str(launch.get("cache_type") or "f16")) or 0)
            except Exception:
                need = 0
        free = self._remote_vram_free()
        if free is None:
            return True
        quota = self.effective_cluster_vram_mb()
        budget = float(free)
        if quota is not None:
            budget = min(budget, float(quota))
        if need <= 0:
            return budget > 256
        return budget + 64 >= need

    def effective_cluster_vram_mb(self) -> float | None:
        try:
            from fast_aggregation.cluster.vramquota import effective_vram_mb

            total = 0.0
            for node in self.listed_nodes():
                resources = node.get("resources") or {}
                node_free = 0.0
                for gpu in resources.get("gpus") or []:
                    node_free += float(gpu.get("vram_free_mb") or 0)
                total += float(
                    effective_vram_mb(
                        node_free,
                        local_cap_mb=node.get("max_vram_mb"),
                        coordinator_cap_mb=(node.get("limits") or {}).get("memory_cap_mb") if isinstance(node.get("limits"), dict) else None,
                    )
                    or node_free
                )
            return total
        except Exception:
            return None

    def estimate_role_vram_mb(self, role: str, model_path: str, *, ctx_size: int = 4096, cache_type: str = "f16") -> float:
        from fast_aggregation.cluster.fit import estimate_need

        try:
            need = estimate_need(str(model_path), ctx_size=int(ctx_size or 4096), parallel=1, cache=str(cache_type or "f16"))
            return float(getattr(need, "total_mb", 0) or 0)
        except Exception:
            path = Path(model_path)
            if path.is_file():
                return max(256.0, path.stat().st_size / (1024 * 1024))
            return 0.0

    def _remote_nodes_offline(self) -> bool:
        own = self.node.settings.node_id if self.node is not None else ""
        remotes = [node for node in self.registry.cluster_nodes() if node.node_id != own]
        if not remotes:
            return False
        return all(not node.online for node in remotes)

    def _maybe_run_scheduled_prepare(self) -> None:
        import json
        from datetime import datetime

        path = self.data_dir / "prepare.json"
        if not path.is_file():
            return
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        when = str(job.get("when") or "")
        if len(when) < 4 or ":" not in when:
            return
        now = datetime.now().strftime("%H:%M")
        today = datetime.now().strftime("%Y-%m-%d")
        if now != when or job.get("ran_on") == today:
            return
        job["ran_on"] = today
        job["status"] = "loading"
        path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        self._prepare_job = job
        model_path = str(job.get("path") or "")
        if model_path:
            self._start_prewarm(model_path)

    def wake_node(self, node_id: str, automatic: bool = False) -> dict:
        tracked = self.registry.get(node_id)
        if tracked is None:
            if automatic:
                return {"sent": False, "detail": ""}
            raise FastAggError("Узел не найден")
        if not tracked.mac:
            if automatic:
                return {"sent": False, "detail": ""}
            raise FastAggError("MAC этого компьютера ещё не известен. Он запоминается, когда узел отвечает в первый раз.")
        import time

        stamps = getattr(self, "_wol_at", None)
        if not isinstance(stamps, dict):
            stamps = {}
            self._wol_at = stamps
        now = time.time()
        if automatic and now - float(stamps.get(node_id) or 0) < 30:
            return {"sent": False, "detail": "Пакет уже отправлялся недавно"}
        from fast_aggregation.cluster.wol import send_magic

        send_magic(tracked.mac)
        stamps[node_id] = now
        return {"sent": True, "mac": tracked.mac, "detail": f"Пакет пробуждения отправлен на {tracked.name}"}

    def installer_file(self) -> Path | None:
        from fast_aggregation.cluster.program_update import local_installer

        return local_installer(self.data_dir / "updates")

    def cluster_update_view(self) -> dict:
        from fast_aggregation.cluster.rollout import MANUAL, cluster_rows, is_coordinator_machine, versions_need_attention
        from fast_aggregation.version import full_version, versions_differ

        version = full_version()
        own = self.node.settings.node_id if self.node is not None else ""
        own_host = str(getattr(self, "public_host", "") or "")
        remote = [
            node
            for node in self.listed_nodes()
            if not is_coordinator_machine(node, own, own_host)
        ]
        rows = cluster_rows(
            getattr(self, "public_host", "") and (getattr(self, "adapter_name", "") or "координатор") or "координатор",
            str(getattr(self, "public_host", "") or ""),
            version,
            remote,
        )
        # Имя координатора — имя машины, не UUID.
        import platform

        rows[0]["name"] = platform.node() or "координатор"
        latest = getattr(self, "_latest_release", None) or {}
        latest_version = str(latest.get("version") or "")
        differ = any(versions_differ(row.get("version"), version) for row in rows if row.get("role") == "node")
        manual = [row["name"] for row in rows if row.get("action") == "manual"]
        self._reconcile_rollout_with_live(rows, version)
        return {
            "coordinator_version": version,
            "latest": latest_version,
            "latest_source": latest.get("source") or "",
            "rows": rows,
            "can_update": versions_need_attention(rows, latest_version, version),
            "banner": differ,
            "manual": manual,
            "manual_text": MANUAL if manual else "",
            "history": self._visible_update_history(version),
            "job": self._public_rollout_job(),
        }

    def _live_row_for_job_node(self, key: str, item: dict, rows: list[dict]) -> dict | None:
        host = str((item or {}).get("host") or "")
        needle = str(key or "")
        for row in rows:
            if row.get("role") != "node":
                continue
            name = str(row.get("name") or "")
            row_host = str(row.get("host") or "")
            if needle and needle in {name, row_host}:
                return row
            if host and host == row_host:
                return row
            if needle and (needle in name or name.startswith(needle)):
                return row
        return None

    def _reconcile_rollout_with_live(self, rows: list[dict], coordinator_version: str) -> None:
        """Живая версия узла важнее старого отчёта обновления."""

        from fast_aggregation.version import version_parts

        job = getattr(self, "_rollout_job", None)
        if not isinstance(job, dict):
            return
        nodes = job.get("nodes")
        if not isinstance(nodes, dict):
            nodes = {}
            job["nodes"] = nodes
        running = job.get("status") == "running"
        changed = False
        stale_keys: list[str] = []
        for key, item in list(nodes.items()):
            if not isinstance(item, dict):
                continue
            row = self._live_row_for_job_node(str(key), item, rows)
            if row is None:
                continue
            live = str(row.get("version") or "")
            if live and item.get("version") != live:
                item["version"] = live
                changed = True
            if running or not live:
                nodes[key] = item
                continue
            recorded = str(item.get("version") or "")
            target = str(job.get("target") or job.get("from") or recorded or "")
            current = live == str(coordinator_version or "") or version_parts(live) >= version_parts(coordinator_version)
            older_attempt = bool(target) and version_parts(live) > version_parts(target)
            stuck = str(item.get("status") or "") in {"rolled_back", "error", "failed", "rollback"} or (
                item.get("percent") == 0 and "откат" in str(item.get("detail") or "")
            )
            if current or older_attempt:
                if stuck or item.get("detail") not in {"", "уже актуален", None}:
                    item["status"] = "updated"
                    item["detail"] = "уже актуален"
                    item["percent"] = None
                    changed = True
                stale_keys.append(str(key))
            nodes[key] = item
        remote = [row for row in rows if row.get("role") == "node"]
        all_current = bool(remote) and all(
            str(row.get("version") or "") == str(coordinator_version or "")
            or version_parts(str(row.get("version") or "")) >= version_parts(coordinator_version)
            for row in remote
        )
        target = str(job.get("target") or job.get("from") or "")
        old_job = bool(target) and version_parts(coordinator_version) > version_parts(target)
        if not running and (all_current or old_job) and job.get("status") in {"error", "stopped", "cancelled", "rolled_back"}:
            job["status"] = "done"
            job["stage"] = "done"
            job["detail"] = ""
            job["percent"] = 100
            changed = True
        if changed:
            self._rollout_job = job
            self._write_rollout_job()

    def _visible_update_history(self, coordinator_version: str) -> list:
        from fast_aggregation.version import version_parts

        items = self._update_history()[-1:]
        if not items:
            return []
        last = items[0] if isinstance(items[0], dict) else {}
        target = str(last.get("to") or last.get("from") or "")
        if target and version_parts(coordinator_version) > version_parts(target):
            return []
        summary = str(last.get("summary") or "")
        if "откат не выполнен" in summary or "WRONG_VERSION_NUMBER" in summary:
            if target and version_parts(coordinator_version) > version_parts(target):
                return []
        return items

    def _update_history(self) -> list:
        import json

        path = self.data_dir / "update-history.json"
        if not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        return data if isinstance(data, list) else []

    def _save_update_history(self, entry: dict) -> None:
        import json

        rows = self._update_history()
        rows.append(entry)
        path = self.data_dir / "update-history.json"
        path.write_text(json.dumps(rows[-30:], ensure_ascii=False, indent=2), encoding="utf-8")

    def check_cluster_updates(self) -> dict:
        from fast_aggregation.cluster.program_update import github_latest, local_installer
        from fast_aggregation.cluster.rollout import version_from_installer_name
        from fast_aggregation.recovery import internet_open
        from fast_aggregation.version import version_is_newer

        local = local_installer(self.data_dir / "updates")
        found = {"version": "", "url": "", "sha256": "", "source": "none"}
        if local is not None:
            found = {
                "version": version_from_installer_name(local.name),
                "url": "",
                "sha256": "",
                "source": "file",
                "path": str(local),
            }
        if internet_open(timeout=1.5):
            remote = github_latest()
            if remote.get("version") and version_is_newer(remote["version"], found["version"] or "0"):
                found = {**remote, "source": "github"}
        self._latest_release = found
        return self.cluster_update_view()

    def start_cluster_rollout(self) -> dict:
        if getattr(self, "_rollout_job", None) and self._rollout_job.get("status") == "running":
            return self._public_rollout_job()
        view = self.cluster_update_view()
        if not view["can_update"] and not (self._latest_release or {}).get("version"):
            raise FastAggError("Новой версии нет")
        nodes = {}
        for row in view["rows"]:
            if row.get("role") != "node":
                continue
            status = "manual" if row.get("action") == "manual" else "waiting"
            nodes[str(row.get("name") or "")] = {"status": status, "detail": row.get("detail") or "", "percent": None, "version": row.get("version") or ""}
        job = {
            "status": "running",
            "stage": "download",
            "detail": "Подготовка",
            "results": [],
            "nodes": nodes,
            "cancel": False,
            "percent": 0,
            "done_bytes": 0,
            "total_bytes": 0,
            "speed_bps": 0,
            "eta_sec": None,
            "target": str((self._latest_release or {}).get("version") or view["coordinator_version"]),
            "from": view["coordinator_version"],
        }
        self._rollout_job = job
        self._write_rollout_job()

        def work() -> None:
            from fast_aggregation.cluster.fetchfile import download_resume
            from fast_aggregation.cluster.program_update import local_installer, silent_install_argv
            from fast_aggregation.cluster.rollout import backup_machine, file_sha256, run_rollout, transfer_progress, verify_sha256

            folder = self.data_dir / "updates"
            folder.mkdir(parents=True, exist_ok=True)
            try:
                latest = getattr(self, "_latest_release", None) or {}
                installer = local_installer(folder)
                target = str(latest.get("version") or view["coordinator_version"])
                job["target"] = target
                if latest.get("source") == "github" and latest.get("url"):
                    import time as time_mod

                    name = latest["url"].rstrip("/").rsplit("/", 1)[-1] or "fastagg-setup.exe"
                    installer = folder / name
                    self._set_rollout(stage="download", detail="Скачивание установщика")
                    started = time_mod.monotonic()
                    part = Path(str(installer) + ".part")
                    base = part.stat().st_size if part.is_file() else 0

                    def on_progress(done: int, total: int) -> None:
                        if job.get("cancel"):
                            raise FastAggError("Скачивание отменено")
                        snap = transfer_progress(done, total, elapsed_sec=time_mod.monotonic() - started, started_bytes=base)
                        self._set_rollout(stage="download", detail="Скачивание установщика", **snap)

                    download_resume(latest["url"], installer, on_progress=on_progress, cancelled=lambda: bool(job.get("cancel")))
                    self._set_rollout(stage="sha256", detail="Проверка SHA256", percent=100)
                    if latest.get("sha256"):
                        verify_sha256(installer, latest["sha256"])
                if installer is None or not installer.is_file():
                    from fast_aggregation.cluster.program_update import find_light_installer

                    installer = find_light_installer(self.data_dir)
                if installer is None or not installer.is_file():
                    raise FastAggError("Установщик не найден в папке updates, в загрузках и рядом с программой. Повторная установка маленького setup сама кладёт файл в updates.")
                self._set_rollout(stage="backup", detail="Резервная копия")
                digest = file_sha256(installer)
                url = f"{self._dashboard_scheme()}://{self.public_host}:{getattr(self, 'public_port', 47080)}/v1/updates/installer"
                token = self.token

                def backup(name: str) -> None:
                    self._set_rollout(stage="backup", detail=f"Резервная копия: {name}")
                    if name == "coordinator":
                        backup_machine(self.data_dir, self.data_dir / "backup" / "before-update")

                def install_remote(row: dict) -> None:
                    import threading as thread_mod

                    method = getattr(self.client, "install_program", None)
                    if method is None:
                        raise FastAggError("Клиент узла не умеет обновление")
                    tracked = self.registry.get(str(row.get("node_id") or ""))
                    if tracked is None:
                        raise FastAggError(f"Узел {row.get('name')} не найден")
                    self._node_rollout(row, "downloading", "скачивает установщик с координатора")
                    holder: dict = {}

                    def call() -> None:
                        try:
                            holder["result"] = method(tracked.host, tracked.http_port, {"url": url, "sha256": digest})
                        except Exception as exc:
                            holder["error"] = exc

                    worker = thread_mod.Thread(target=call, name="fa-node-setup", daemon=True)
                    worker.start()
                    progress = getattr(self.client, "program_progress", None)
                    while worker.is_alive():
                        worker.join(2)
                        report = None
                        if progress is not None:
                            report = progress(tracked.host, tracked.http_port)
                        if isinstance(report, dict) and report.get("stage"):
                            percent = report.get("percent")
                            detail = "скачивает с координатора"
                            if report.get("done") and report.get("total"):
                                detail = f"скачивает с координатора {int(report.get('done') or 0) // (1024 * 1024)}/{int(report.get('total') or 0) // (1024 * 1024)} МиБ"
                            stage_name = "downloading" if report.get("stage") == "download" else "installing"
                            self._node_rollout(row, stage_name, detail, percent=percent)
                        elif job["nodes"].get(str(row.get("name") or ""), {}).get("status") == "waiting":
                            self._node_rollout(row, "downloading", "скачивает установщик с координатора")
                    if holder.get("error") is not None:
                        text = str(holder["error"])
                        if "404" in text or "Not Found" in text:
                            from fast_aggregation.cluster.rollout import MANUAL_HINT

                            raise FastAggError(f"{row.get('name')}: слишком старая версия, удалённое обновление не принято. {MANUAL_HINT}")
                        raise holder["error"]
                    result = holder.get("result") or {}
                    if result.get("status") == "accepted" and progress is not None:
                        import time as time_mod

                        deadline = time_mod.monotonic() + 900
                        while time_mod.monotonic() < deadline:
                            report = progress(tracked.host, tracked.http_port) or {}
                            stage = str(report.get("stage") or "")
                            self._node_rollout(row, "downloading" if stage in {"accepted", "download", "backup", "sha256"} else "installing", stage or "установка", percent=report.get("percent"))
                            if stage in {"install", "installing", "error"}:
                                break
                            time_mod.sleep(2)
                        if str((progress(tracked.host, tracked.http_port) or {}).get("stage")) == "error":
                            raise FastAggError("Узел не смог установить обновление")
                    self._node_rollout(row, "installing", "устанавливается")

                def wait_remote(row: dict) -> bool:
                    self._node_rollout(row, "restarting", "перезапускается")
                    self._set_rollout(stage="wait", detail=f"Ждём {row.get('name')}")
                    waiter = getattr(self, "_update_wait", None)
                    if waiter is not None:
                        ok = bool(waiter(row))
                    else:
                        import time

                        from fast_aggregation.version import version_parts

                        deadline = time.monotonic() + float(getattr(self, "update_node_timeout", 600))
                        wanted = version_parts(target)
                        ok = False
                        while time.monotonic() < deadline:
                            tracked = self.registry.get(str(row.get("node_id") or ""))
                            if tracked is not None and version_parts(tracked.version) >= wanted:
                                ok = True
                                self._node_rollout(row, "updated", f"обновлён до {tracked.version}", version=tracked.version)
                                break
                            time.sleep(2)
                    if ok and not str(job["nodes"].get(str(row.get("name") or ""), {}).get("detail") or "").startswith("обновлён"):
                        tracked = self.registry.get(str(row.get("node_id") or ""))
                        version = tracked.version if tracked is not None else target
                        self._node_rollout(row, "updated", f"обновлён до {version}", version=version)
                    return ok

                def rollback_remote(row: dict) -> None:
                    self._node_rollout(row, "rolled_back", "откат")
                    method = getattr(self.client, "rollback_program", None)
                    if method is None:
                        raise FastAggError("Откат недоступен")
                    tracked = self.registry.get(str(row.get("node_id") or ""))
                    if tracked is None:
                        raise FastAggError(f"Узел {row.get('name')} не найден для отката")
                    method(tracked.host, tracked.http_port)

                def install_local() -> None:
                    import subprocess

                    self._set_rollout(stage="install_coordinator", detail="Установка на координатор")
                    subprocess.Popen(silent_install_argv(installer))
                    self._set_rollout(stage="restarting", detail="координатор перезапускается…")

                def smoke_remote(row: dict) -> bool:
                    hook = getattr(self, "_smoke_probe", None)
                    if hook is not None:
                        return bool(hook(row))
                    method = getattr(self.client, "program_smoke", None)
                    tracked = self.registry.get(str(row.get("node_id") or ""))
                    if method is None or tracked is None:
                        return True
                    try:
                        report = method(tracked.host, tracked.http_port)
                    except Exception:
                        return False
                    return bool(report.get("ok"))

                try:
                    self.stop_cluster()
                except Exception:
                    log.exception("Остановка перед обновлением не удалась, узлы всё равно обновляются")
                results = run_rollout(
                    rows=view["rows"],
                    target=target,
                    backup=backup,
                    install_remote=install_remote,
                    wait_remote=wait_remote,
                    rollback_remote=rollback_remote,
                    install_local=install_local,
                    smoke=smoke_remote,
                )
                import time as time_mod

                final = "Готово" if all(item.get("result") in {"updated", "manual"} for item in results) else "Остановлено на узле"
                self._save_update_history(
                    {
                        "time": time_mod.strftime("%Y-%m-%d %H:%M"),
                        "from": view["coordinator_version"],
                        "to": target,
                        "results": results,
                        "summary": final,
                    }
                )
                self._set_rollout(
                    status="done" if final == "Готово" else "stopped",
                    stage="done" if final == "Готово" else "error",
                    detail=final,
                    results=results,
                    percent=100,
                )
                try:
                    self.restore_once()
                except Exception:
                    log.exception("Повторный запуск модели после обновления не удался")
            except FastAggError as exc:
                if "отменено" in str(exc):
                    self._set_rollout(status="cancelled", stage="cancelled", detail="Скачивание отменено")
                    return
                self._mark_rollout_node_error(str(exc))
                self._set_rollout(status="error", stage="error", detail=str(exc))
            except Exception as exc:
                self._mark_rollout_node_error(str(exc))
                self._set_rollout(status="error", stage="error", detail=str(exc))

        threading.Thread(target=work, name="fa-rollout", daemon=True).start()
        return self._public_rollout_job()

    def cancel_cluster_rollout(self) -> dict:
        job = getattr(self, "_rollout_job", None) or {}
        if job.get("status") != "running" or job.get("stage") != "download":
            raise FastAggError("Отменить можно только во время скачивания")
        job["cancel"] = True
        self._write_rollout_job()
        return self._public_rollout_job()

    def _set_rollout(self, **fields) -> None:
        job = self._rollout_job
        if not isinstance(job, dict):
            return
        job.update(fields)
        self._write_rollout_job()

    def _node_rollout(self, row: dict, status: str, detail: str, percent=None, version: str = "") -> None:
        job = self._rollout_job
        if not isinstance(job, dict):
            return
        nodes = job.setdefault("nodes", {})
        item = dict(nodes.get(str(row.get("name") or "")) or {})
        item["status"] = status
        item["detail"] = detail
        if percent is not None:
            item["percent"] = percent
        if version:
            item["version"] = version
        nodes[str(row.get("name") or "")] = item
        self._set_rollout(stage="nodes" if status in {"downloading", "installing"} else job.get("stage") or "nodes", nodes=nodes)

    def _mark_rollout_node_error(self, text: str) -> None:
        job = self._rollout_job if isinstance(self._rollout_job, dict) else {}
        for name, item in list((job.get("nodes") or {}).items()):
            if item.get("status") in {"downloading", "installing", "restarting", "waiting"}:
                item["status"] = "error"
                item["detail"] = text
                job["nodes"][name] = item
                break

    def _public_rollout_job(self) -> dict | None:
        job = getattr(self, "_rollout_job", None)
        if not isinstance(job, dict):
            return None
        return dict(job)

    def _write_rollout_job(self) -> None:
        import json

        job = getattr(self, "_rollout_job", None)
        if not isinstance(job, dict):
            return
        path = self.data_dir / "update-job.json"
        path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")

    def _load_rollout_job(self) -> None:
        import json

        from fast_aggregation.version import full_version, version_parts

        path = self.data_dir / "update-job.json"
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        target = str(data.get("target") or "")
        if data.get("stage") in {"install_coordinator", "restarting"} or data.get("detail") == "координатор перезапускается…":
            if target and version_parts(full_version()) >= version_parts(target):
                data["status"] = "done"
                data["stage"] = "done"
                data["detail"] = f"Координатор обновлён до {full_version()}"
                data["percent"] = 100
            else:
                data["status"] = "running"
                data["stage"] = "restarting"
                data["detail"] = "координатор перезапускается…"
        elif data.get("status") == "running":
            data["status"] = "error"
            data["stage"] = "error"
            data["detail"] = data.get("detail") or "Обновление прервалось"
        self._rollout_job = data
        self._write_rollout_job()

    def save_rag_settings(self, path: str, distro: str, autostart: bool) -> dict:
        from fast_aggregation.instance import read_state, write_state

        state = read_state(self.data_dir)
        state["rag_path"] = path.strip() or r"D:\RAG 5060"
        state["rag_distro"] = distro.strip() or "Ubuntu-24.04"
        state["rag_autostart"] = bool(autostart)
        write_state(self.data_dir, state)
        return self.rag_state()

    def _rag_note(self, text: str) -> None:
        from fast_aggregation.instance import read_state, write_state

        log = list(getattr(self, "_rag_log", []))
        log.append(text)
        self._rag_log = log[-12:]
        state = read_state(self.data_dir)
        state["rag_log"] = self._rag_log
        if getattr(self, "_rag_backend", ""):
            state["rag_backend"] = self._rag_backend
        write_state(self.data_dir, state)

    def _rag_project(self) -> Path:
        path = Path(self.rag_state()["path"])
        if not path.is_dir():
            raise FastAggError(f"Папка RAG не найдена: {path}")
        return path

    def _kit_compose(self) -> Path:
        bundled = Path(__file__).resolve().parents[3] / "integrations" / "rag5060" / "docker-compose.fastagg.yml"
        beside = Path(sys.executable).resolve().parent / "docker-compose.fastagg.yml" if getattr(sys, "frozen", False) else bundled
        return beside if beside.is_file() else bundled

    def rag_set_cluster(self, enabled: bool) -> dict:
        from fast_aggregation.instance import read_state, write_state
        from fast_aggregation.ragstack import cluster_env, disable_cluster, enable_cluster, ensure_compose

        project = self._rag_project()
        env_path = project / ".env"
        if enabled:
            note = ensure_compose(project, self._kit_compose())
            token = ""
            updates = cluster_env(getattr(self, "api_bind", "127.0.0.1"), int(getattr(self, "api_port", 11435) or 11435), token)
            backup = enable_cluster(env_path, updates)
            self._rag_backend = "cluster"
            self._rag_note(f"Кластер включён. Копия .env: {backup.name}. {note}")
        else:
            disable_cluster(env_path)
            self._rag_backend = "local"
            self._rag_note("Прежние значения .env возвращены. Локальный Ollama снова в настройках.")
        state = read_state(self.data_dir)
        state["rag_cluster"] = bool(enabled)
        state["rag_backend"] = self._rag_backend
        write_state(self.data_dir, state)
        return self.rag_state()

    def rag_compose(self, profile: str, *, down: bool = False) -> dict:
        import subprocess

        from fast_aggregation.ragstack import compose_shell

        project = self._rag_project()
        view = self.rag_state()
        script = compose_shell(view["wsl_path"], profile, down=down)
        try:
            completed = subprocess.run(
                ["wsl", "-d", view["distro"], "--", "bash", "-lc", script],
                check=False,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except FileNotFoundError as exc:
            raise FastAggError("Команда wsl не найдена. Нужен WSL2 с установленным дистрибутивом.") from exc
        except subprocess.TimeoutExpired as exc:
            raise FastAggError("docker compose в WSL не ответил за 180 секунд.") from exc
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise FastAggError(detail or f"docker compose завершился с кодом {completed.returncode}")
        self._rag_backend = "local" if profile == "ollama" and not down else ("cluster" if profile == "core" and not down else self.rag_state()["backend"])
        action = "остановлен" if down else "запущен"
        self._rag_note(f"Профиль {profile} {action}.")
        return self.rag_state()

    def rag_use_local(self) -> dict:
        try:
            self.rag_set_cluster(False)
        except FastAggError as exc:
            self._rag_note(str(exc))
        return self.rag_compose("ollama", down=False)

    def _with_check(self, public: dict, key: str) -> dict:
        from fast_aggregation.cluster.role_health import public_check

        row = (getattr(self, "_role_checks", {}) or {}).get(key)
        public = dict(public)
        if row is None:
            if public.get("available"):
                public["check"] = public_check(None)
            return public
        if row.get("state") == "absent":
            public["check"] = self._shown_check(public, public_check(row))
            public["available"] = False
            public["error"] = None
            return public
        shown = self._shown_check(public, public_check(row))
        launch_error = str(public.get("error") or "")
        probe_error = str(shown.get("error") or "")
        if launch_error and (not probe_error or "не размещена" in probe_error):
            shown["error"] = launch_error
            shown["detail"] = launch_error
        public["check"] = shown
        if row.get("state") == "ok":
            public["available"] = True
        elif row.get("state") in {"down", "degraded"}:
            public["available"] = False
            public["state"] = "failed"
            public["error"] = shown.get("error") or launch_error or shown.get("detail")
        return public

    def _role_busy(self, key: str) -> bool:
        """Только пока сама модель стартует или останавливается. Назначенную роль уже можно опрашивать."""

        return bool(key == "llm" and self.phase in {"starting", "stopping"})

    def _role_in_grace(self, key: str) -> bool:
        """Пока роль только что запущена или качается, закрытый порт не считается падением."""

        spec = (getattr(self, "_roles", {}) or {}).get(key) or {}
        status = str(spec.get("status") or "")
        job = getattr(self, "_role_job", None) or {}
        if job.get("role") == key and job.get("status") == "running":
            return True
        if not (spec.get("replacing") or status in {"starting", "replacing", "assigned", "downloading"}):
            return False
        started = float(spec.get("launch_at") or 0)
        if started <= 0:
            return False
        grace = 600.0 if status == "downloading" or (job.get("role") == key and job.get("status") == "running") else 120.0
        return (time.time() - started) < grace

    def _reset_role_check(self, key: str) -> None:
        from fast_aggregation.cluster.role_health import fresh_check

        checks = dict(getattr(self, "_role_checks", {}) or {})
        row = dict(checks.get(key) or fresh_check())
        row["fails"] = 0
        row["restarts"] = []
        row["restart_blocked"] = False
        row["state"] = "checking"
        row["detail"] = "запускается…"
        row["error"] = ""
        checks[key] = row
        self._role_checks = checks

    def _aux_log_excerpt(self, role: str) -> str:
        spec = (getattr(self, "_roles", {}) or {}).get(role) or {}
        node_id = str(spec.get("node_id") or "")
        node = self.registry.get(node_id) if node_id else None
        return self._read_role_log(node, role)

    def _read_role_log(self, node, role: str) -> str:
        local = self.node.settings.node_id if self.node is not None else ""
        lines: list[str] = []
        if self.node is not None and (node is None or (local and getattr(node, "node_id", "") == local)):
            path = self.data_dir / "logs" / f"aux-{role}.log"
            if path.is_file():
                try:
                    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    lines = []
        elif node is not None:
            method = getattr(self.client, "read_logs", None)
            if method is not None and getattr(node, "host", "") and getattr(node, "http_port", 0):
                try:
                    payload = method(node.host, node.http_port, role, False)
                    lines = list(payload.get("lines") or []) if isinstance(payload, dict) else []
                except FastAggError:
                    lines = []
        tail = [line.strip() for line in lines if line.strip()][-6:]
        return " | ".join(tail)

    def _role_configured(self, key: str) -> bool:
        spec = (getattr(self, "_roles", {}) or {}).get(key) or {}
        if spec.get("model_path"):
            return True
        status = str(spec.get("status") or "")
        return status in {"assigned", "starting", "up", "failed", "replacing"}

    def _maybe_probe_roles(self) -> None:
        now = time.time()
        if now - float(getattr(self, "_role_probe_at", 0) or 0) < 20:
            return
        if self._job_alive("role-probe"):
            return
        self._role_probe_at = now
        self._spawn("role-probe", lambda: self.probe_roles_once(now=now, defer=True))
        if now - float(getattr(self, "_link_probe_at", 0) or 0) >= 300:
            self._link_probe_at = now
            self.measure_links()

    def probe_roles_once(self, *, now: float | None = None, results: dict | None = None, defer: bool = False) -> dict:
        """Один проход живых проверок. results подменяет сеть в тестах: role -> (ok, error, latency_ms)."""

        from fast_aggregation.cluster.role_health import fresh_check, mark_restart, note_result, restart_due

        moment = time.time() if now is None else now
        checks = dict(getattr(self, "_role_checks", {}) or {})
        supplied = results or {}
        for key, probe in (
            ("embedding", self._probe_embedding),
            ("rerank", self._probe_rerank),
            ("llm", self._probe_llm),
        ):
            spec = (getattr(self, "_roles", {}) or {}).get(key) or {}
            if spec.get("status") == "stopped":
                checks[key] = {
                    "state": "absent",
                    "error": "",
                    "detail": "остановлена",
                    "last_ok": None,
                    "latency_ms": None,
                    "fails": 0,
                    "restarts": [],
                    "restart_blocked": False,
                }
                continue
            if self._role_busy(key):
                previous = dict(checks.get(key) or fresh_check())
                previous["state"] = "checking"
                previous["detail"] = "запускается…"
                previous["error"] = ""
                checks[key] = previous
                continue
            if key != "llm" and not self._role_configured(key):
                checks[key] = {
                    "state": "absent",
                    "error": "",
                    "detail": "не развёрнута",
                    "last_ok": None,
                    "latency_ms": None,
                    "fails": 0,
                    "restarts": [],
                    "restart_blocked": False,
                }
                continue
            previous = checks.get(key) or fresh_check()
            if key in supplied:
                ok, error, latency = supplied[key]
            else:
                ok, error, latency = probe()
            if key in {"embedding", "rerank"} and not ok and _connect_timeout(error) and int((previous or {}).get("fails") or 0) >= 2:
                self._spawn(f"move-{key}", lambda key=key: self._move_failed_role(key))
            if key in {"embedding", "rerank"} and not ok and self._role_in_grace(key):
                current = dict(previous)
                current["state"] = "checking"
                current["detail"] = "запускается…"
                current["error"] = ""
                checks[key] = current
                continue
            if key in {"embedding", "rerank"} and not ok and _slow_aux_response(error):
                current = dict(previous)
                if previous.get("state") == "ok" or not previous.get("state"):
                    current["state"] = "ok" if previous.get("last_ok") else "degraded"
                current["detail"] = "Ответ роли медленный из-за загрузки CPU, это не падение."
                current["error"] = ""
                current["latency_ms"] = latency
                checks[key] = current
                continue
            current = note_result(previous, ok=ok, error=error, now=moment, latency_ms=latency)
            if not ok:
                tail = self._aux_log_excerpt(key)
                if tail and tail not in str(current.get("error") or ""):
                    current["error"] = (str(current.get("error") or error) + " Журнал: " + tail).strip()
                    current["detail"] = current["error"]
            if ok and key in {"embedding", "rerank"}:
                self._promote_role(key)
            if ok and key == "llm":
                current.pop("fail_at", None)
                note = str(getattr(self, "_llm_rpc_note", "") or "")
                if note:
                    current["detail"] = note
            elif key == "llm" and not ok and not current.get("fail_at"):
                current["fail_at"] = moment
            if restart_due(current, moment) and self._restart_allowed(key, current, moment):
                log.info("Перезапуск роли %s после %s неудачных проверок: %s", key, current.get("fails"), current.get("error"))
                if defer:
                    self._spawn(f"restart-{key}", lambda key=key: self._restart_checked_role(key))
                else:
                    self._restart_checked_role(key)
                current = mark_restart(current, moment)
                log.info("Роль %s отправлена на перезапуск, попыток за окно: %s", key, len(current.get("restarts") or []))
            checks[key] = current
        self._role_checks = self._heal_role_checks(checks)
        return checks

    def _promote_role(self, key: str) -> None:
        spec = (getattr(self, "_roles", {}) or {}).get(key)
        if not spec:
            return
        changed = spec.get("status") != "up" or spec.get("state") != "available"
        if spec.get("status") in {"assigned", "starting", "replacing", "up"}:
            spec["status"] = "up"
            spec["state"] = "available"
            spec["error"] = None
            spec["detail"] = "роль отвечает"
            if changed:
                self._save_persisted()

    def _restart_allowed(self, key: str, current: dict, moment: float) -> bool:
        if key == "llm" and self._work_busy():
            self._defer_model_change()
            return False
        if key != "llm":
            return True
        started = float(current.get("fail_at") or moment)
        if moment - started < 30:
            return False
        return True

    def _restart_checked_role(self, key: str) -> None:
        if key == "llm" and self._work_busy():
            self._defer_model_change()
            return
        if key == "llm":
            launch = dict(getattr(self, "_persisted_llm", None) or self._launch or {})
            if not launch.get("model_path") and not launch.get("hf_repo"):
                return
            try:
                self.start_cluster(
                    model_path=launch.get("model_path"),
                    hf_repo=launch.get("hf_repo"),
                    ctx_size=launch.get("ctx_size"),
                    parallel=int(launch.get("parallel") or 1),
                    allow_cpu=bool(launch.get("allow_cpu")),
                    reserve_mb=int(launch.get("reserve_mb") or 512),
                    cache_type=str(launch.get("cache_type") or "f16"),
                    cache_reuse=int(launch.get("cache_reuse") or 256),
                    slot_save_path=launch.get("slot_save_path") or None,
                    placement=str(launch.get("placement") or "auto"),
                    moe=bool(launch.get("moe")),
                    restart=self.phase == "running",
                )
            except FastAggError as exc:
                log.info("Перезапуск модели не удался: %s", exc)
            return
        spec = (getattr(self, "_roles", {}) or {}).get(key)
        if not spec:
            try:
                self.prepare_role(key)
            except FastAggError as exc:
                log.info("Роль %s не назначена заново: %s", key, exc)
            return
        node = self.registry.get(str(spec.get("node_id") or ""))
        spec["status"] = "assigned"
        spec["state"] = "assigned"
        spec["error"] = None
        if node is not None:
            self._try_launch_assigned(spec, node)
        else:
            try:
                self.prepare_role(key)
            except FastAggError as exc:
                log.info("Роль %s не перезапущена: %s", key, exc)

    def restart_role(self, role: str) -> dict:
        key = "rerank" if role == "reranker" else role
        if key not in {"embedding", "rerank", "llm"}:
            raise FastAggError("Роль должна быть embedding, rerank или llm")
        checks = dict(getattr(self, "_role_checks", {}) or {})
        row = dict(checks.get(key) or {})
        row["restart_blocked"] = False
        row["fails"] = 0
        row["state"] = "checking"
        row["detail"] = "проверяем…"
        row["error"] = ""
        checks[key] = row
        self._role_checks = checks
        log.info("Ручной перезапуск роли %s", key)
        self._restart_checked_role(key)
        spec = (getattr(self, "_roles", {}) or {}).get(key) or {}
        row = dict(self._role_checks.get(key) or {})
        if spec.get("status") == "up":
            row.update({"state": "ok", "error": "", "detail": "роль отвечает", "fails": 0})
        elif spec.get("error"):
            from fast_aggregation.cluster.role_health import mark_restart

            row = mark_restart(row, time.time())
            row.update({"state": "degraded", "error": spec.get("error"), "detail": spec.get("error")})
        self._role_checks[key] = row
        return {"role": key, "detail": row.get("detail") or "перезапуск роли запущен"}

    def _probe_embedding(self) -> tuple[bool, str, float | None]:
        return self._probe_aux("embedding", {"input": ["ping"]}, "embeddings")

    def _probe_rerank(self) -> tuple[bool, str, float | None]:
        return self._probe_aux("rerank", {"query": "ping", "documents": ["a", "b"]}, "rerank")

    def _probe_aux(self, role: str, payload: dict, kind: str, *, timeout: float | None = None) -> tuple[bool, str, float | None]:
        from fast_aggregation.api.bridge import CompatError, _call_role

        started = time.perf_counter()
        try:
            spec = (getattr(self, "_roles", {}) or {}).get(role) or {}
            from fast_aggregation.cluster.roles import role_on_cpu

            if timeout is None:
                timeout = 90 if role_on_cpu(spec) else 20
            data = _call_role(self, role, payload, kind, timeout=timeout, allow_starting=True)
        except CompatError as exc:
            return False, str(exc.detail), None
        latency = (time.perf_counter() - started) * 1000
        if kind == "embeddings":
            if not data or not data[0]:
                return False, "Эмбеддинг не вернул вектор", latency
        elif not isinstance(data, dict):
            return False, "Реранкер не вернул оценки", latency
        return True, "", latency

    def _rpc_probe_timeout(self, node_id: str = "") -> float:
        """Диагностический таймаут RPC. На медленном Wi-Fi 2 секунд мало, но это не повод гасить модель."""

        tracked = self.registry.get(node_id) if node_id else None
        rtt = float(getattr(tracked, "rtt_ms", 0) or 0) if tracked is not None else 0.0
        mbps = float(getattr(tracked, "bandwidth_mbps", 0) or 0) if tracked is not None else 0.0
        timeout = max(2.0, rtt / 1000.0 * 15.0)
        if mbps and mbps < 100:
            timeout = max(timeout, 8.0)
        return min(20.0, timeout)

    def _probe_llm(self) -> tuple[bool, str, float | None]:
        engine = self.engine
        if self.phase != "running" or engine is None or not engine.running():
            return False, "llama-server не запущен", None
        import httpx

        started = time.perf_counter()
        try:
            response = httpx.get(f"http://127.0.0.1:{self.engine_port}/health", timeout=5, trust_env=False)
            if response.status_code >= 400:
                return False, f"llama-server координатора ответил {response.status_code}", None
        except httpx.HTTPError as exc:
            return False, f"llama-server координатора не ответил: {exc}", None
        notes = []
        if self.plan is not None:
            local = self.node.settings.node_id if self.node is not None else ""
            for device in self.plan.devices:
                if local and device.node_id == local:
                    continue
                timeout = self._rpc_probe_timeout(device.node_id)
                if not _tcp_open(device.host, int(device.rpc_port or 0), timeout=timeout):
                    notes.append(f"RPC {device.node_name}:{device.rpc_port} медленный, модель не перезапускаю")
        self._llm_rpc_note = "; ".join(notes)
        latency = (time.perf_counter() - started) * 1000
        return True, "", latency

    def _refresh_cluster_probes(self) -> None:
        """Редкие чтения: ping и процессы видеокарты. Замер скачивания сюда не входит."""

        from fast_aggregation.cluster.netwatch import ping_host, route_to

        notes = getattr(self, "_net_notes", None)
        if not isinstance(notes, dict):
            notes = {}
            self._net_notes = notes
        for node in self.registry.cluster_nodes():
            if not node.host:
                continue
            current = dict(notes.get(node.node_id) or {})
            route = route_to(node.host) if not self._is_self_node(node) else {"ip": "127.0.0.1", "adapter": "loopback", "link_mbps": None}
            current.update(route)
            if self._is_self_node(node):
                current["ping"] = {"available": False, "detail": "это эта машина", "ms": None, "loss": None}
            else:
                current["ping"] = ping_host(node.host)
                if current["ping"].get("available") and current["ping"].get("ms") is not None:
                    self.registry.upsert_details(node.node_id, rtt_ms=float(current["ping"]["ms"]), seen=False)
                elif current["ping"].get("detail") == "ping недоступен":
                    self.registry.upsert_details(node.node_id, reset_rtt=True, seen=False)
            current["gpu_apps"] = self._gpu_apps_for(node)
            notes[node.node_id] = current

    def _gpu_apps_for(self, node) -> list[dict]:
        if self._is_self_node(node):
            from fast_aggregation.cluster.netwatch import parse_nvidia_apps

            try:
                import subprocess

                completed = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=4,
                )
            except (OSError, subprocess.TimeoutExpired):
                return []
            return parse_nvidia_apps((completed.stdout or "") + "\n" + (completed.stderr or ""))
        method = getattr(self.client, "gpu_apps", None)
        if method is None or not node.http_port:
            return []
        try:
            payload = method(node.host, int(node.http_port))
        except Exception:
            return []
        return list((payload or {}).get("apps") or []) if isinstance(payload, dict) else []

    def cluster_view(self) -> dict:
        launch = self._launch or {}
        model = self.active_model() or {}
        notes = getattr(self, "_net_notes", {}) or {}
        nodes = []
        for node in self.listed_nodes():
            extra = dict(notes.get(str(node.get("node_id") or "")) or {})
            gpus = []
            resources = node.get("resources") or {}
            for gpu in resources.get("gpus") or []:
                total = gpu.get("vram_total_mb")
                free = gpu.get("vram_free_mb")
                used = (total - free) if total is not None and free is not None else None
                gpus.append({"name": gpu.get("name"), "used_mb": used, "free_mb": free, "total_mb": total})
            nodes.append(
                {
                    "name": node.get("name"),
                    "node_id": node.get("node_id"),
                    "version": node.get("version"),
                    "host": node.get("host"),
                    "adapter": extra.get("adapter") or "",
                    "route_ip": extra.get("ip") or "",
                    "link_mbps": extra.get("link_mbps"),
                    "ping": extra.get("ping") or {"available": False, "detail": "ping недоступен", "ms": None, "loss": None},
                    "download_mbps": node.get("bandwidth_mbps"),
                    "health_ms": extra.get("health_ms"),
                    "gpus": gpus,
                    "gpu_apps": extra.get("gpu_apps") or [],
                }
            )
        roles = {}
        for key in ("embedding", "rerank"):
            spec = (getattr(self, "_roles", {}) or {}).get(key) or {}
            roles[key] = {
                "node": spec.get("node_label") or spec.get("node_id") or "",
                "device": spec.get("device") or spec.get("placement") or "",
                "state": spec.get("status") or spec.get("state") or "",
                "port": spec.get("bound_port") or spec.get("port"),
            }
        devices = []
        if self.plan is not None:
            devices = [{"name": device.node_name, "share": device.share} for device in self.plan.devices]
        return {
            "version": full_version(),
            "nodes": nodes,
            "llm": {
                "name": model.get("name") or "",
                "nodes": devices,
                "requested_ctx": model.get("requested_ctx"),
                "ctx": model.get("ctx"),
                "per_request": model.get("per_request"),
                "parallel": model.get("parallel") or 1,
                "note": model.get("ctx_note") or "",
            },
            "roles": roles,
            "slots": self._slot_summary(),
            "version_warnings": list(getattr(self, "_version_warnings", []) or []),
        }

    def measure_links(self) -> list[dict]:
        rows = []
        seen = dict(getattr(self, "_link_seen", {}) or {})
        for node in self.listed_nodes():
            host = node.get("host")
            if not host or node.get("local"):
                continue
            method = getattr(self.client, "measure", None)
            if method is None:
                continue
            try:
                measured = method(host, int(node.get("http_port") or 0))
            except Exception as exc:
                rows.append({"name": node.get("name"), "detail": f"Замер не удался: {exc}"})
                continue
            mbps = measured.get("bandwidth_mbps") if isinstance(measured, dict) else None
            if mbps is not None:
                self.registry.upsert_details(str(node.get("node_id")), bandwidth_mbps=float(mbps), seen=False)
                seen[str(node.get("node_id"))] = time.time()
            rows.append({"name": node.get("label") or node.get("name"), "mbps": mbps, "node_id": node.get("node_id")})
        self._link_seen = seen
        return rows

    def rag_bundle(self) -> dict:
        """Те же вызовы, что делает RAG: эмбеддинг, реранкер и короткий ответ."""

        steps = []
        started = time.perf_counter()
        try:
            vectors = self._embed_texts(["ping"])
            latency = (time.perf_counter() - started) * 1000
            dim = len(vectors[0]) if vectors and vectors[0] else 0
            steps.append({"step": "embeddings", "ok": bool(dim), "latency_ms": round(latency, 1), "detail": f"размерность {dim}" if dim else "пустой вектор"})
        except Exception as exc:
            steps.append({"step": "embeddings", "ok": False, "latency_ms": None, "detail": str(exc)})
        started = time.perf_counter()
        try:
            from fast_aggregation.api.bridge import _proxy_role

            ranked = _proxy_role(self, "rerank", {"query": "ping", "documents": ["a", "b"]}, "rerank")
            latency = (time.perf_counter() - started) * 1000
            scores = ranked.get("results") if isinstance(ranked, dict) else None
            steps.append({"step": "rerank", "ok": bool(scores), "latency_ms": round(latency, 1), "detail": "оценки есть" if scores else "оценок нет"})
        except Exception as exc:
            steps.append({"step": "rerank", "ok": False, "latency_ms": None, "detail": str(exc)})
        started = time.perf_counter()
        try:
            import httpx

            reason = ""
            from fast_aggregation.api.bridge import _role_not_ready

            reason = _role_not_ready(self, "llm")
            if reason:
                raise RuntimeError(reason)
            response = httpx.post(
                f"http://127.0.0.1:{self.engine_port}/completion",
                json={"prompt": "ping", "n_predict": 8, "stream": False},
                timeout=20,
                trust_env=False,
            )
            latency = (time.perf_counter() - started) * 1000
            if response.status_code >= 400:
                steps.append({"step": "chat", "ok": False, "latency_ms": round(latency, 1), "detail": f"ответ {response.status_code}"})
            else:
                body = response.json()
                tokens = int(body.get("tokens_predicted") or 0) or 8
                per_s = round(tokens / max(latency / 1000, 0.001), 1)
                steps.append({"step": "chat", "ok": True, "latency_ms": round(latency, 1), "detail": f"{per_s} ток/с"})
        except Exception as exc:
            steps.append({"step": "chat", "ok": False, "latency_ms": None, "detail": str(exc)})
        return {"steps": steps}

    def integration_view(self) -> dict:
        roles = getattr(self, "_roles", {}) or {}
        ctx = self.slot_context()
        model = ""
        if self._launch and self._launch.get("model_path"):
            model = Path(str(self._launch["model_path"])).name
        return {
            "api_port": getattr(self, "api_port", 11435),
            "api_bind": getattr(self, "api_bind", "127.0.0.1"),
            "effective_ctx": ctx,
            "llm": self._with_check(self._llm_public(model, ctx), "llm"),
            "embedding": self._with_check(_role_public(roles.get("embedding")), "embedding"),
            "reranker": self._with_check(_role_public(roles.get("rerank")), "rerank"),
            "replicas": self.replicas_view(),
            "queue": self.generation_queue().snapshot(),
            "failover_tries": 3,
            "failover_budget_sec": 90,
            "ports": {
                "dashboard": self.public_port,
                "api": getattr(self, "api_port", 11435),
                "api_bind": getattr(self, "api_bind", "127.0.0.1"),
                "rpc": getattr(self, "rpc_port", None),
                "discovery": getattr(self, "discovery_port", None),
            },
            "adapter": getattr(self, "adapter_name", ""),
        }

    def pair_code_ok(self, code: str) -> bool:
        if not self.pairing_code:
            return False
        if time.time() < self._pair_locked_until:
            return False
        offered = code.strip().upper()
        expected = self.pairing_code.upper()
        if len(offered) != len(expected):
            self._pair_fails += 1
            return False
        if hmac.compare_digest(expected, offered):
            self._pair_fails = 0
            return True
        self._pair_fails += 1
        if self._pair_fails >= 5:
            self._pair_locked_until = time.time() + 30
            self._pair_fails = 0
        return False

    def discover_subnet(self, cidr: str, port: int = NODE_HTTP_PORT) -> list[str]:
        job = self.begin_scan(cidr, port)
        return [item["host"] for item in job.get("found") or []]

    def begin_scan(self, cidr: str, port: int = NODE_HTTP_PORT) -> dict:
        import logging

        from fast_aggregation.discovery.scan import explain_scan, scan_hosts

        current = getattr(self, "_scan_job", None)
        if current and current.get("status") == "running":
            return current
        hosts = hosts_in_cidr(cidr)
        job: dict = {
            "status": "running",
            "probed": 0,
            "total": len(hosts),
            "found": [],
            "reason": "",
            "log": [],
            "port": port,
        }
        self._scan_job = job
        log = logging.getLogger("fast_aggregation.scan")

        def progress(done: int, _total: int, result) -> None:
            job["probed"] = done
            line = f"{result.host}: {result.state}"
            if result.detail:
                line += " — " + result.detail
            job["log"] = (job["log"] + [line])[-40:]
            log.info(line)
            if result.state == "hello" and result.hello:
                self._ingest_hello(result.host, port, result.hello)
                job["found"].append(
                    {
                        "host": result.host,
                        "port": port,
                        "name": result.hello.get("name") or result.host,
                        "summary": result.hello.get("summary") or "",
                        "paired": bool(result.hello.get("paired")),
                        "node_id": result.hello.get("node_id") or "",
                    }
                )

        def work() -> None:
            try:
                results = scan_hosts(hosts, port, on_progress=progress)
                job["reason"] = explain_scan(results)
                job["status"] = "done"
                log.info(job["reason"])
            except FastAggError as exc:
                job["status"] = "error"
                job["reason"] = str(exc)
                log.info("scan error: %s", exc)

        threading.Thread(target=work, name="fa-scan", daemon=True).start()
        return job

    def scan_view(self) -> dict:
        job = getattr(self, "_scan_job", None)
        if not job:
            return {"status": "idle", "probed": 0, "total": 0, "found": [], "reason": "", "log": []}
        return job

    def _ingest_hello(self, host: str, port: int, hello: dict) -> None:
        payload = dict(hello)
        payload["advertise_host"] = host
        payload["http_port"] = port
        try:
            self.apply_payload(payload, manual=True)
        except FastAggError:
            return

    def push_offer(self, host: str, port: int) -> dict:
        if not self.pairing_code or not self.fingerprint:
            raise FastAggError("На этом координаторе нет кода сопряжения")
        scheme = "https"
        payload = {
            "coordinator": f"{scheme}://{self.public_host}:{self.public_port}",
            "code": self.pairing_code,
            "fingerprint": self.fingerprint,
        }
        errors: list[str] = []
        for candidate in ("https", "http"):
            try:
                response = httpx.post(
                    f"{candidate}://{host}:{port}/v1/pair/offer",
                    json=payload,
                    timeout=3,
                    verify=False,
                )
            except httpx.HTTPError as exc:
                errors.append(str(exc))
                continue
            if response.status_code >= 400:
                errors.append(response.text.strip() or str(response.status_code))
                continue
            try:
                body = response.json()
            except ValueError:
                body = {"status": "sent"}
            body["host"] = host
            return body
        raise FastAggError("Узел не принял предложение. " + "; ".join(errors))

    def pairing_card(self) -> dict | None:
        if not self.pairing_code:
            return None
        from fast_aggregation.netinfo import interface_addresses, select_lan_addresses
        from fast_aggregation.security.token import join_uri

        rows = select_lan_addresses(interface_addresses(), primary_ip=str(self.public_host or ""))
        if not rows and self.public_host and not str(self.public_host).startswith("127."):
            rows = [{"ip": self.public_host, "name": "", "primary": True}]
        links = []
        primary_uri = ""
        for row in rows:
            uri = join_uri(row["ip"], self.public_port, self.pairing_code, self.fingerprint)
            if row.get("primary") and not primary_uri:
                primary_uri = uri
            links.append(
                {
                    "host": row["ip"],
                    "name": row.get("name") or "",
                    "primary": bool(row.get("primary")),
                    "uri": uri,
                    "command": f'fastagg join --url "{uri}"',
                }
            )
        qr_svg = pairing_qr_svg(primary_uri) if primary_uri else ""
        return {
            "code": self.pairing_code,
            "fingerprint": self.fingerprint,
            "port": self.public_port,
            "links": links,
            "qr_svg": qr_svg,
        }

    def rotate_pairing_code(self) -> dict:
        from fast_aggregation.security.token import new_code

        code = new_code()
        path = self.data_dir / "pairing_code"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
        self.pairing_code = code
        return self.pairing_card() or {}

    def command_preview(
        self,
        plan: PlacementPlan,
        *,
        model_path: str | None,
        hf_repo: str | None,
        ctx_size: int | None,
        parallel: int,
    ) -> str | None:
        if not model_path and not hf_repo:
            return None
        binary = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
        try:
            argv = llama_server_argv(
                Path(binary),
                plan,
                model_path=model_path,
                hf_repo=hf_repo,
                port=self.engine_port,
                ctx_size=ctx_size,
                parallel=parallel,
                local_node_id=self.node.settings.node_id if self.node else None,
                local_rpc_host=self._local_rpc_host(),
            )
        except ValueError:
            return None
        return preview_command(argv)

    def start_cluster(self, **kwargs):
        try:
            return self._start_cluster_once(**kwargs)
        except _RetryFit as step:
            self._record_fit_step(step.reason)
            return self.start_cluster(
                **{
                    **kwargs,
                    "cache_type": step.cache,
                    "ctx_size": step.ctx,
                    "allow_cpu": step.cpu or kwargs.get("allow_cpu", False),
                }
            )

    def _start_cluster_once(
        self,
        *,
        model_path: str | None,
        hf_repo: str | None,
        ctx_size: int | None,
        parallel: int,
        allow_cpu: bool,
        reserve_mb: int,
        cache_type: str = "f16",
        cache_reuse: int = 256,
        slot_save_path: str | None = None,
        placement: str = "auto",
        restart: bool = False,
        draft_path: str | None = None,
        lora_path: str | None = None,
        lora_scale: float | None = None,
        mmproj_path: str | None = None,
        jinja: bool = False,
        moe: bool | None = None,
        tune: bool = False,
        disable_thinking: bool = False,
        use_rpc: bool | None = None,
        gpu_layers: str | None = None,
        flash_attn: bool | None = None,
    ) -> dict:
        moe_on = self._moe_flag(moe, model_path)
        with self._lock:
            if not getattr(self, "_restore_call", False):
                self._restore_same_count = 0
                self._restore_same_stop = False
                self._llm_restore_give_up = False
            if not restart:
                self._ot_retried = False
                self._watch_stopped = False
                self._watch_attempts = 0
            if self.phase in {"starting", "stopping"}:
                raise FastAggError("Кластер уже меняет состояние")
            active = self.active_model()
            same = bool(model_path and active and active.get("path") == model_path)
            was_running = self.phase == "running"
            if self._work_busy() and (was_running or restart):
                self._defer_model_change()
                raise FastAggError(self._role_banner)
            credit_mb = 0.0
            if was_running and self.engine is not None and self.engine.running():
                credit_mb = self._running_gpu_credit()
            if was_running and restart:
                try:
                    self._project_fit(
                        model_path,
                        ctx_size=ctx_size,
                        parallel=parallel,
                        allow_cpu=allow_cpu,
                        reserve_mb=reserve_mb,
                        placement=placement,
                        moe_on=moe_on,
                    )
                except FastAggError as exc:
                    raise FastAggError(f"Перезапуск не начат, работающая модель на месте. {exc}") from exc
            if self.phase == "running" and not (same and restart):
                if same:
                    raise FastAggError("Модель уже запущена. Нажмите «Перезапустить», чтобы поднять её заново.")
                raise FastAggError("Кластер уже запущен. Сначала остановите его.")
            self._user_stop = False
            self.phase = "starting"
            self.error = None
            self._watch_banner = ""
            self._llm_restore_error = None
            if not was_running:
                self._release_own_servers()
            self._prepare_local_for_plan()
            self._started_remote = []
            self._set_deploy("check", "Проверка сборки", 0)
            try:
                self._requested_ctx = int(ctx_size or 0)
                fitted = self._fit_before_launch(model_path, cache_type, ctx_size, allow_cpu, reserve_mb, credit_mb=credit_mb)
                if fitted.get("deferred"):
                    raise FastAggError(str(fitted["reason"]))
                cache_type = str(fitted["cache_type"])
                ctx_size = int(fitted["ctx_size"])
                self._ctx_reason = str(fitted.get("ctx_reason") or "")
                if self._requested_ctx and ctx_size < self._requested_ctx and not self._ctx_reason:
                    self._ctx_reason = f"Контекст снижен с {self._requested_ctx} до {ctx_size}, потому что модель не влезла в память"
                if fitted.get("cpu_layers"):
                    allow_cpu = True
                parallel = int(fitted["parallel"])
                self._claim_engine_port()
                self._validate_model(model_path, hf_repo)
                self._check_loras(model_path)
                if self.node is not None:
                    self.node.refresh_resources()
                    self.publish_local()
                self._refresh_known_nodes()
                if model_path and ctx_size == 0:
                    try:
                        hinted = self.suggest_context(
                            model_path,
                            cache=cache_type or "f16",
                            parallel=parallel,
                            allow_cpu=allow_cpu,
                            reserve_mb=reserve_mb,
                        )
                        ctx_size = int(hinted.get("ctx") or 0) or 2048
                    except FastAggError:
                        ctx_size = 2048
                need = estimate_need(model_path, ctx_size=ctx_size, parallel=parallel, cache=cache_type or "f16")
                if same and restart and need is not None and self.node is not None:
                    from fast_aggregation.recovery import credit_gpu_free

                    credit_gpu_free(self.node.resources, int(need.weight_mb))
                    self.publish_local()
                plan = self.preview_plan(
                    allow_cpu=allow_cpu,
                    reserve_mb=reserve_mb,
                    need_mb=need.total_mb if need else None,
                )
                mode = (placement or "auto").strip().lower()
                if mode not in {"auto", "single", "split", "replica"}:
                    mode = "auto"
                raw_need = need
                need, expert = self._shape_plan(model_path, raw_need, plan, mode, moe_on)
                if expert.get("error"):
                    raise PlacementError(str(expert["error"]))
                self._expert_active = bool(expert.get("active"))
                self._expert_pattern = str(expert.get("pattern") or "")
                credit = 0.0
                if same and restart and raw_need is not None:
                    from fast_aggregation.recovery import releasable_weight_mb

                    credit = releasable_weight_mb(True, raw_need.weight_mb)
                    assert_fits(plan, need, credit_mb=credit)
                    self._stop_unlocked(keep_launch=True, keep_aux=True)
                    if self.node is not None:
                        self.node.refresh_resources()
                        self.publish_local()
                        if need is not None:
                            from fast_aggregation.recovery import credit_gpu_free

                            credit_gpu_free(self.node.resources, int(need.weight_mb))
                    plan = self.preview_plan(
                        allow_cpu=allow_cpu,
                        reserve_mb=reserve_mb,
                        need_mb=raw_need.total_mb if raw_need else None,
                    )
                    need, expert = self._shape_plan(model_path, raw_need, plan, mode, moe_on)
                    if expert.get("error"):
                        raise PlacementError(str(expert["error"]))
                    self._expert_active = bool(expert.get("active"))
                    self._expert_pattern = str(expert.get("pattern") or "")
                note = assert_fits(plan, need, breakdown=self._memory_breakdown(reserve_mb))
                if note:
                    plan.warnings.append(note)
                self.plan = plan
                if len({device.node_id for device in plan.devices}) == 1 and mode != "split":
                    self._assign_side_roles(plan.devices[0].node_id)
                from fast_aggregation.cluster.autodeploy import is_compact_model, native_context
                from fast_aggregation.cluster.slotsave import ensure_slot_dir, resolve_slot_save_path

                compact = bool(model_path and is_compact_model(model_path))
                native_ctx = native_context(model_path) if model_path else 0
                if compact:
                    # Мелкие модели (Svod 50M–250M и т.п.) не гоняем через RPC + flash-attn + q8.
                    if use_rpc is None:
                        use_rpc = False
                    if str(cache_type or "f16").lower() in {"q8_0", "q4_0"}:
                        cache_type = "f16"
                        plan.warnings.append("Для компактной модели KV сброшен на f16 без flash-attn и без RPC")
                    allow_cpu = True
                    if native_ctx > 0 and (not ctx_size or int(ctx_size) > native_ctx):
                        if self._requested_ctx and int(self._requested_ctx) > native_ctx:
                            self._ctx_reason = (
                                self._ctx_reason
                                or f"Контекст снижен до родного {native_ctx}: у модели маленький n_ctx"
                            )
                        ctx_size = native_ctx
                    if flash_attn is None:
                        flash_attn = False
                    if not gpu_layers:
                        gpu_layers = "0"
                resolved_rpc = True if use_rpc is None else bool(use_rpc)
                resolved_layers = str(gpu_layers or "all")
                resolved_slot = resolve_slot_save_path(self.data_dir, model_path, slot_save_path)
                ensure_slot_dir(resolved_slot)
                self._launch = {
                    "model_path": model_path,
                    "hf_repo": hf_repo,
                    "ctx_size": ctx_size,
                    "requested_ctx": int(getattr(self, "_requested_ctx", 0) or ctx_size or 0),
                    "ctx_reason": str(getattr(self, "_ctx_reason", "") or ""),
                    "parallel": parallel,
                    "allow_cpu": allow_cpu,
                    "reserve_mb": reserve_mb,
                    "cache_type": cache_type or "f16",
                    "cache_reuse": cache_reuse or 256,
                    "slot_save_path": resolved_slot or "",
                    "placement": placement or "auto",
                    "draft_path": draft_path or "",
                    "lora_path": lora_path or "",
                    "lora_scale": lora_scale,
                    "loras": list((getattr(self, "_profile", None) or {}).get("loras") or []),
                    "mmproj_path": mmproj_path or "",
                    "jinja": bool(jinja),
                    "disable_thinking": bool(disable_thinking),
                    "use_rpc": resolved_rpc,
                    "gpu_layers": resolved_layers,
                    "flash_attn": flash_attn,
                }
                if not self._launch.get("mmproj_path") and model_path:
                    from fast_aggregation.cluster.v10 import find_mmproj

                    found_mmproj = find_mmproj(model_path, [str(folder) for folder in self.model_folders()])
                    if found_mmproj:
                        self._launch["mmproj_path"] = found_mmproj
                from fast_aggregation.cluster.fit import read_gguf_metadata
                from fast_aggregation.cluster.v11 import (
                    apply_tuned_weights,
                    choose_cache_reuse,
                    choose_parallel,
                    detect_moe,
                    moe_note,
                    moe_override,
                )

                meta = {}
                if model_path:
                    try:
                        meta = read_gguf_metadata(Path(model_path))
                    except (OSError, ValueError):
                        meta = {}
                detected = detect_moe("", meta)
                use_moe = bool(moe) and detected
                from fast_aggregation.runtime.commands import plan_rpc_endpoints
                from fast_aggregation.cluster.v11 import parse_buffer_types, rpc_buffer_names

                built = rpc_buffer_names(
                    plan_rpc_endpoints(
                        plan,
                        local_node_id=self.node.settings.node_id if self.node else None,
                        local_rpc_host=self._local_rpc_host(),
                    )
                )
                probed = parse_buffer_types(getattr(self, "_buffer_listing", "") or "")
                buffers = [item for item in built if item in probed] if probed else built
                if probed and "CPU" in probed and "CPU" not in buffers:
                    buffers = ["CPU", *buffers]
                from fast_aggregation.cluster.v11 import sanitize_override_tensors

                offload = self._expert_pattern if getattr(self, "_expert_active", False) else None
                rules = sanitize_override_tensors(
                    moe_override(plan, use_moe, detected, buffers, offload_pattern=offload),
                    buffers,
                )
                note = moe_note(rules, detected)
                if note:
                    plan.warnings.append(note)
                if tune:
                    plan.warnings.extend(apply_tuned_weights(plan))
                    free = min((device.memory_mb for device in plan.devices), default=0)
                    requested = int(getattr(self, "_requested_ctx", 0) or ctx_size or 4096)
                    floor = max(requested, int(ctx_size or 0), self._client_min_ctx())
                    picked = choose_parallel(
                        free,
                        int(ctx_size or 4096),
                        self.generation_queue().snapshot().get("waiting", 0),
                        floor,
                    )
                    slots = max(1, int(picked["parallel"] or 1))
                    total = max(int(picked["ctx"] or ctx_size or 4096), floor)
                    if slots > 1 and total // slots < floor:
                        slots = 1
                    self._launch["parallel"] = slots
                    self._launch["ctx_size"] = total
                    self._launch["cache_reuse"] = choose_cache_reuse(free)
                    plan.warnings.append(picked["detail"])
                self._launch["moe"] = bool(moe_on)
                self._launch["tune"] = bool(tune)
                seen_nodes: list[str] = []
                for device in plan.devices:
                    label = device.node_name or ""
                    if label and label not in seen_nodes:
                        seen_nodes.append(label)
                self._launch["nodes"] = seen_nodes
                self._launch["override_tensors"] = rules
                self.plan = plan
                if mode == "replica":
                    self._activate_replicas(str(model_path), need, int(ctx_size or 4096))
                    self.phase = "running"
                    self._commit_llm()
                    self._reprobe_kept_roles()
                    self._set_deploy("ready", "Реплики готовы", 100)
                    return self.state()
                if self._launch.get("use_rpc", True):
                    self._set_deploy("rpc", "Запуск RPC на узлах", 0, nodes=[])
                    self._note_version_mismatch(plan)
                    self._check_split_cache(plan, need)
                    self._start_workers(plan)
                else:
                    self._set_deploy("rpc", "Локальный запуск без RPC", 100, nodes=[])
                self._set_deploy("unpack", "Распаковка сборки", 0)
                binary = self._ensure_engine_binary()
                argv = self._filter_launch_argv(
                    binary,
                    llama_server_argv(
                    binary,
                    plan,
                    model_path=model_path,
                    hf_repo=hf_repo,
                    port=self.engine_port,
                    ctx_size=int(self._launch.get("ctx_size") or 0) or None,
                    parallel=int(self._launch.get("parallel") or 1),
                    gpu_layers=str(self._launch.get("gpu_layers") or "all"),
                    local_node_id=self.node.settings.node_id if self.node else None,
                    local_rpc_host=self._local_rpc_host(),
                    cache_type=str(self._launch.get("cache_type") or "f16"),
                    cache_reuse=0 if (self._profile or {}).get("prompt_cache") is False else int(self._launch.get("cache_reuse") or 256),
                    slot_save_path=self._launch.get("slot_save_path") or None,
                    draft_path=self._launch.get("draft_path") or None,
                    lora_path=self._launch.get("lora_path") or None,
                    lora_scale=self._launch.get("lora_scale"),
                    loras=list((self._profile or {}).get("loras") or self._launch.get("loras") or []),
                    mmproj_path=self._launch.get("mmproj_path") or None,
                    enable_jinja=bool(self._launch.get("jinja")),
                    override_tensors=list(self._launch.get("override_tensors") or []),
                    use_rpc=bool(self._launch.get("use_rpc", True)),
                    flash_attn=self._launch.get("flash_attn"),
                    ),
                )
                log_path = self.data_dir / "logs" / "llama-server.log"
                try:
                    self.supervise_once()
                except Exception:
                    log.exception("Надзор перед запуском модели")
                process = self._process_factory(argv, binary.parent, log_path)
                self._stamp_engine_env(process)
                self.engine = process
                process.start()
                self._note_server_pid(process)
                self._note_cached_weights(plan, model_path or "")
                self._set_deploy("load", "Передача весов на узлы", 0)
                if not self._wait_until_healthy():
                    tail = "\n".join(process.tail(40))
                    from fast_aggregation.cluster.v11 import ot_argument_error, parse_buffer_types

                    listed = parse_buffer_types(tail)
                    if listed:
                        self._buffer_listing = tail
                    if rules and ot_argument_error(tail) and not getattr(self, "_ot_retried", False):
                        self._ot_retried = True
                        try:
                            process.stop()
                        except Exception:
                            pass
                        self._launch["override_tensors"] = []
                        self._moe_note = "Флаг -ot не подошёл к буферам llama-server. Модель запущена без выгрузки экспертов."
                        argv = [item for item in argv]
                        while "-ot" in argv:
                            at = argv.index("-ot")
                            del argv[at : at + 2]
                        process = self._process_factory(argv, binary.parent, log_path)
                        self._stamp_engine_env(process)
                        self.engine = process
                        process.start()
                        self._note_server_pid(process)
                        if self._wait_until_healthy():
                            self._running_gpu_mb = float(need.total_mb) if need is not None else 0.0
                            self.phase = "running"
                            self.error = None
                            self._watch_banner = ""
                            self._llm_restore_error = None
                            self._commit_llm()
                            self._reprobe_kept_roles()
                            self._set_deploy("ready", self._moe_note, 100)
                            self.schedule_bench()
                            return self.state()
                        tail = "\n".join(process.tail(40))
                    code = process.exit_code()
                    reason = getattr(self, "_load_reason", "") or "нет ответа /health"
                    code_text = f" Код выхода: {code}." if code not in (None, 0) else ""
                    self._remember_crash("llama-server", code, tail)
                    raise RuntimeError_(
                        f"llama-server не ответил на /health. Причина: {reason}.{code_text} {tail}".rstrip()
                    )
                self._running_gpu_mb = float(need.total_mb) if need is not None else 0.0
                self.phase = "running"
                self.error = None
                self._watch_banner = ""
                self._llm_restore_error = None
                self._archive_recovery()
                self._record_launch("ok")
                self._commit_llm()
                self._reprobe_kept_roles()
                self._set_deploy("ready", "Готово", 100)
                self.schedule_bench()
                return self.state()
            except Exception as exc:
                if self._work_busy() and was_running and self.engine is not None and self.engine.running():
                    self.phase = "running"
                    self.error = None
                    self._defer_model_change()
                    raise FastAggError(self._role_banner) from exc
                if was_running and restart and self.phase == "starting" and self.engine is not None and self.engine.running():
                    self.phase = "running"
                    self.error = None
                    raise FastAggError(f"Перезапуск не начат, работающая модель на месте. {exc}") from exc
                if self._can_retry_fit(exc, cache_type, ctx_size, allow_cpu):
                    self._stop_processes(force=True, keep_local_rpc=True)
                    self.phase = "idle"
                    self.error = None
                    raise self._fit_retry
                self.error = str(exc)
                self.phase = "error"
                self._record_launch("oom_or_fail")
                stage = str(self.deploy.get("label") or "запуск")
                self._set_deploy("error", stage, self.deploy.get("percent"), detail=str(exc))
                log.info("Запуск не удался, останавливаю процессы этого развёртывания")
                self._stop_processes(force=True, keep_local_rpc=True)
                self._reap_orphans()
                if isinstance(exc, FastAggError):
                    raise
                raise RuntimeError_(str(exc)) from exc

    def active_model(self) -> dict | None:
        if self.phase != "running":
            return None
        launch = self._launch or {}
        path = str(launch.get("model_path") or "")
        if not path and not launch.get("hf_repo"):
            return None
        name = Path(path).name if path else str(launch.get("hf_repo"))
        return {
            "name": name,
            "path": path,
            "ctx": launch.get("ctx_size"),
            "requested_ctx": launch.get("requested_ctx") or launch.get("ctx_size"),
            "parallel": int(launch.get("parallel") or 1),
            "per_request": self.slot_context() if launch.get("ctx_size") else None,
            "ctx_note": launch.get("ctx_reason") or "",
            "cache_type": launch.get("cache_type") or "f16",
            "placement": launch.get("placement") or "auto",
            "running": True,
        }

    def failed_model(self) -> dict | None:
        if self.phase != "error":
            return None
        launch = self._launch or {}
        path = str(launch.get("model_path") or "")
        repo = str(launch.get("hf_repo") or "")
        if not path and not repo:
            return None
        return {"name": Path(path).name if path else repo, "path": path}

    def switch_model(
        self,
        model_path: str,
        *,
        ctx_size: int | None = None,
        cache_type: str | None = None,
        placement: str | None = None,
        moe: bool | None = None,
        allow_cpu: bool | None = None,
        reserve_mb: int | None = None,
        disable_thinking: bool | None = None,
    ) -> dict:
        from fast_aggregation.cluster.fit import estimate_need
        from fast_aggregation.cluster.v11 import append_audit, can_overlap

        if self._work_busy():
            self._defer_model_change()
            raise FastAggError(self._role_banner)
        previous = (self.active_model() or {}).get("name") or "текущей"
        launch = dict(self._launch or {})
        moe_on = self._moe_flag(moe, model_path)
        ctx = launch.get("ctx_size") if ctx_size is None else ctx_size
        cache = cache_type or str(launch.get("cache_type") or "f16")
        place = placement or str(launch.get("placement") or "auto")
        try:
            need = estimate_need(model_path, ctx_size=ctx, parallel=1, cache=cache)
        except (OSError, ValueError):
            need = None
        need_mb = need.total_mb if need else None
        live_ok = (
            self.phase == "running"
            and self.plan is not None
            and not self._switch_needs_cold(need_mb)
            and can_overlap(self.plan.devices, need_mb)
        )
        if live_ok:
            try:
                return self._swap_live(model_path, launch)
            except Exception as exc:
                append_audit(self.data_dir, "model", f"Бесшовное переключение не удалось: {exc}")
        previous_launch = dict(launch)
        previous_path = str(previous_launch.get("model_path") or "")
        if self.phase == "running":
            try:
                self._project_fit(
                    model_path,
                    ctx_size=ctx,
                    parallel=int(launch.get("parallel") or 1),
                    allow_cpu=bool(launch.get("allow_cpu") if allow_cpu is None else allow_cpu),
                    reserve_mb=int((launch.get("reserve_mb") if reserve_mb is None else reserve_mb) or 512),
                    placement=place,
                    moe_on=moe_on,
                    cache=cache,
                )
            except FastAggError as exc:
                raise FastAggError(f"Переключение не начато, работающая модель на месте. {exc}") from exc
            self._swap_note = "Перезапуск с остановкой текущей модели. RPC и видеопамять освобождаются перед новой загрузкой."
            target = Path(model_path).name
            self._set_deploy(
                "switch",
                "Перезапуск с остановкой текущей модели",
                0,
                detail=f"Останавливаю {previous}, затем запускаю {target}",
            )
            self.stop_cluster(keep_launch=True, keep_aux=True, reason="переключение модели", actor="пользователь")
            self._wait_engine_release()
            self._wait_vram_release()
        target = Path(model_path).name
        self._set_deploy("switch", f"Переключение с {previous} на {target}", 0)
        try:
            return self._start_from_launch(
                model_path,
                launch,
                ctx_size=ctx,
                cache_type=cache,
                placement=place,
                moe=moe_on,
                allow_cpu=allow_cpu,
                reserve_mb=reserve_mb,
                disable_thinking=disable_thinking,
            )
        except Exception as exc:
            if previous_path:
                try:
                    self._start_from_launch(
                        previous_path,
                        previous_launch,
                        ctx_size=previous_launch.get("ctx_size"),
                        cache_type=str(previous_launch.get("cache_type") or "f16"),
                        placement=str(previous_launch.get("placement") or "auto"),
                        moe=previous_launch.get("moe"),
                        allow_cpu=previous_launch.get("allow_cpu"),
                        reserve_mb=previous_launch.get("reserve_mb"),
                        disable_thinking=previous_launch.get("disable_thinking"),
                    )
                except Exception as restore_exc:
                    raise FastAggError(
                        f"Новая модель не поднялась, и предыдущую вернуть не удалось: {restore_exc}"
                    ) from exc
                raise FastAggError(f"Новая модель не поднялась. Снова запущена {previous}. {exc}") from exc
            raise

    def _swap_live(self, model_path: str, launch: dict) -> dict:
        from fast_aggregation.cluster.slotsave import ensure_slot_dir, resolve_slot_save_path
        from fast_aggregation.cluster.v11 import append_audit

        new_port = int(self.engine_port) + 100
        binary = self._ensure_engine_binary()
        plan = self.plan
        slot_path = resolve_slot_save_path(self.data_dir, model_path, launch.get("slot_save_path"))
        ensure_slot_dir(slot_path)
        argv = llama_server_argv(
            binary,
            plan,
            model_path=model_path,
            hf_repo=None,
            port=new_port,
            ctx_size=launch.get("ctx_size"),
            parallel=int(launch.get("parallel") or 1),
            gpu_layers=str(launch.get("gpu_layers") or "all"),
            local_node_id=self.node.settings.node_id if self.node else None,
            local_rpc_host=self._local_rpc_host(),
            cache_type=str(launch.get("cache_type") or "f16"),
            cache_reuse=int(launch.get("cache_reuse") or 256),
            slot_save_path=slot_path,
            draft_path=launch.get("draft_path") or None,
            lora_path=launch.get("lora_path") or None,
            lora_scale=launch.get("lora_scale"),
            loras=list(launch.get("loras") or []),
            mmproj_path=launch.get("mmproj_path") or None,
            enable_jinja=bool(launch.get("jinja")),
            override_tensors=list(launch.get("override_tensors") or []),
            use_rpc=bool(launch.get("use_rpc", True)),
            flash_attn=launch.get("flash_attn"),
        )
        process = self._process_factory(argv, binary.parent, self.data_dir / "logs" / "llama-server-next.log")
        process.start()
        if self._health_check is not None:
            ok = bool(self._health_check())
        else:
            ok = False
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                try:
                    response = httpx.get(f"http://127.0.0.1:{new_port}/health", timeout=1, trust_env=False)
                    if response.status_code == 200:
                        ok = True
                        break
                except httpx.HTTPError:
                    time.sleep(0.3)
        if ok is False:
            try:
                process.stop()
            except Exception:
                pass
            raise FastAggError("Новая модель не ответила. Старая продолжает работать.")
        old = self.engine
        self.engine = process
        self._note_server_pid(process)
        self.engine_port = new_port
        self._traffic_port = new_port
        launch = dict(launch)
        launch["model_path"] = model_path
        self._launch = launch
        try:
            self._running_gpu_mb = Path(model_path).stat().st_size / (1024 * 1024)
        except OSError:
            self._running_gpu_mb = 0.0
        self.phase = "running"
        if old is not None:
            try:
                old.stop()
            except Exception:
                pass
        append_audit(self.data_dir, "model", f"Трафик переключён на {Path(model_path).name}, прежний процесс остановлен")
        return self.state()

    def slot_context(self) -> int:
        """Контекст одного запроса: n_ctx из /props либо ctx_size // parallel."""

        launch = self._launch or {}
        total = int(launch.get("ctx_size") or 4096)
        parallel = max(1, int(launch.get("parallel") or 1))
        props = self._engine_props()
        if props:
            settings = props.get("default_generation_settings") if isinstance(props.get("default_generation_settings"), dict) else {}
            n_ctx = props.get("n_ctx") or settings.get("n_ctx")
            try:
                if n_ctx:
                    return max(1, int(n_ctx))
            except (TypeError, ValueError):
                pass
            slots = props.get("total_slots") or parallel
            try:
                slots = max(1, int(slots))
            except (TypeError, ValueError):
                slots = parallel
            unified = props.get("kv_unified")
            if unified is False or (unified is None and slots > 1):
                return max(1, total // slots)
        if parallel > 1:
            return max(1, total // parallel)
        return max(1, total)

    def _engine_props(self) -> dict:
        if self.phase != "running":
            return {}
        cached = getattr(self, "_props_cache", None)
        stamp = float(getattr(self, "_props_cache_at", 0) or 0)
        if isinstance(cached, dict) and time.monotonic() - stamp < 2:
            return cached
        port = int(getattr(self, "_traffic_port", 0) or 0) or int(self.engine_port or 0)
        if not port:
            return {}
        try:
            response = httpx.get(f"http://127.0.0.1:{port}/props", timeout=0.6, trust_env=False)
            data = response.json() if response.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            data = {}
        self._props_cache = data if isinstance(data, dict) else {}
        self._props_cache_at = time.monotonic()
        return self._props_cache

    def _engine_uses_rpc(self) -> bool:
        launch = self._launch or {}
        if "use_rpc" in launch:
            return bool(launch.get("use_rpc"))
        engine = self.engine
        args = [str(part) for part in (getattr(engine, "args", None) or getattr(engine, "argv", None) or [])]
        if "--rpc" in args:
            return True
        if args:
            return False
        plan = self.plan
        if plan is None:
            return False
        from fast_aggregation.runtime.commands import plan_rpc_endpoints

        endpoints = plan_rpc_endpoints(
            plan,
            local_node_id=self.node.settings.node_id if self.node else None,
            local_rpc_host=self._local_rpc_host(),
        )
        return bool(endpoints)

    def _switch_needs_cold(self, need_mb: float | None) -> bool:
        if self._engine_uses_rpc():
            return True
        free = self._local_nvidia_free()
        if free is not None and need_mb and float(free) < float(need_mb):
            return True
        return False

    def _start_from_launch(
        self,
        model_path: str,
        launch: dict,
        *,
        ctx_size,
        cache_type: str,
        placement: str,
        moe,
        allow_cpu,
        reserve_mb,
        disable_thinking,
    ) -> dict:
        return self.start_cluster(
            model_path=model_path,
            hf_repo=launch.get("hf_repo"),
            ctx_size=ctx_size,
            parallel=int(launch.get("parallel") or 1),
            allow_cpu=bool(launch.get("allow_cpu") if allow_cpu is None else allow_cpu),
            reserve_mb=int((launch.get("reserve_mb") if reserve_mb is None else reserve_mb) or 512),
            cache_type=cache_type,
            cache_reuse=int(launch.get("cache_reuse") or 256),
            slot_save_path=launch.get("slot_save_path") or None,
            placement=placement,
            draft_path=launch.get("draft_path") or None,
            lora_path=launch.get("lora_path") or None,
            lora_scale=launch.get("lora_scale"),
            mmproj_path=launch.get("mmproj_path") or None,
            jinja=bool(launch.get("jinja")),
            moe=moe,
            tune=bool(launch.get("tune")),
            disable_thinking=bool(launch.get("disable_thinking") if disable_thinking is None else disable_thinking),
            use_rpc=launch.get("use_rpc"),
            gpu_layers=launch.get("gpu_layers"),
            flash_attn=launch.get("flash_attn"),
        )

    def _slot_summary(self) -> dict:
        from fast_aggregation.cluster.b74 import summarize_slots

        snap = self.engine_snapshot() if self.phase == "running" else {"slots": []}
        queue = self.generation_queue()
        return summarize_slots(snap.get("slots") or [], started_at=getattr(queue, "started_at", None))

    def _record_launch(self, result: str) -> None:
        from fast_aggregation.cluster.b74 import record_launch

        launch = self._launch or {}
        path = str(launch.get("model_path") or "")
        nodes = ",".join(sorted(device.node_id for device in (self.plan.devices if self.plan is not None else [])))
        try:
            size = Path(path).stat().st_size if path else 0
        except OSError:
            size = 0
        record_launch(
            self.data_dir,
            {
                "model": Path(path).name if path else str(launch.get("hf_repo") or ""),
                "size": size,
                "nodes": nodes,
                "cache": str(launch.get("cache_type") or "f16"),
                "ctx_size": int(launch.get("ctx_size") or 0),
                "result": result,
            },
        )

    def _note_version_mismatch(self, plan) -> None:
        from fast_aggregation.cluster.b74 import version_warnings
        from fast_aggregation.version import full_version

        wanted = {device.node_id for device in plan.devices}
        rows = [node for node in self.listed_nodes() if str(node.get("node_id") or "") in wanted]
        notes = version_warnings(full_version(), rows)
        self._version_warnings = notes
        if notes:
            plan.warnings.append("Версии узлов расходятся: " + "; ".join(notes))

    def _wait_vram_release(self) -> None:
        before = self._local_nvidia_free()
        if before is None and self.node is None:
            return
        deadline = time.monotonic() + 12
        last = before
        while time.monotonic() < deadline:
            if self.node is not None:
                try:
                    self.node.refresh_resources()
                    self.publish_local()
                except Exception:
                    pass
            now = self._local_nvidia_free()
            if now is None:
                return
            if last is not None and now >= last + 256:
                return
            if before is not None and now >= before:
                time.sleep(0.4)
                again = self._local_nvidia_free()
                if again is not None and again >= now:
                    return
            last = now
            time.sleep(0.4)

    def restart_node_rpc(self, node_id: str) -> dict:
        if self._work_busy():
            raise FastAggError("Сейчас идёт генерация. Перезапуск rpc-server отложен, чтобы не оборвать ответ.")
        tracked = self.registry.get(node_id)
        own = self.node.settings.node_id if self.node is not None else ""
        if self.node is not None and node_id in {own, "local", ""}:
            return self.node.restart_rpc()
        if tracked is None:
            raise FastAggError("Узел не найден")
        restart = getattr(self.client, "restart_rpc", None)
        if restart is not None:
            return restart(tracked.host, tracked.http_port)
        self.client.stop_rpc(tracked.host, tracked.http_port)
        return self.client.start_rpc(tracked.host, tracked.http_port, {"release": self.release, "backend": tracked.preferred_backend})

    def reset_hung_slot(self) -> dict:
        port = int(getattr(self, "_traffic_port", 0) or 0) or int(self.engine_port or 0)
        cleared = []
        try:
            response = httpx.get(f"http://127.0.0.1:{port}/slots", timeout=2, trust_env=False)
            slots = response.json() if response.status_code == 200 else []
        except (httpx.HTTPError, ValueError):
            slots = []
        for item in slots if isinstance(slots, list) else []:
            if not isinstance(item, dict):
                continue
            slot_id = item.get("id")
            if slot_id is None:
                continue
            try:
                httpx.post(f"http://127.0.0.1:{port}/slots/{int(slot_id)}?action=erase", timeout=3, trust_env=False)
                cleared.append(int(slot_id))
            except (httpx.HTTPError, TypeError, ValueError):
                continue
        queue = self.generation_queue()
        if queue.active:
            queue.release()
        return {"cleared": cleared, "model_running": self.phase == "running"}

    def clear_cluster_cache(self) -> dict:
        if self._work_busy() or self.phase == "running":
            raise FastAggError("Сначала остановите модель. Очистка кэша во время генерации не выполняется.")
        from fast_aggregation.cluster.b74 import folder_size_mb

        freed = 0
        kv = self.data_dir / "kv"
        if kv.is_dir():
            freed += folder_size_mb(kv)
            shutil_rm = __import__("shutil")
            shutil_rm.rmtree(kv, ignore_errors=True)
        if self.node is not None:
            try:
                result = self.node.clear_rpc_cache()
                freed += int((result or {}).get("cleared_bytes") or 0) // (1024 * 1024)
            except Exception:
                pass
        for node in self.registry.cluster_nodes():
            method = getattr(self.client, "clear_rpc_cache", None)
            if method is None or not node.http_port:
                continue
            if self.node is not None and node.node_id == self.node.settings.node_id:
                continue
            try:
                result = method(node.host, int(node.http_port))
                freed += int((result or {}).get("cleared_bytes") or 0) // (1024 * 1024)
            except Exception:
                continue
        return {"freed_mb": freed, "detail": f"Освобождено {freed} МиБ"}

    def _path_under(self, path: Path, root: Path) -> bool:
        try:
            path.resolve().relative_to(root.resolve())
            return True
        except (OSError, ValueError):
            return False

    def _pid_is_our_llama(self, pid: int) -> bool:
        if not pid_alive(int(pid)):
            return False
        from fast_aggregation.cluster.pidregistry import owned_entry

        if owned_entry(self.data_dir, int(pid)) is not None:
            return True
        try:
            import psutil

            live = psutil.Process(int(pid))
            name = Path(live.name() or "").name.lower()
            if name not in {"llama-server", "llama-server.exe"}:
                return False
            exe = Path(live.exe() or "")
            roots = [self.data_dir / "runtimes"]
            bin_dir = getattr(self, "llama_bin_dir", None)
            if bin_dir:
                roots.append(Path(bin_dir))
            node_data = getattr(getattr(self.node, "settings", None), "data_dir", None) if self.node is not None else None
            if node_data:
                roots.append(Path(node_data) / "runtimes")
            return any(self._path_under(exe, root) for root in roots)
        except Exception:
            return False

    def _wait_engine_release(self) -> None:
        deadline = time.monotonic() + 8
        pid = getattr(self, "_last_engine_pid", None)
        if not pid or not self._pid_is_our_llama(int(pid)):
            return
        while time.monotonic() < deadline:
            if not pid_alive(int(pid)):
                return
            kill_process_tree(int(pid))
            time.sleep(0.2)

    def stop_cluster(self, *, keep_launch: bool = False, keep_aux: bool = False, reason: str = "", actor: str = "") -> dict:
        before_free = self._remote_vram_free()
        with self._lock:
            self._stop_unlocked(keep_launch=keep_launch, keep_aux=keep_aux, reason=reason, actor=actor)
            from fast_aggregation.cluster.pidregistry import stop_owned

            pid_report = stop_owned(self.data_dir, kill=kill_process_tree)
            after_free = self._remote_vram_free()
            freed = None
            if before_free is not None and after_free is not None:
                freed = max(0, int(after_free) - int(before_free))
            report = {
                "stopped_count": int(pid_report.get("stopped_count") or 0),
                "already_dead_count": int(pid_report.get("already_dead_count") or 0),
                "skipped_count": int(pid_report.get("skipped_count") or 0),
                "error_count": int(pid_report.get("error_count") or 0),
                "stopped": pid_report.get("stopped") or [],
                "already_dead": pid_report.get("already_dead") or [],
                "skipped": pid_report.get("skipped") or [],
                "errors": pid_report.get("errors") or [],
                "vram_freed_mb": freed,
                "detail": self._stop_report_text(pid_report, freed),
            }
            self._last_stop_report = report
            state = self.state()
            state["stop_report"] = report
            return state

    def _stop_report_text(self, pid_report: dict, freed_mb: int | None) -> str:
        parts = [
            f"Остановлено процессов: {int(pid_report.get('stopped_count') or 0)}",
            f"уже не работало: {int(pid_report.get('already_dead_count') or 0)}",
        ]
        if freed_mb is not None:
            parts.append(f"освобождено VRAM ≈ {freed_mb} МиБ")
        skipped = int(pid_report.get("skipped_count") or 0)
        errors = int(pid_report.get("error_count") or 0)
        if skipped:
            parts.append(f"пропущено чужих: {skipped}")
        if errors:
            parts.append(f"ошибок: {errors}")
        return "; ".join(parts)

    def _stop_unlocked(self, *, keep_launch: bool = False, keep_aux: bool = False, reason: str = "", actor: str = "") -> None:
        self._user_stop = True
        self.phase = "stopping"
        run = getattr(self, "_bench", None)
        if run is not None:
            run.cancel()
        self._stop_processes(force=True, keep_aux=keep_aux)
        if not keep_aux:
            self._stop_slots()
        self._reap_engine_leftovers(keep_aux=keep_aux)
        self._wait_vram_release()
        if keep_aux:
            self._keep_aux_roles()
        else:
            self._mark_roles_stopped()
        why = reason or ("перезапуск модели" if keep_launch else "остановка кластера")
        who = actor or "система"
        self._stop_reason = f"{who}: {why}"
        from fast_aggregation.cluster.v11 import append_audit

        append_audit(self.data_dir, "stop", why, who)
        self.phase = "idle"
        self.plan = None
        self._running_gpu_mb = 0.0
        self.error = self._stop_reason
        if not keep_launch:
            self._launch = None
            self._autostart = False
            self._llm_restore_error = None
            self._llm_restore_give_up = False
            self._restarts = 0
            self._save_persisted()

    def state(self, *, reveal_pair: bool = False) -> dict:
        engine = None
        if self.engine is not None:
            engine = {
                "running": self.engine.running(),
                "pid": self.engine.pid(),
                "port": self.engine_port,
                "args": list(self.engine.args),
                "log_tail": self.engine.tail(80),
            }
        plan = self.plan.to_dict() if self.plan else None
        return {
            "phase": self.phase,
            "supervisor": self.supervisor_mode(),
            "cluster": self.cluster_view(),
            "error": self.error,
            "stop_reason": getattr(self, "_stop_reason", "") or "",
            "role_banner": getattr(self, "_role_banner", "") or "",
            "deploy": self._public_deploy(),
            "active_model": self.active_model(),
            "failed_model": self.failed_model(),
            "replicas": self.replicas_view(),
            "participate": self.node is not None,
            "release": self.release,
            "engine_port": self.engine_port,
            "requirements": {"min_ctx": self._client_min_ctx()},
            "local_node_id": self.node.settings.node_id if self.node else None,
            "plan": plan,
            "nodes": self.listed_nodes(),
            "engine": engine,
            "pairing": self._pairing_view() if reveal_pair else None,
            "bench": self.bench_view(),
            "version": product_version(),
            "fastagg_version": full_version(),
            "ports": {**self.integration_view()["ports"], **self.ports_view()},
            "adapter": getattr(self, "adapter_name", ""),
            "adapter_ip": getattr(self, "public_host", ""),
            "role_job": getattr(self, "_role_job", None),
            "program_update": self.program_update_status(),
            "cluster_update": self.cluster_update_view(),
            "cluster_panel": self.cluster_panel(),
            "watchdog": self.watchdog_view(),
            "live": self.live_monitor_view(),
            "stop_report": getattr(self, "_last_stop_report", None),
            "sampling_presets": self.sampling_presets_view(),
            "rag_profiles": self.rag_profiles_view(),
            "crashes": self.crash_view(),
            "hardware_bench": getattr(self, "_hardware_bench", None) or {"status": "idle"},
            "bench_history": self.bench_history_view(),
            "copy_job": getattr(self, "_copy_job", None) or {"status": "idle"},
            "prepare": getattr(self, "_prepare_job", None),
            "metrics_count": len(getattr(self, "_metrics", []) or []),
            "slots": list(getattr(self, "_model_slots", []) or []),
            "mode_compare": getattr(self, "_mode_compare", None),
            "documents": self.documents_view(),
            "route_warnings": self._route_warnings(),
            "recovery": self.recovery_view(),
            "profile": self.profile_view(),
            "commit": self.source_commit(),
            "links": [
                {
                    "node_id": node.get("node_id"),
                    "name": node.get("name"),
                    "bandwidth_mbps": node.get("bandwidth_mbps"),
                    "rtt_ms": node.get("rtt_ms"),
                }
                for node in self.registry.public_nodes()
            ],
        }

    def set_limits(self, node_id: str, raw: dict) -> dict:
        tracked = self.registry.get(node_id)
        if tracked is None:
            raise FastAggError("Узел не найден")
        previous = tracked.limits.memory_cap_mb if tracked.limits else None
        limits = limits_from_dict(raw) or NodeLimits()
        self.registry.upsert_details(node_id, limits=limits, seen=False)
        self._save_limits()
        updated = self.registry.get(node_id)
        payload = updated.limits.to_dict() if updated and updated.limits else {}
        from fast_aggregation.cluster.vramquota import mb_to_gb

        payload["max_vram_gb"] = mb_to_gb(payload.get("memory_cap_mb"))
        restart_needed = bool(tracked.rpc_running) and previous != limits.memory_cap_mb
        payload["restart_needed"] = restart_needed
        payload["detail"] = (
            "Квота сохранена. Чтобы rpc-server применил --mem, перезапустите его кнопкой на карточке узла."
            if restart_needed
            else "Квота сохранена."
        )
        if updated is not None:
            quota = updated.to_public(time.time(), self.registry.ttl).get("vram_quota")
            if isinstance(quota, dict):
                payload["vram_quota"] = quota
        return payload

    def capacity_report(self, *, allow_cpu: bool, reserve_mb: int, ctx: int, cache: str = "f16") -> dict:
        try:
            plan = self.preview_plan(allow_cpu=allow_cpu, reserve_mb=reserve_mb)
            plan_dict = plan.to_dict()
            error = None
        except FastAggError as exc:
            plan = None
            plan_dict = None
            error = str(exc)
        capacity = summarize_capacity(plan, self.registry.cluster_nodes())
        from fast_aggregation.cluster.bench import annotate_speeds, load_history, mark_stale

        signature = self.cluster_signature()
        history = mark_stale(load_history(self.data_dir / "bench.json"), signature)
        kind = cache if cache in {"f16", "q8_0", "q4_0"} else "f16"
        recommendations = annotate_speeds(recommend(capacity, ctx=ctx, cache=kind), history, signature)
        return {
            "raw_vram_mib": capacity.raw_vram_mib,
            "raw_ram_mib": capacity.raw_ram_mib,
            "usable_mib": capacity.usable_mib,
            "node_count": capacity.node_count,
            "slowest_mbps": capacity.slowest_mbps,
            "compute_class": capacity.compute_class,
            "notes": list(capacity.notes),
            "cache": kind,
            "plan": plan_dict,
            "plan_error": error,
            "recommendations": recommendations,
            "local": self._local_fit_rows(ctx, allow_cpu, reserve_mb),
            "bench": self.bench_view(),
        }

    def model_folders(self) -> list[Path]:
        from fast_aggregation.cluster.modelfolders import candidate_dirs

        folders = list(getattr(self, "model_dirs", None) or [])
        if self.models_dir is not None:
            folders.append(self.models_dir)
        extras = [Path(item) for item in getattr(self, "extra_model_dirs", []) or []]
        unique: list[Path] = []
        for folder in candidate_dirs(self.data_dir, folders, extras):
            if folder not in unique:
                unique.append(folder)
        return unique

    def set_model_folders(self, paths: list[str], download: str = "") -> dict:
        from fast_aggregation.instance import read_state, write_state

        folders = []
        for raw in paths:
            text = str(raw).strip()
            if not text:
                continue
            folder = Path(text).expanduser()
            folder.mkdir(parents=True, exist_ok=True)
            folders.append(folder)
        if not folders:
            raise FastAggError("Укажите хотя бы одну папку моделей")
        target = Path(download).expanduser() if download else folders[0]
        if target not in folders:
            target.mkdir(parents=True, exist_ok=True)
            folders.append(target)
        self.model_dirs = folders
        self.models_dir = target
        state = read_state(self.data_dir)
        state["models_dirs"] = [str(folder) for folder in folders]
        state["models_dir"] = str(target)
        write_state(self.data_dir, state)
        return {"directories": state["models_dirs"], "download": str(target)}

    def _max_local_context(self, item: dict, ctx: int, reserve_mb: int) -> int:
        from fast_aggregation.cluster.netwatch import fitting_context
        from fast_aggregation.cluster.vramquota import effective_vram_mb

        weight = float(item.get("weight_mib") or 0)
        kv = float(item.get("kv_mib") or 0)
        usable = 0.0
        for node in self.registry.cluster_nodes():
            resources = node.resources
            if resources is None:
                continue
            node_free = 0.0
            for gpu in resources.gpus:
                if gpu.vram_free_mb:
                    node_free += float(gpu.vram_free_mb)
            usable += float(
                effective_vram_mb(
                    node_free,
                    local_cap_mb=getattr(node, "max_vram_mb", None),
                    coordinator_cap_mb=node.limits.memory_cap_mb if node.limits else None,
                )
            )
        usable = max(0.0, usable - float(reserve_mb or 0)) + float(self._running_gpu_credit() or 0)
        if weight <= 0 or usable <= 0:
            estimated = int(ctx) if item.get("fits") else 0
        else:
            estimated = fitting_context(weight, kv, int(ctx or 0), usable)
        from fast_aggregation.cluster.b74 import calibrate_context, load_history

        nodes = ",".join(sorted(node.node_id for node in self.registry.cluster_nodes()))
        adjusted, note = calibrate_context(
            estimated,
            load_history(self.data_dir),
            model=str(item.get("name") or item.get("path") or ""),
            cache=str(item.get("cache_type") or "f16"),
            nodes=nodes,
        )
        if note:
            item["ctx_note"] = note
        return adjusted

    def _local_fit_rows(self, ctx: int, allow_cpu: bool, reserve_mb: int) -> list[dict]:
        rows = []
        for item in self.list_local_models(ctx, allow_cpu, reserve_mb):
            rows.append(
                {
                    "label": item.get("name") or "GGUF",
                    "fits": bool(item.get("fits")),
                    "need_mib": item.get("need_mib"),
                    "max_context": self._max_local_context(item, ctx, reserve_mb),
                    "tokens_per_second": item.get("speed_tps"),
                    "local": True,
                    "size_mib": item.get("size_mib"),
                    "verdict": item.get("verdict") or "",
                    "think": item.get("think") or "",
                    "architecture": item.get("architecture") or "",
                }
            )
        return rows

    def _moe_flag(self, moe: bool | None, model_path: str | None) -> bool:
        """Галочка с сервера. Явный аргумент важнее, иначе профиль последнего запуска."""

        if moe is not None:
            return bool(moe)
        saved = getattr(self, "_persisted_llm", None) or {}
        launch = self._launch or {}
        if model_path and saved.get("model_path") == model_path and "moe" in saved:
            return bool(saved.get("moe"))
        if model_path and launch.get("model_path") == model_path and "moe" in launch:
            return bool(launch.get("moe"))
        if not model_path and "moe" in saved:
            return bool(saved.get("moe"))
        return False

    def profile_view(self) -> dict:
        saved = dict(getattr(self, "_profile", None) or getattr(self, "_persisted_llm", None) or self._launch or {})
        ctx = saved.get("ctx_size")
        return {
            "moe": bool(saved.get("moe")),
            "model_path": saved.get("model_path") or "",
            "ctx_size": int(ctx) if ctx else 4096,
            "cache_type": saved.get("cache_type") or "f16",
            "placement": saved.get("placement") or "auto",
            "draft_path": saved.get("draft_path") or "",
            "lora_path": saved.get("lora_path") or "",
            "lora_scale": saved.get("lora_scale") if saved.get("lora_scale") is not None else 1,
            "jinja": bool(saved.get("jinja")),
            "tune": bool(saved.get("tune")) if "tune" in saved else True,
            "allow_cpu": bool(saved.get("allow_cpu")),
            "disable_thinking": bool(saved.get("disable_thinking")),
            "think_mode": str(saved.get("think_mode") or ("выкл" if saved.get("disable_thinking") else "выкл")),
            "sampling_preset": saved.get("sampling_preset") or "client",
            "sampling": saved.get("sampling") if isinstance(saved.get("sampling"), dict) else {},
            "sampling_override": bool(saved.get("sampling_override")),
            "think_budget": int(saved.get("think_budget") or 0),
            "prompt_cache": bool(saved.get("prompt_cache")) if "prompt_cache" in saved else True,
            "vram_reserve_gb": float(saved.get("vram_reserve_gb") or 0),
            "idle_ttl_minutes": int(saved.get("idle_ttl_minutes") if "idle_ttl_minutes" in saved else (saved.get("idle_minutes") or 0) or 0),
            "loras": saved.get("loras") if isinstance(saved.get("loras"), list) else [],
            "nodes": [str(item) for item in (saved.get("nodes") or []) if item],
            "autostart": bool(getattr(self, "_autostart", True)),
        }

    def set_profile(self, fields: dict) -> dict:
        """Пишет поля формы на диск и не затирает последний успешный запуск."""

        current = dict(getattr(self, "_profile", None) or self.profile_view())
        allowed = {
            "model_path",
            "ctx_size",
            "cache_type",
            "placement",
            "moe",
            "draft_path",
            "lora_path",
            "lora_scale",
            "jinja",
            "tune",
            "allow_cpu",
            "disable_thinking",
            "think_mode",
            "sampling_preset",
            "sampling",
            "sampling_override",
            "think_budget",
            "prompt_cache",
            "vram_reserve_gb",
            "idle_ttl_minutes",
            "loras",
        }
        for key in allowed:
            if key in fields:
                current[key] = fields[key]
        if "ctx_size" in current and current["ctx_size"]:
            current["ctx_size"] = int(current["ctx_size"])
        if "moe" in current:
            current["moe"] = bool(current["moe"])
        if "disable_thinking" in current:
            current["disable_thinking"] = bool(current["disable_thinking"])
        self._profile = current
        self._save_persisted()
        return self.profile_view()

    def set_profile_moe(self, moe: bool) -> dict:
        return self.set_profile({"moe": bool(moe)})

    def suggest_autodeploy(self, model_path: str) -> dict:
        from fast_aggregation.cluster.autodeploy import suggest_deploy

        path = str(model_path or "").strip()
        if not path:
            raise FastAggError("Укажите путь к GGUF")
        vram = 0.0
        ram = 0.0
        max_vram_gb = None
        for node in self.registry.cluster_nodes():
            resources = node.resources
            if resources is None:
                continue
            ram += float(resources.ram_available_mb or 0)
            for gpu in resources.gpus:
                if gpu.vram_free_mb:
                    vram += float(gpu.vram_free_mb)
            limits = getattr(node, "limits", None)
            if limits is not None and getattr(limits, "max_vram_gb", None):
                max_vram_gb = float(limits.max_vram_gb)
        local = getattr(self, "node", None)
        if local is not None and local.resources is not None and not vram:
            for gpu in local.resources.gpus:
                if gpu.vram_free_mb:
                    vram += float(gpu.vram_free_mb)
            ram = ram or float(local.resources.ram_available_mb or 0)
        return suggest_deploy(
            path,
            available_vram_mb=vram,
            max_vram_gb=max_vram_gb,
            ram_available_mb=ram,
        )

    def autodeploy_model(self, model_path: str) -> dict:
        """Кнопка «Развернуть автоматически»: подбор режима + запуск."""

        path = str(model_path or "").strip()
        if not path:
            raise FastAggError("Укажите путь к GGUF")
        if self.phase == "running":
            active = self.active_model() or {}
            if active.get("path") and active.get("path") != path:
                self.stop_cluster(keep_launch=False, keep_aux=True, reason="авторазвёртывание", actor="пользователь")
                self._wait_engine_release()
            elif active.get("path") == path and active.get("running"):
                suggestion = self.suggest_autodeploy(path)
                state = self.state()
                state["autodeploy"] = suggestion
                return state
        suggestion = self.suggest_autodeploy(path)
        profile_fields = {
            "model_path": path,
            "ctx_size": int(suggestion["ctx_size"]),
            "cache_type": suggestion["cache_type"],
            "placement": suggestion["placement"],
            "allow_cpu": bool(suggestion["allow_cpu"]),
        }
        if suggestion.get("sampling_preset") and suggestion["sampling_preset"] != "client":
            profile_fields["sampling_preset"] = suggestion["sampling_preset"]
            profile_fields["sampling"] = dict(suggestion.get("sampling") or {})
        self.set_profile(profile_fields)
        state = self.start_cluster(
            model_path=path,
            hf_repo=None,
            ctx_size=int(suggestion["ctx_size"]),
            parallel=1,
            allow_cpu=bool(suggestion["allow_cpu"]),
            reserve_mb=512,
            cache_type=str(suggestion["cache_type"]),
            placement=str(suggestion["placement"]),
            use_rpc=bool(suggestion["use_rpc"]),
            gpu_layers=str(suggestion.get("gpu_layers") or "all"),
            flash_attn=suggestion.get("flash_attn"),
        )
        state["autodeploy"] = suggestion
        return state

    def live_monitor_view(self) -> dict:
        from fast_aggregation.cluster.livemonitor import get_monitor, vram_by_role

        queue = {}
        try:
            queue = self.generation_queue().snapshot()
        except Exception:
            queue = {}
        return get_monitor(self).snapshot(vram=vram_by_role(self), queue=queue)

    def sampling_presets_view(self) -> dict:
        from fast_aggregation.cluster.sampling import list_presets, load_custom_presets

        return {
            "builtin": list_presets(None),
            "custom": load_custom_presets(self.data_dir),
            "all": list_presets(self.data_dir),
        }

    def save_sampling_preset(self, name: str, values: dict) -> dict:
        from fast_aggregation.cluster.sampling import save_custom_preset

        custom = save_custom_preset(self.data_dir, name, values or {})
        return {"custom": custom, "all": self.sampling_presets_view()["all"]}

    def delete_sampling_preset(self, name: str) -> dict:
        from fast_aggregation.cluster.sampling import delete_custom_preset

        custom = delete_custom_preset(self.data_dir, name)
        return {"custom": custom, "all": self.sampling_presets_view()["all"]}

    def rag_profiles_view(self) -> dict:
        from fast_aggregation.cluster.rag_profile import load_profiles

        return {"profiles": load_profiles(self.data_dir)}

    def save_rag_profile(self, name: str, profile: dict) -> dict:
        from fast_aggregation.cluster.rag_profile import save_profile

        saved = save_profile(self.data_dir, name, profile or {})
        return {"name": name, "profile": saved, "profiles": self.rag_profiles_view()["profiles"]}

    def delete_rag_profile(self, name: str) -> dict:
        from fast_aggregation.cluster.rag_profile import delete_profile

        profiles = delete_profile(self.data_dir, name)
        return {"profiles": profiles}

    def apply_rag_profile(self, name: str, *, start: bool = True) -> dict:
        from fast_aggregation.cluster.rag_profile import apply_profile

        return apply_profile(self, name, start=start)

    def install_linux_service(self, payload: dict | None = None) -> dict:
        from fast_aggregation.cluster.linux_service import write_user_service

        body = payload if isinstance(payload, dict) else {}
        return write_user_service(
            self.data_dir,
            bind=str(body.get("bind") or "127.0.0.1"),
            ui_port=int(body["ui_port"]) if body.get("ui_port") else int(getattr(self, "public_port", 0) or 18090),
            api_port=int(body["api_port"]) if body.get("api_port") else int(getattr(self, "api_port", 0) or 11435),
            llm_port=int(body["llm_port"]) if body.get("llm_port") else int(self.engine_port or 18080),
            rpc_port=int(body["rpc_port"]) if body.get("rpc_port") else int(getattr(self, "rpc_port", 0) or 50052),
            llama_bin_dir=str(body.get("llama_bin_dir") or getattr(self, "llama_bin_dir", "") or "") or None,
            max_vram_gb=float(body["max_vram_gb"]) if body.get("max_vram_gb") else None,
        )

    def _project_fit(
        self,
        model_path: str | None,
        *,
        ctx_size: int | None,
        parallel: int,
        allow_cpu: bool,
        reserve_mb: int,
        placement: str,
        moe_on: bool,
        cache: str | None = None,
    ) -> None:
        """Проверка до остановки. Падающий перезапуск не гасит уже запущенную модель."""

        cache_name = cache or str((self._launch or {}).get("cache_type") or "f16")
        raw = estimate_need(model_path, ctx_size=ctx_size, parallel=parallel, cache=cache_name)
        plan = self.preview_plan(
            allow_cpu=allow_cpu,
            reserve_mb=reserve_mb,
            need_mb=raw.total_mb if raw else None,
        )
        mode = (placement or "auto").strip().lower()
        need, expert = self._shape_plan(model_path, raw, plan, mode, moe_on)
        if expert.get("error"):
            raise PlacementError(str(expert["error"]))
        credit = self._running_gpu_credit() if self.phase == "running" else 0.0
        assert_fits(plan, need, credit_mb=credit)

    def _filter_launch_argv(self, binary: Path, argv: list[str]) -> list[str]:
        from fast_aggregation.runtime.commands import filter_argv_by_help

        help_text = getattr(self, "_llama_help", None)
        if help_text is None:
            try:
                import subprocess

                proc = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=8)
                help_text = (proc.stdout or "") + (proc.stderr or "")
            except (OSError, subprocess.SubprocessError):
                help_text = ""
            self._llama_help = help_text
        if not help_text:
            return argv
        filtered = filter_argv_by_help(argv, help_text)
        if filtered != argv:
            log.info("Убраны флаги, которых нет в llama-server --help")
        cache = ""
        if "--cache-type-k" in filtered:
            cache = filtered[filtered.index("--cache-type-k") + 1]
        if cache in {"q8_0", "q4_0"} and "--flash-attn" not in filtered:
            self._kv_note = "Эта сборка llama-server не умеет flash-attn, KV оставлен f16."
            cleaned = []
            skip = 0
            for index, token in enumerate(filtered):
                if skip:
                    skip -= 1
                    continue
                if token in {"--cache-type-k", "--cache-type-v"}:
                    skip = 1
                    continue
                cleaned.append(token)
            cleaned.extend(["--cache-type-k", "f16", "--cache-type-v", "f16"])
            return cleaned
        return filtered

    def _coordinator_ram_mb(self) -> int:
        node = self.node
        resources = getattr(node, "resources", None) if node is not None else None
        if resources is None:
            return 0
        return int(getattr(resources, "ram_available_mb", 0) or 0)

    def _running_gpu_credit(self) -> float:
        """Сколько VRAM вернётся, если остановить текущую модель. Строки считаются так, будто она уже остановлена."""

        if self.phase != "running":
            return 0.0
        saved = float(getattr(self, "_running_gpu_mb", 0) or 0)
        if saved > 0:
            return saved
        active = (self.active_model() or {}).get("path") or ""
        if not active:
            return 0.0
        try:
            return Path(active).stat().st_size / (1024 * 1024)
        except OSError:
            return 0.0

    def _credit_devices(self, devices: list[dict]) -> None:
        credit = self._running_gpu_credit()
        if credit <= 0 or not devices:
            return
        plan = self.plan
        weights: dict[str, float] = {}
        if plan is not None:
            for device in plan.devices:
                weights[device.node_id] = weights.get(device.node_id, 0.0) + max(float(device.weight or device.memory_mb or 0), 1.0)
        total = sum(weights.values())
        if total <= 0:
            richest = max(devices, key=lambda item: float(item["memory_mb"]))
            richest["memory_mb"] = float(richest["memory_mb"]) + credit
            return
        seen: set[str] = set()
        for item in devices:
            node_id = str(item.get("node_id") or "")
            if node_id in seen or node_id not in weights:
                continue
            seen.add(node_id)
            item["memory_mb"] = float(item["memory_mb"]) + credit * (weights[node_id] / total)
        if not seen:
            richest = max(devices, key=lambda item: float(item["memory_mb"]))
            richest["memory_mb"] = float(richest["memory_mb"]) + credit

    def _foreign_vram_credit(self, path: str | None) -> float:
        """Чужая модель не должна красить остальные строки: возвращаем её вес в ёмкость."""

        if self.phase != "running":
            return 0.0
        active = (self.active_model() or {}).get("path") or ""
        if not active or active == path:
            return 0.0
        try:
            return Path(active).stat().st_size / (1024 * 1024)
        except OSError:
            return 0.0

    def _shape_plan(self, path: str | None, need, plan, placement: str, enabled: bool):
        """Одна машина, иначе сумма узлов, и только потом остаток экспертов в ОЗУ."""

        from fast_aggregation.cluster.fit import ModelNeed, choose_fit_plan, read_expert_layers, read_gguf_metadata

        devices = []
        pool = [device for device in (plan.devices if plan is not None else []) if device.kind != "cpu"]
        if not pool and plan is not None:
            pool = list(plan.devices)
        for device in pool:
            devices.append(
                {"node_id": device.node_id, "name": device.node_name, "memory_mb": float(device.memory_mb)}
            )
        layers: dict[int, float] = {}
        if enabled and path:
            try:
                meta = read_gguf_metadata(Path(path))
                if int(meta.get("expert_count") or 0) > 0:
                    layers = read_expert_layers(Path(path))
            except (OSError, ValueError):
                layers = {}
        self._credit_devices(devices)
        decision = choose_fit_plan(
            devices,
            weight_mb=float(need.weight_mb) if need is not None else 0.0,
            kv_mb=float(need.kv_mb) if need is not None else 0.0,
            layers=layers,
            ram_free_mb=float(self._coordinator_ram_mb()),
            mode=placement or "auto",
            moe=bool(enabled) and bool(layers),
        )
        chosen = {item for item in decision.get("node_ids") or [] if item}
        if chosen and plan is not None:
            kept = [device for device in plan.devices if device.node_id in chosen]
            if kept:
                total = sum(device.weight for device in kept) or 1.0
                for device in kept:
                    device.share = device.weight / total
                plan.devices = kept
        note = str(decision.get("note") or "")
        if note and plan is not None and note not in plan.warnings:
            plan.warnings.append(note)
        if need is not None and decision.get("active") and decision.get("fits"):
            vram = float(decision.get("vram_need") or need.total_mb)
            need = ModelNeed(
                weight_mb=max(0.0, vram - float(need.kv_mb)),
                kv_mb=float(need.kv_mb),
                total_mb=vram,
                note=need.note,
            )
        return need, decision

    def _note_server_pid(self, process) -> None:
        from fast_aggregation.runtime.processes import remember_server_pid

        pid = process.pid() if process is not None and hasattr(process, "pid") else None
        if not pid:
            return
        try:
            remember_server_pid(self.data_dir, int(pid))
            from fast_aggregation.cluster.pidregistry import register_process

            register_process(
                self.data_dir,
                pid=int(pid),
                role=str(getattr(self, "_registering_role", None) or "llm"),
                port=int(getattr(self, "engine_port", 0) or 0) or None,
                cmdline=list(getattr(self.engine, "args", []) or []),
                exe=str((getattr(self.engine, "args", None) or [""])[0] if getattr(self, "engine", None) else ""),
            )
        except (OSError, TypeError, ValueError):
            log.debug("pid сервера не записан")

    def _release_own_servers(self) -> None:
        """Гасит наш прошлый llama-server и rpc-server и ждёт, пока nvidia-smi отдаст память."""

        if not self._own_inference_running():
            return
        before = self._local_nvidia_free()
        try:
            self._stop_processes(keep_aux=True)
        except Exception:
            log.exception("Не удалось остановить свои процессы перед новым планом")
        node = self.node
        if node is None or before is None:
            return
        for _ in range(16):
            try:
                node.refresh_resources()
                self.publish_local()
            except Exception:
                return
            now = self._local_nvidia_free()
            if now is None or now >= before + 512:
                return
            time.sleep(0.5)

    def _own_inference_running(self) -> bool:
        engine = self.engine
        if engine is not None and engine.running():
            return True
        node = self.node
        proc = getattr(node, "_process", None) if node is not None else None
        running = getattr(proc, "running", None)
        if callable(running) and running():
            return True
        return bool(getattr(self, "_started_remote", None)) or bool(getattr(self, "_started_aux", None))

    def _local_nvidia_free(self) -> int | None:
        node = self.node
        resources = getattr(node, "resources", None) if node is not None else None
        if resources is None:
            return None
        total = 0
        seen = False
        for gpu in getattr(resources, "gpus", []) or []:
            if getattr(gpu, "vendor", "") != "nvidia":
                continue
            free = getattr(gpu, "vram_free_mb", None)
            if free is None:
                continue
            seen = True
            total += int(free)
        return total if seen else None

    def _refresh_known_nodes(self) -> None:
        fetch = getattr(self.client, "fetch", None)
        if not callable(fetch):
            return
        local_id = self.node.settings.node_id if self.node is not None else ""
        for node in self.registry.cluster_nodes():
            if local_id and node.node_id == local_id:
                continue
            if not node.host or not node.http_port:
                continue
            try:
                payload = fetch(node.host, node.http_port)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            body = dict(payload)
            body.setdefault("advertise_host", node.host)
            body.setdefault("http_port", node.http_port)
            try:
                self.apply_payload(body, manual=bool(getattr(node, "manual", False)))
            except Exception:
                log.debug("Узел %s не обновился перед планом", node.name)

    def shutdown_coordinator(self) -> dict:
        with self._lock:
            self._stop_unlocked(keep_launch=False)
        hook = getattr(self, "request_exit", None)
        if callable(hook):
            threading.Thread(target=hook, name="fa-exit", daemon=True).start()
        return {"ok": True, "exiting": True}

    def _fit_experts(self, path: str | None, need, plan, *, enabled: bool) -> tuple:
        from fast_aggregation.cluster.fit import apply_moe_fit

        have = sum(float(device.memory_mb) for device in plan.devices) if plan is not None else 0.0
        have += self._foreign_vram_credit(path)
        return apply_moe_fit(
            path,
            need,
            enabled=enabled,
            have_vram_mb=have,
            ram_free_mb=float(self._coordinator_ram_mb()),
        )

    def list_local_models(self, ctx: int, allow_cpu: bool, reserve_mb: int, moe: bool = False, place: str = "auto", cache: str = "f16") -> list[dict]:
        folders = [folder for folder in self.model_folders() if folder.is_dir()]
        if not folders:
            return []
        from fast_aggregation.cluster.fit import ModelNeed, assert_fits
        from fast_aggregation.models_pull import group_local_gguf

        rows = []
        files = []
        for folder in folders:
            files.extend(
                path
                for path in folder.rglob("*.gguf")
                if path.is_file() and not path.name.endswith(".partial") and not path.name.endswith(".part") and not path.name.endswith(".bad") and not path.name.endswith(".lora")
            )
        from fast_aggregation.cluster.lora import is_lora_file

        files = [path for path in self._dedupe_model_files(files) if not is_lora_file(path)]
        files.sort()
        for parts in group_local_gguf(files):
            primary = parts[0]
            try:
                row = self.describe_model(str(primary), ctx=ctx, allow_cpu=allow_cpu, reserve_mb=reserve_mb, moe=moe, place=place, cache=cache)
            except (MemoryError, OSError, ValueError) as exc:
                log.error("Файл модели не разобран: %s: %s", primary, exc)
                rows.append(_unreadable_model(primary, exc))
                continue
            total = sum(path.stat().st_size for path in parts)
            row["parts"] = [path.name for path in parts]
            row["size_mib"] = round(total / (1024 * 1024), 1)
            if len(parts) > 1 and row.get("kv_mib") is not None:
                weight_mb = total / (1024 * 1024)
                kv_mb = float(row["kv_mib"] or 0)
                need = ModelNeed(weight_mb, kv_mb, weight_mb + kv_mb, row.get("note") or "")
                try:
                    plan = self.preview_plan(allow_cpu=allow_cpu, reserve_mb=reserve_mb, need_mb=need.total_mb)
                    need, expert = self._shape_plan(str(primary), need, plan, place or "auto", moe)
                    if expert.get("error"):
                        raise FastAggError(str(expert["error"]))
                    row["note"] = expert.get("fit_text") or assert_fits(plan, need)
                    row["fit_text"] = expert.get("fit_text") or ""
                    row["fits"] = True
                    row["error"] = None
                    row["plan"] = plan.to_dict()
                except FastAggError as exc:
                    row["fits"] = False
                    row["error"] = str(exc)
                    row["fit_text"] = ""
                row["weight_mib"] = round(weight_mb, 1)
                row["need_mib"] = round(need.total_mb, 1)
            rows.append(row)
        return rows

    def describe_model(self, path: str, *, ctx: int, allow_cpu: bool, reserve_mb: int, moe: bool = False, place: str = "auto", cache: str = "f16") -> dict:
        file = Path(path)
        try:
            need = estimate_need(str(file), ctx_size=ctx, parallel=1, cache=cache or "f16") if file.is_file() else None
        except (MemoryError, OSError, ValueError) as exc:
            log.error("Файл модели не разобран: %s: %s", file, exc)
            return _unreadable_model(file, exc)
        from fast_aggregation.cluster.roles import cpu_aux_filename

        breakdown = self._memory_breakdown(reserve_mb, ram=cpu_aux_filename(file.name))
        transfer = ""
        try:
            if cpu_aux_filename(file.name):
                plan = self._ram_plan()
            else:
                plan = self.preview_plan(
                    allow_cpu=allow_cpu,
                    reserve_mb=reserve_mb,
                    need_mb=need.total_mb if need else None,
                )
            need, expert = self._shape_plan(str(file), need, plan, place or "auto", moe)
            if expert.get("error"):
                raise FastAggError(str(expert["error"]))
            credit = self._running_gpu_credit()
            note = expert.get("fit_text") or assert_fits(plan, need, credit_mb=credit, breakdown=breakdown)
            mode_note = str(expert.get("note") or "")
            if mode_note and mode_note not in (note or ""):
                note = ((note + " ") if note else "") + mode_note
            if credit and note:
                note = f"{note} Свободно без учёта запущенной модели."
            if need is not None and plan.devices:
                transfer = self._transfer_note(plan, need.weight_mb)
                if transfer:
                    note = ((note + " ") if note else "") + transfer
                    plan.warnings.append(transfer)
            fits = True
            error = None
            placement = plan.to_dict()
            fit_text = str(expert.get("fit_text") or "")
            placement_note = str(expert.get("note") or "")
        except FastAggError as exc:
            fits = False
            error = str(exc) if breakdown in str(exc) else f"{exc} {breakdown}".strip()
            note = None
            placement = None
            fit_text = ""
            placement_note = ""
        return {
            "path": str(file),
            "name": file.name,
            "size_mib": round(file.stat().st_size / (1024 * 1024), 1) if file.is_file() else None,
            "need_mib": round(need.total_mb, 1) if need else None,
            "weight_mib": round(need.weight_mb, 1) if need else None,
            "kv_mib": round(need.kv_mb, 1) if need else None,
            "note": note,
            "transfer": transfer if need is not None else "",
            "fits": fits,
            "running": bool(self.phase == "running" and (self.active_model() or {}).get("path") == str(file)),
            "fit_text": fit_text,
            "placement_note": placement_note,
            "error": error,
            "plan": placement,
            "folder": str(file.parent),
            "aux": _aux_gguf_name(file.name),
            **self._model_analysis(file, need, fits, cache or "f16", ctx),
        }

    def _model_analysis(self, file: Path, need, fits: bool, cache: str, ctx: int) -> dict:
        from fast_aggregation.cluster.advisor import estimate_speed, verdict
        from fast_aggregation.cluster.ggufmeta import read_profile

        profile = read_profile(file)
        free = 0.0
        if self.plan is not None:
            free = float(sum(device.memory_mb for device in self.plan.devices))
        need_mb = float(need.total_mb) if need is not None else 0.0
        tight = bool(fits and free and (free - need_mb) < max(512.0, free * 0.08))
        measured = None
        bench = self.bench_view() if hasattr(self, "bench_view") else {}
        latest = bench.get("latest") if isinstance(bench, dict) else None
        if isinstance(latest, dict) and latest.get("generation_tps"):
            measured = float(latest.get("generation_tps") or 0)
        return {
            "architecture": profile.get("architecture"),
            "kind": profile.get("kind"),
            "expert_count": profile.get("expert_count"),
            "expert_used_count": profile.get("expert_used_count"),
            "head_count_kv": profile.get("head_count_kv"),
            "native_ctx": profile.get("context_length"),
            "think": profile.get("think"),
            "verdict": verdict(fits_gpu=bool(fits), tight=tight, cpu=not fits, profile="chat", ctx=ctx),
            "speed_tps": estimate_speed(float(need.weight_mb) if need is not None else 0, measured),
            "cache_type": cache,
        }

    def _dedupe_model_files(self, files: list[Path]) -> list[Path]:
        """Один файл — одна строка. Одинаковое имя из двух папок оставляет models_dir."""

        preferred = None
        if self.models_dir is not None:
            try:
                preferred = self.models_dir.resolve()
            except OSError:
                preferred = self.models_dir
        by_path: dict[str, Path] = {}
        for path in files:
            try:
                key = str(path.resolve())
            except OSError:
                key = str(path)
            by_path.setdefault(key, path)
        by_name: dict[str, Path] = {}
        for path in by_path.values():
            name = path.name.lower()
            current = by_name.get(name)
            if current is None or _model_preference(path, preferred) < _model_preference(current, preferred):
                by_name[name] = path
        return list(by_name.values())

    def _memory_breakdown(self, reserve_mb: int, *, ram: bool = False) -> str:
        from fast_aggregation.cluster.fit import fit_breakdown
        from fast_aggregation.cluster.roles import role_is_starting, role_on_cpu

        nvidia_free = 0
        ram_free = 0
        roles = getattr(self, "_roles", {}) or {}
        for node in self.registry.cluster_nodes():
            resources = node.resources
            if resources is None:
                continue
            ram_free += int(resources.ram_available_mb or 0)
            for gpu in resources.gpus:
                if gpu.vendor == "nvidia" and gpu.source == "nvidia-smi" and gpu.vram_free_mb:
                    nvidia_free += int(gpu.vram_free_mb)
        if ram:
            holds = [
                (f"{spec.get('role')} запускается на CPU", int(spec.get("need_mb") or 0))
                for spec in roles.values()
                if role_on_cpu(spec) and role_is_starting(spec)
            ]
            take = sum(amount for _name, amount in holds)
            usable = max(0, ram_free - take)
            return fit_breakdown(
                nvidia_free_mb=ram_free,
                reserve_mb=0,
                holds=holds,
                usable_mb=usable,
                source="ОЗУ",
            )
        holds = [
            (f"{spec.get('role')} запускается на GPU", int(spec.get("need_mb") or 0))
            for spec in roles.values()
            if not role_on_cpu(spec) and role_is_starting(spec)
        ]
        usable = max(0, nvidia_free - max(0, reserve_mb) - sum(amount for _name, amount in holds))
        return fit_breakdown(
            nvidia_free_mb=nvidia_free,
            reserve_mb=max(0, reserve_mb),
            holds=holds,
            usable_mb=usable,
        )

    def _ram_plan(self):
        from fast_aggregation.cluster.roles import reserve_ram_mb
        from fast_aggregation.models import PlannedDevice, PlacementPlan

        reserved = reserve_ram_mb(getattr(self, "_roles", {}) or {})
        devices = []
        for node in self.registry.cluster_nodes():
            if node.resources is None or not node.online:
                continue
            memory = max(0, int(node.resources.ram_available_mb or 0) - int(reserved.get(node.node_id, 0)))
            devices.append(
                PlannedDevice(
                    node_id=node.node_id,
                    node_name=node.name,
                    host=node.host,
                    rpc_port=node.rpc_port,
                    http_port=node.http_port,
                    device_index=0,
                    backend="cpu",
                    name="ОЗУ",
                    kind="cpu",
                    memory_mb=memory,
                    share=1.0,
                )
            )
        return PlacementPlan(devices)

    def engine_snapshot(self) -> dict:
        layers = self.plan.to_dict()["devices"] if self.plan else []
        if self.phase != "running":
            return {"running": False, "slots": [], "layers": layers}
        try:
            response = httpx.get(f"http://127.0.0.1:{self.engine_port}/slots", timeout=1.5)
            slots = response.json() if response.status_code == 200 else []
        except (httpx.HTTPError, ValueError):
            slots = []
        return {"running": True, "slots": slots if isinstance(slots, list) else [], "layers": layers}

    def _save_limits(self) -> None:
        import json

        payload = {}
        for node in self.registry.public_nodes():
            if node.get("limits"):
                payload[node["node_id"]] = node["limits"]
        path = self.data_dir / "node-limits.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_limits(self) -> None:
        import json

        path = self.data_dir / "node-limits.json"
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        for node_id, raw in payload.items():
            if isinstance(raw, dict) and self.registry.get(str(node_id)):
                limits = limits_from_dict(raw)
                if limits:
                    self.registry.upsert_details(str(node_id), limits=limits, seen=False)

    def _pairing_view(self) -> dict | None:
        return self.pairing_card()

    def _assign_side_roles(self, keep: str) -> None:
        roles = getattr(self, "_roles", {}) or {}
        for role in ("embedding", "rerank"):
            current = roles.get(role) or {}
            if current.get("model_path") and current.get("node_id"):
                continue
            try:
                spec = self.assign_role(role)
            except FastAggError:
                continue
            if spec.get("node_id") == keep:
                continue

    def _set_deploy(self, stage: str, label: str, percent, detail: str = "", nodes: list | None = None) -> None:
        current = dict(getattr(self, "deploy", {}) or {})
        current.update(
            {
                "stage": stage,
                "label": label,
                "detail": detail,
                "percent": percent,
                "nodes": list(current.get("nodes") or []) if nodes is None else nodes,
            }
        )
        self.deploy = current

    def _public_deploy(self) -> dict:
        deploy = dict(self.deploy)
        stage = str(deploy.get("stage") or "")
        if self.phase == "running" and stage not in {"ready", "idle", ""}:
            deploy["detail"] = "из кэша" if stage == "load" else ""
            deploy["stage"] = "ready"
            deploy["label"] = "Готово"
            deploy["percent"] = 100
            deploy["nodes"] = []
        return deploy

    def deploy_view(self) -> dict:
        return {
            "phase": self.phase,
            "error": self.error,
            "deploy": self._public_deploy(),
            "active_model": self.active_model(),
            "failed_model": self.failed_model(),
        }

    def replicas_view(self) -> list[dict]:
        from fast_aggregation.cluster.replicas import replica_public

        return [replica_public(item) for item in getattr(self, "_replicas", []) or []]

    def uses_replicas(self) -> bool:
        return bool(getattr(self, "_replicas", None)) and (self._launch or {}).get("placement") == "replica"

    def acquire_replica(self) -> dict | None:
        from fast_aggregation.cluster.replicas import pick_replica

        online = {node.node_id for node in self.registry.cluster_nodes() if node.online}
        if self.node is not None:
            online.add(self.node.settings.node_id)
        picked = pick_replica(getattr(self, "_replicas", []) or [], online)
        if picked is None:
            return None
        picked["inflight"] = int(picked.get("inflight") or 0) + 1
        return picked

    def _sync_replica_link(self, node_id: str, online: bool) -> None:
        from fast_aggregation.cluster.replicas import note_replica_link

        note_replica_link(getattr(self, "_replicas", []) or [], node_id, online)

    def release_replica(self, node_id: str) -> None:
        for item in getattr(self, "_replicas", []) or []:
            if item.get("node_id") == node_id:
                item["inflight"] = max(0, int(item.get("inflight") or 0) - 1)

    def fail_replica(self, node_id: str, message: str) -> None:
        for item in getattr(self, "_replicas", []) or []:
            if item.get("node_id") == node_id and item.get("state") == "available":
                item["state"] = "unavailable"
                item["error"] = message or "недоступен"
                item["inflight"] = max(0, int(item.get("inflight") or 0) - 1)

    def _activate_replicas(self, model_path: str, need, ctx_size: int) -> None:
        from fast_aggregation.cluster.replicas import file_sha256, should_copy

        path = Path(model_path)
        size = path.stat().st_size
        digest = file_sha256(path)
        need_mb = need.total_mb if need is not None else 0
        chosen = []
        for node in self.registry.cluster_nodes():
            if not node.online:
                continue
            free = _node_free_mb(node)
            if need_mb and free < need_mb:
                continue
            chosen.append(node)
        if not chosen:
            raise PlacementError("Модель не помещается ни на один узел целиком. Выберите «Разделить между узлами».")
        self._replicas = []
        for index, node in enumerate(chosen):
            port = self.engine_port if self.node is not None and node.node_id == self.node.settings.node_id else 18110 + index
            item = {
                "node_id": node.node_id,
                "name": node.name,
                "host": "127.0.0.1" if self.node is not None and node.node_id == self.node.settings.node_id else node.host,
                "port": port,
                "state": "copying",
                "error": None,
                "model": path.name,
                "model_path": str(path),
                "inflight": 0,
                "copied": False,
                "bytes_done": 0,
                "bytes_total": size,
                "sha256": digest,
            }
            self._replicas.append(item)
            self._set_deploy("copy", f"Копия модели на {node.name}", 0)
            remote_path = self._place_replica_file(node, path, size, digest, item)
            item["model_path"] = remote_path
            item["copied"] = True
            item["bytes_done"] = size
            self._start_one_replica(node, remote_path, port)
            item["state"] = "available"
            item["error"] = None
        self._set_deploy("ready", "Реплики готовы", 100, nodes=[
            {"node_id": item["node_id"], "name": item["name"], "status": item["state"]} for item in self._replicas
        ])

    def _place_replica_file(self, node, path: Path, size: int, digest: str, item: dict) -> str:
        from fast_aggregation.cluster.replicas import should_copy

        if self.node is not None and node.node_id == self.node.settings.node_id:
            item["bytes_done"] = size
            return str(path)
        payload = {"name": path.name, "size": size, "sha256": digest}
        status = self.client.model_status(node.host, node.http_port, payload)
        if not should_copy(size, digest, status.get("size"), status.get("sha256")) or status.get("present"):
            item["bytes_done"] = size
            self._set_deploy("copy", f"Файл уже есть на {node.name}", 100)
            return str(status.get("path") or path.name)

        def on_progress(done: int, total: int) -> None:
            item["bytes_done"] = done
            item["bytes_total"] = total
            percent = int(100 * done / total) if total else 0
            self._set_deploy("copy", f"Копирование на {node.name}", percent)

        saved = self.client.upload_model(node.host, node.http_port, path, digest, on_progress)
        return str(saved.get("path") or path.name)

    def _start_one_replica(self, node, model_path: str, port: int) -> None:
        starter = getattr(self, "replica_starter", None)
        if starter is not None:
            starter(node.node_id, node.host, port, model_path)
            return
        if self.node is not None and node.node_id == self.node.settings.node_id:
            self.node.start_replica(model_path, port)
            return
        self.client.start_replica(node.host, node.http_port, {"model_path": model_path, "port": port})

    def _rpc_mem_for_node(self, node_id: str, device_memory_mb: int | None = None) -> int | None:
        from fast_aggregation.cluster.vramquota import rpc_mem_mb

        tracked = self.registry.get(node_id)
        if tracked is None:
            return None
        free = 0
        if tracked.resources is not None:
            for gpu in tracked.resources.gpus:
                free += int(gpu.vram_free_mb if gpu.vram_free_mb is not None else (gpu.vram_total_mb or 0))
        if device_memory_mb is not None and device_memory_mb > 0:
            free = min(free or device_memory_mb, int(device_memory_mb))
        return rpc_mem_mb(
            free,
            local_cap_mb=tracked.max_vram_mb,
            coordinator_cap_mb=tracked.limits.memory_cap_mb if tracked.limits else None,
        )

    def _start_workers(self, plan: PlacementPlan) -> None:
        launched: set[str] = set()
        nodes = []
        total = len({device.node_id for device in plan.devices}) or 1
        for device in plan.devices:
            if device.node_id in launched:
                continue
            launched.add(device.node_id)
            nodes.append({"node_id": device.node_id, "name": device.node_name, "status": "starting"})
            self._set_deploy("rpc", "Запуск RPC на узлах", int(100 * (len(nodes) - 1) / total), nodes=nodes)
            mem_mb = self._rpc_mem_for_node(device.node_id, device.memory_mb)
            if self.node is not None and device.node_id == self.node.settings.node_id:
                result = self.node.start_rpc(self.release, device.backend, mem_mb=mem_mb)
                warning = ""
                if isinstance(result, dict):
                    warning = str(result.get("mem_warning") or "")
                if warning:
                    self._rpc_mem_warnings = dict(getattr(self, "_rpc_mem_warnings", {}) or {})
                    self._rpc_mem_warnings[device.node_id] = warning
                nodes[-1]["status"] = "up"
                self._set_deploy("rpc", "Запуск RPC на узлах", int(100 * len(nodes) / total), nodes=nodes)
                self.publish_local()
                continue
            tracked = self.registry.get(device.node_id)
            if tracked is None or not tracked.host or not tracked.http_port:
                raise FastAggError(f"Узел {device.node_name} не имеет HTTP-адреса")
            self._started_remote.append((tracked.host, tracked.http_port, device.node_id))
            payload = {"release": self.release, "backend": device.backend, "cache": True}
            if mem_mb is not None:
                payload["mem_mb"] = mem_mb
            result = self.client.start_rpc(
                tracked.host,
                tracked.http_port,
                payload,
            )
            warning = ""
            if isinstance(result, dict):
                warning = str(result.get("mem_warning") or "")
            if warning:
                self._rpc_mem_warnings = dict(getattr(self, "_rpc_mem_warnings", {}) or {})
                self._rpc_mem_warnings[device.node_id] = warning
            nodes[-1]["status"] = "up"
            self._set_deploy("rpc", "Запуск RPC на узлах", int(100 * len(nodes) / total), nodes=nodes)
            self.registry.upsert_details(
                device.node_id,
                rpc_running=True,
                rpc_backend=device.backend,
                rpc_error="",
                seen=False,
            )

    def _ensure_engine_binary(self) -> Path:
        bin_dir = getattr(self, "llama_bin_dir", None) or ""
        if not bin_dir:
            import os

            bin_dir = (os.environ.get("FASTAGG_LLAMA_BIN_DIR") or "").strip()
        if bin_dir:
            from fast_aggregation.runtime.llamabin import resolve_and_probe

            return resolve_and_probe(bin_dir, role="server")
        system = self.node.resources.os_name if self.node else platform.system()
        arch = self.node.resources.arch if self.node else normalize_arch(platform.machine())
        backend = engine_backend(system)
        cache = self.data_dir / "runtimes"
        if self._runtime_fetcher is not None:
            folder = self._runtime_fetcher(self.release, system, arch, backend)
        else:
            try:
                folder = ensure_runtime(
                    self.release,
                    system,
                    arch,
                    backend,
                    cache,
                    role="server",
                    allow_download=self.allow_download,
                )
            except RuntimeError_ as exc:
                if "Для этой машины нужны архивы" not in str(exc):
                    raise
                raise RuntimeError_(missing_runtime_message(cache, self.release, self._machine_runtime_rows())) from exc
        return executable(folder, system, "server")

    def _machine_runtime_rows(self) -> list[tuple[str, str]]:
        system = self.node.resources.os_name if self.node is not None else platform.system()
        arch = self.node.resources.arch if self.node is not None else normalize_arch(platform.machine())
        rpc_backend = None
        cuda_build = None
        if self.node is not None:
            rpc_backend = self.node.rpc_backend or self.node.settings.preferred_backend
            cuda_build = self.node.cuda_build_used or self.node.settings.cuda_build
            if (rpc_backend or "").strip().lower() in {"", "auto"}:
                from fast_aggregation.cluster.planner import choose_backend

                try:
                    rpc_backend = choose_backend(self.node.resources, rpc_backend or "auto", system)
                except FastAggError:
                    rpc_backend = None
            if (rpc_backend or "").strip().lower() == "cuda" and not cuda_build:
                cuda_build = self.node._resolve_cuda_build("cuda")
        return required_runtime_names(
            self.release,
            system,
            arch,
            include_server=True,
            rpc_backend=rpc_backend,
            cuda_build=cuda_build,
        )

    def _transfer_note(self, plan: PlacementPlan, weight_mb: float) -> str:
        from fast_aggregation.cluster.loadwait import slow_link_text

        local = self.node.settings.node_id if self.node is not None else None
        speeds = {node.node_id: node.bandwidth_mbps for node in self.registry.cluster_nodes()}
        return slow_link_text(plan, weight_mb, local, speeds)

    def _transfer_budget(self) -> tuple[float, float | None]:
        launch = self._launch or {}
        path = str(launch.get("model_path") or "")
        weight = 0.0
        if path:
            try:
                weight = Path(path).stat().st_size
            except OSError:
                weight = 0.0
        plan = self.plan
        local = self.node.settings.node_id if self.node is not None else None
        remote_share = 1.0
        slowest: float | None = None
        if plan is not None and plan.devices:
            remote_share = sum(device.share for device in plan.devices if device.node_id != local)
            speeds = []
            for device in plan.devices:
                if device.node_id == local:
                    continue
                tracked = self.registry.get(device.node_id)
                if tracked is not None and tracked.bandwidth_mbps:
                    speeds.append(float(tracked.bandwidth_mbps))
            if speeds:
                slowest = min(speeds)
        return weight * max(0.0, remote_share), slowest

    def _load_sample(self) -> dict:
        engine = self.engine
        lines = engine.tail(400) if engine is not None else []
        io_bytes = 0
        net_sent = 0
        pid = engine.pid() if engine is not None else None
        if pid:
            try:
                import psutil

                counters = psutil.Process(pid).io_counters()
                io_bytes = int(getattr(counters, "write_bytes", 0) or 0) + int(getattr(counters, "read_bytes", 0) or 0)
            except (ImportError, OSError, AttributeError):
                io_bytes = 0
        try:
            import psutil

            net = psutil.net_io_counters()
            net_sent = int(getattr(net, "bytes_sent", 0) or 0)
        except (ImportError, OSError, AttributeError):
            net_sent = 0
        return {
            "log_lines": len(lines),
            "io_bytes": io_bytes,
            "net_sent": net_sent,
            "vram_free_mb": self._remote_vram_free(),
        }

    def _remote_vram_free(self) -> int | None:
        plan = self.plan
        if plan is None:
            return None
        local = self.node.settings.node_id if self.node is not None else None
        total = 0
        seen = False
        for device in plan.devices:
            if device.node_id == local or device.node_id in {item.node_id for item in plan.devices[: plan.devices.index(device)]}:
                continue
            tracked = self.registry.get(device.node_id)
            if tracked is None or not tracked.host:
                continue
            scheme = "http"
            remembered = getattr(self.client, "_schemes", None)
            if isinstance(remembered, dict):
                scheme = remembered.get((tracked.host, tracked.http_port), "http")
            try:
                response = httpx.get(
                    f"{scheme}://{tracked.host}:{tracked.http_port}/health",
                    timeout=1.5,
                    verify=False,
                    trust_env=False,
                )
                body = response.json()
            except (httpx.HTTPError, OSError, ValueError):
                continue
            resources = body.get("resources") if isinstance(body, dict) else None
            if not isinstance(resources, dict):
                continue
            for gpu in resources.get("gpus") or []:
                if isinstance(gpu, dict) and gpu.get("vram_free_mb") is not None:
                    total += int(gpu["vram_free_mb"])
                    seen = True
        return total if seen else None

    def _report_load(self, tick: dict) -> None:
        weight, mbps = self._transfer_budget()
        current = tick.get("sample") or {}
        previous = tick.get("previous") or {}
        sent = 0
        for key in ("io_bytes", "net_sent"):
            delta = int(current.get(key) or 0) - int(previous.get(key) or 0)
            if delta > sent:
                sent = delta
        # Накопленная отправка хранится между тиками.
        sent_total = int(getattr(self, "_load_sent", 0))
        if sent > 0:
            sent_total += sent
        self._load_sent = sent_total
        samples = list(getattr(self, "_load_samples", []) or [])
        samples.append((time.monotonic(), sent_total))
        self._load_samples = samples[-30:]
        from fast_aggregation.cluster.launch_extras import speed_from_samples

        speed = speed_from_samples(self._load_samples)
        target = weight if weight > 0 else 0
        percent = None
        if target > 0 and sent_total > 0 and speed:
            percent = min(99, int(sent_total / target * 100))
        remaining = max(0.0, target - sent_total)
        eta = ""
        if speed and remaining > 0:
            from fast_aggregation.cluster.loadwait import format_duration

            eta = ", ещё около " + format_duration(remaining / speed)
        speed_text = f"{speed / (1024 * 1024):.1f} МиБ/с" if speed else "оценка…"
        detail = f"отправлено {sent_total / (1024 * 1024):.0f} МиБ"
        if target:
            detail += f" из {target / (1024 * 1024):.0f}"
        detail += f", {speed_text}{eta}"
        if mbps:
            detail += f", канал {mbps:.0f} Мбит/с"
        from fast_aggregation.cluster.launch_extras import cache_hit_from_log, node_transfer_rows

        nodes = []
        plan = self.plan
        if plan is not None:
            local = self.node.settings.node_id if self.node is not None else None
            log_text = "\n".join((self.engine.tail(40) if self.engine is not None else []))
            parts = []
            seen: set[str] = set()
            for device in plan.devices:
                if device.node_id in seen:
                    continue
                seen.add(device.node_id)
                share = sum(item.share for item in plan.devices if item.node_id == device.node_id)
                tracked = self.registry.get(device.node_id)
                cache_mb = 0.0
                if tracked is not None and isinstance(tracked.rpc_cache, dict):
                    cache_mb = float(tracked.rpc_cache.get("size_mb") or 0)
                file_hit = device.node_id in (getattr(self, "_weight_skip", {}) or {})
                parts.append(
                    {
                        "name": device.node_name,
                        "share": share,
                        "cache_bytes": cache_mb * 1024 * 1024,
                        "cache_hit": file_hit or (device.node_id != local and cache_hit_from_log(log_text)),
                        "file_hit": file_hit,
                        "local": device.node_id == local,
                    }
                )
            elapsed = max(float(tick.get("elapsed") or 0), 0.001)
            rows = node_transfer_rows(weight, sent_total, parts, elapsed_sec=elapsed)
            for part, row in zip(parts, rows):
                if part.get("file_hit"):
                    status = "уже есть на узле, пропускаю"
                elif part.get("local"):
                    status = "локально " + row["status"]
                else:
                    status = row["status"]
                nodes.append({"name": row["name"], "status": status, "percent": row["percent"], "cache_hit": row["cache_hit"]})
        self._set_deploy("load", "Передача весов на узлы", percent, detail=detail, nodes=nodes)

    def _wait_until_healthy(self) -> bool:
        if self._health_check is not None:
            self._load_reason = "проверка готовности не прошла"
            return bool(self._health_check())
        from fast_aggregation.cluster.loadwait import LoadPolicy, watch_load

        self._load_sent = 0
        self._load_samples = []
        weight, mbps = self._transfer_budget()
        url = f"http://127.0.0.1:{self.engine_port}/health"

        def healthy() -> bool:
            try:
                response = httpx.get(url, timeout=2, trust_env=False)
            except httpx.HTTPError:
                return False
            return response.status_code == 200

        def alive() -> bool:
            engine = self.engine
            return engine is not None and engine.running()

        def code() -> int | None:
            engine = self.engine
            return None if engine is None else engine.exit_code()

        import os

        stall = os.environ.get("FASTAGG_LOAD_STALL_SEC", "").strip()
        minimum = os.environ.get("FASTAGG_LOAD_MIN_SEC", "").strip()
        policy = LoadPolicy(
            stall_sec=float(stall) if stall else float(getattr(self, "load_stall_sec", 300) or 300),
            min_cap_sec=float(minimum) if minimum else float(getattr(self, "load_min_cap_sec", 600) or 600),
        )
        outcome = watch_load(
            alive=alive,
            exit_code=code,
            healthy=healthy,
            sample=self._load_sample,
            clock=time.monotonic,
            sleep=time.sleep,
            policy=policy,
            weight_bytes=weight,
            mbps=mbps,
            on_tick=self._report_load,
        )
        self._load_reason = outcome.reason
        return outcome.status == "ready"

    def _stop_processes(self, *, force: bool = False, keep_local_rpc: bool = False, keep_aux: bool = False) -> None:
        if self.engine is not None:
            pid = self.engine.pid() if hasattr(self.engine, "pid") else None
            self._last_engine_pid = int(pid) if pid else getattr(self, "_last_engine_pid", None)
            _halt(self.engine, force=True)
            still = False
            try:
                still = bool(self.engine.running())
            except Exception:
                still = False
            if pid and still and self._pid_is_our_llama(int(pid)):
                kill_process_tree(int(pid))
            self.engine = None
        if self.node is not None:
            if not keep_local_rpc:
                try:
                    self.node.stop_rpc(force=force)
                except Exception:
                    log.exception("Не удалось остановить локальный RPC")
            if not keep_aux:
                for role in list(getattr(self.node, "_aux", {}) or {}):
                    try:
                        self.node.stop_aux(role, force=force)
                    except Exception:
                        log.exception("Не удалось остановить локальную роль %s", role)
            self.publish_local()
        for host, port, node_id in reversed(self._started_remote):
            try:
                self.client.stop_rpc(host, port)
                self.registry.upsert_details(node_id, rpc_running=False, rpc_backend="", seen=False)
            except FastAggError as exc:
                self.registry.mark_error(node_id, str(exc))
        self._started_remote = []
        if keep_aux:
            return
        for host, port, role in reversed(self._started_aux):
            method = getattr(self.client, "stop_aux", None)
            if method is None or not role:
                continue
            try:
                method(host, port, {"role": role})
            except FastAggError as exc:
                log.warning("Не удалось остановить роль %s на %s:%s: %s", role, host, port, exc)
        self._started_aux = []

    def note_chat(self, active: bool) -> None:
        current = getattr(self, "_chat_active", 0)
        if active:
            self._chat_active = current + 1
            run = getattr(self, "_bench", None)
            if run is not None and run.status == "running":
                run.cancel()
        else:
            self._chat_active = max(0, current - 1)

    def cluster_signature(self) -> str:
        from fast_aggregation.cluster.bench import cluster_signature

        if self.plan is None:
            return cluster_signature([], [])
        nodes = [(device.node_id, device.backend) for device in self.plan.devices]
        return cluster_signature(nodes, list(self.plan.tensor_split))

    def crash_view(self) -> dict:
        from fast_aggregation.cluster.crashlog import last_crash, load_crashes

        rows = load_crashes(self.data_dir)
        return {"last": last_crash(self.data_dir), "history": rows[-8:]}

    def _remember_crash(self, role: str, code: int | None, tail: str) -> None:
        from fast_aggregation.cluster.crashlog import record_crash

        try:
            record_crash(self.data_dir, role=role, code=code, tail=tail)
        except OSError:
            log.exception("Журнал падения не записан")

    def _record_dead_processes(self, dead: list[str]) -> None:
        for role in dead:
            process = None
            if role == "llama-server":
                process = self.engine
            elif role == "rpc-server" and self.node is not None:
                process = self.node._process
            elif self.node is not None:
                item = (getattr(self.node, "_aux", {}) or {}).get(role) or {}
                process = item.get("process") if isinstance(item, dict) else None
            code = process.exit_code() if process is not None and hasattr(process, "exit_code") else None
            tail = "\n".join(process.tail(30)) if process is not None and hasattr(process, "tail") else ""
            self._remember_crash(role, code, tail)

    def advise_models(self, *, profile: str = "chat", ctx: int = 16384, cache: str = "f16", think: str = "любые", allow_cpu: bool = False) -> dict:
        from fast_aggregation.cluster.advisor import aux_reserve_mb, offline_rows, pick_gguf_files, score_candidate, search_hub
        from fast_aggregation.cluster.fit import read_gguf_metadata, read_gguf_metadata_bytes
        from fast_aggregation.cluster.vramquota import effective_vram_mb
        from fast_aggregation.models_pull import tree_api_url
        from fast_aggregation.recovery import internet_open


        profile = "rag" if profile == "rag" else "chat"
        ctx = int(ctx or 16384)
        cache = cache if cache in {"f16", "q8_0", "q4_0"} else "f16"
        free = 0.0
        for node in self.registry.cluster_nodes():
            resources = node.resources
            if resources is None:
                continue
            node_free = 0.0
            for gpu in resources.gpus:
                node_free += float(gpu.vram_free_mb or gpu.vram_total_mb or 0)
            free += float(
                effective_vram_mb(
                    node_free,
                    local_cap_mb=getattr(node, "max_vram_mb", None),
                    coordinator_cap_mb=node.limits.memory_cap_mb if node.limits else None,
                )
            )
        reserve = aux_reserve_mb(getattr(self, "_roles", {}) or {}, profile=profile)
        reserve += int(float((getattr(self, "_profile", None) or {}).get("vram_reserve_gb") or 0) * 1024)
        budget = max(0.0, free - reserve)
        local = []
        for row in self.list_local_models(ctx, allow_cpu, 512, cache=cache):
            item = dict(row)
            if not item.get("meta") and item.get("path"):
                try:
                    item["meta"] = read_gguf_metadata(Path(str(item["path"])))
                except Exception:
                    item["meta"] = {}
            local.append(item)
        measured = None
        latest = (self.bench_view() or {}).get("latest") or {}
        if isinstance(latest, dict):
            measured = latest.get("generation_tps")
        note = ""
        rows = []
        if internet_open(timeout=1.5):
            try:
                import httpx

                with httpx.Client(timeout=8, trust_env=False, follow_redirects=True) as client:
                    found = search_hub(client)
                    for item in found[:16]:
                        repo = str(item.get("id") or item.get("modelId") or "")
                        if not repo:
                            continue
                        tree = client.get(tree_api_url(repo, "main"), timeout=8)
                        if tree.status_code != 200:
                            continue
                        files = pick_gguf_files(tree.json() if isinstance(tree.json(), list) else [])
                        chosen = None
                        for remote in files:
                            size_mb = float(remote.get("size") or 0) / (1024 * 1024)
                            if size_mb <= 0:
                                continue
                            if chosen is None or abs(size_mb - budget * 0.7) < abs(chosen[0] - budget * 0.7):
                                chosen = (size_mb, remote)
                        if chosen is None:
                            continue
                        size_mb, remote = chosen
                        url = f"https://huggingface.co/{repo}/resolve/main/{remote['path']}"
                        meta = {}
                        try:
                            header = client.get(url, headers={"Range": "bytes=0-2097151"}, timeout=12)
                            if header.status_code in {200, 206} and header.content:
                                meta = read_gguf_metadata_bytes(header.content)
                        except Exception:
                            meta = {}
                        scored = score_candidate(
                            name=Path(remote["path"]).name,
                            weight_mb=size_mb,
                            meta=meta,
                            free_mb=budget,
                            ctx=ctx,
                            cache=cache,
                            profile=profile,
                            think_filter=think,
                            measured_tps=measured,
                            downloads=int(item.get("downloads") or 0),
                            url=url,
                            repo=repo,
                            allow_cpu=allow_cpu,
                        )
                        if scored is not None:
                            rows.append(scored)
            except Exception as exc:
                note = f"Hugging Face недоступен: {exc}. Показаны локальные файлы и размерные классы."
                rows = []
        else:
            note = "Нет сети. Показаны локальные файлы и ориентиры по размерным классам."
        if not rows:
            rows = offline_rows(local, free_mb=budget, ctx=ctx, cache=cache, profile=profile, think_filter=think)
            if not note:
                note = "Подходящих карточек Hugging Face нет. Показаны локальные файлы и размерные классы."
        rows = [row for row in rows if row.get("think_ok")]
        rows.sort(key=lambda row: __import__("fast_aggregation.cluster.advisor", fromlist=["rank_key"]).rank_key(row))
        return {
            "profile": profile,
            "ctx": ctx,
            "cache": cache,
            "budget_mb": round(budget, 1),
            "aux_reserve_mb": reserve,
            "note": note,
            "rows": rows[:20],
        }

    def start_hardware_bench(self) -> dict:
        if getattr(self, "_chat_active", 0) or self.generation_queue().busy:
            raise FastAggError("Сейчас идёт внешняя нагрузка. Замер начнётся, когда запросы закончатся.")
        if self.phase != "running":
            raise FastAggError("Сначала запустите скачанную модель.")
        self._hardware_bench = {"status": "running", "detail": "Замер 4k", "rows": []}
        self._spawn("hardware-bench", self._run_hardware_bench)
        return self._hardware_bench

    def _run_hardware_bench(self) -> None:
        import httpx

        slot = int(self.slot_context() or (self._launch or {}).get("ctx_size") or 4096)
        rows = []
        try:
            for target in (4096, 16384):
                actual = min(target, slot)
                limited = actual < target
                self._hardware_bench = {
                    "status": "running",
                    "detail": f"Замер {actual}",
                    "rows": rows,
                }
                prompt = ("слово " * max(32, actual // 8)).strip()
                response = httpx.post(
                    f"http://127.0.0.1:{self.engine_port}/completion",
                    json={"prompt": prompt, "n_predict": 32, "temperature": 0, "stream": False},
                    timeout=120,
                    trust_env=False,
                )
                payload = response.json() if response.status_code == 200 else {}
                timings = payload.get("timings") if isinstance(payload, dict) else {}
                props = {}
                try:
                    props_resp = httpx.get(f"http://127.0.0.1:{self.engine_port}/props", timeout=3, trust_env=False)
                    props = props_resp.json() if props_resp.status_code == 200 else {}
                except Exception:
                    props = {}
                slot_ctx = int(
                    ((props.get("default_generation_settings") or {}).get("n_ctx") if isinstance(props, dict) else 0)
                    or slot
                )
                rows.append(
                    {
                        "requested_ctx": target,
                        "measured_ctx": actual,
                        "limited": limited,
                        "prefill_tps": float((timings or {}).get("prompt_per_second") or 0),
                        "generation_tps": float((timings or {}).get("predicted_per_second") or 0),
                        "n_ctx_slot": slot_ctx,
                        "peak_vram_mb": self._peak_vram_mb(),
                        "note": "окно меньше 16k, замер на доступном максимуме" if limited and target == 16384 else "",
                    }
                )
            self._hardware_bench = {"status": "done", "detail": "Замер готов", "rows": rows}
            self._save_hardware_bench(rows)
            self._append_bench_history(rows)
        except Exception as exc:
            self._hardware_bench = {"status": "error", "detail": str(exc), "rows": rows}

    def _peak_vram_mb(self) -> float | None:
        used = 0.0
        seen = False
        for node in self.registry.cluster_nodes():
            resources = node.resources
            if resources is None:
                continue
            for gpu in resources.gpus:
                total = float(gpu.vram_total_mb or 0)
                free = float(gpu.vram_free_mb or 0)
                if total:
                    used += max(0.0, total - free)
                    seen = True
        return round(used, 1) if seen else None

    def _save_hardware_bench(self, rows: list[dict]) -> None:
        import json

        path = self.data_dir / "hardware-bench.json"
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    def _append_bench_history(self, rows: list[dict]) -> None:
        from datetime import datetime, timezone

        from fast_aggregation.cluster.benchistory import append_bench_history

        launch = self._launch or {}
        model = Path(str(launch.get("model_path") or "")).name
        stamped = []
        for row in rows:
            item = dict(row)
            item["model"] = model
            item["cache_type"] = launch.get("cache_type") or "f16"
            item["measured_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            stamped.append(item)
        append_bench_history(self.data_dir, stamped)

    def bench_history_view(self, sort: str = "measured_at") -> dict:
        from fast_aggregation.cluster.benchistory import load_bench_history, sort_history

        return {"rows": sort_history(load_bench_history(self.data_dir), sort)}

    def clear_bench_history(self) -> dict:
        from fast_aggregation.cluster.benchistory import clear_stale

        return {"rows": clear_stale(self.data_dir)}

    def copy_model_to_nodes(self, path: str, node_ids: list[str] | None = None) -> dict:
        from fast_aggregation.cluster.replicas import file_sha256

        file = Path(path)
        if not file.is_file():
            raise FastAggError("Файл модели не найден")
        digest = file_sha256(file)
        size = file.stat().st_size
        targets = []
        wanted = set(node_ids or [])
        own = self.node.settings.node_id if self.node is not None else ""
        for node in self.registry.cluster_nodes():
            if own and node.node_id == own:
                continue
            if wanted and node.node_id not in wanted:
                continue
            targets.append(node)
        self._copy_job = {"status": "running", "name": file.name, "nodes": [], "note": "Для запуска через RPC копировать веса на узлы не обязательно."}
        results = []
        for node in targets:
            row = {"node_id": node.node_id, "name": node.name, "status": "copying", "bytes_done": 0, "bytes_total": size}
            self._copy_job["nodes"].append(row)
            try:
                status = self.client.model_status(node.host, node.http_port, {"name": file.name, "size": size, "sha256": digest})
                if status.get("present"):
                    row["status"] = "уже есть"
                else:
                    def progress(done, total, current=row):
                        current["bytes_done"] = done
                        current["bytes_total"] = total

                    self.client.upload_model(node.host, node.http_port, file, digest, on_progress=progress)
                    row["status"] = "скопирован"
                    row["bytes_done"] = size
            except Exception as exc:
                row["status"] = "ошибка"
                row["error"] = str(exc)
            results.append(row)
        self._copy_job["status"] = "done"
        return self._copy_job

    def model_presence(self, path: str) -> dict:
        from fast_aggregation.cluster.replicas import file_sha256

        file = Path(path)
        if not file.is_file():
            return {"nodes": [], "note": "Файл не найден"}
        digest = file_sha256(file)
        size = file.stat().st_size
        rows = []
        own = self.node.settings.node_id if self.node is not None else ""
        for node in self.registry.cluster_nodes():
            if own and node.node_id == own:
                rows.append({"node_id": node.node_id, "name": node.name, "present": True})
                continue
            try:
                status = self.client.model_status(node.host, node.http_port, {"name": file.name, "size": size, "sha256": digest})
                rows.append({"node_id": node.node_id, "name": node.name, "present": bool(status.get("present"))})
            except Exception:
                rows.append({"node_id": node.node_id, "name": node.name, "present": False, "detail": "узел не ответил"})
        return {"nodes": rows, "note": "Для запуска через RPC копировать веса на узлы не обязательно."}

    def bench_view(self) -> dict:
        from fast_aggregation.cluster.bench import load_history, mark_stale

        run = getattr(self, "_bench", None)
        signature = self.cluster_signature()
        history = mark_stale(load_history(self.data_dir / "bench.json"), signature)
        current = history[0] if history else None
        payload = run.view() if run is not None else {"status": "idle", "error": None, "result": None}
        payload["latest"] = current
        payload["history"] = history[:8]
        return payload

    def start_bench(self, *, manual: bool = True) -> dict:
        from fast_aggregation.cluster.bench import BenchRun, bench_key, file_fingerprint, find_cached, load_history, mark_stale, quant_from_name, save_history

        if getattr(self, "_chat_active", 0) or self.generation_queue().busy:
            raise FastAggError("Сейчас идёт ответ в чате. Замер начнётся, когда чат освободится.")
        if self.phase != "running":
            raise FastAggError("Кластер не запущен.")
        launch = self._launch or {}
        model_path = launch.get("model_path") or ""
        path = Path(model_path) if model_path else None
        name = path.name if path else str(launch.get("hf_repo") or "model")
        file_fp = file_fingerprint(path) if path and path.is_file() else "nofile"
        quant = quant_from_name(name)
        ctx = int(launch.get("ctx_size") or 0)
        signature = self.cluster_signature()
        key = bench_key(file_fp, quant, ctx, signature)
        history = mark_stale(load_history(self.data_dir / "bench.json"), signature)
        cached = find_cached(history, key, signature)
        if cached and not manual:
            return {"status": "cached", "result": cached, "latest": cached, "history": history[:8]}
        weight_mib = int(path.stat().st_size / (1024 * 1024)) if path and path.is_file() else 0
        layers = 32
        if path and path.is_file():
            from fast_aggregation.cluster.fit import read_gguf_metadata

            layers = int(read_gguf_metadata(path).get("block_count") or 32)

        def on_done(parsed: dict) -> dict:
            from datetime import datetime, timezone

            record = {
                "key": key,
                "model_name": name,
                "file_fp": file_fp,
                "quant": quant,
                "ctx": ctx,
                "signature": signature,
                "weight_mib": weight_mib,
                "layers": layers,
                "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "stale": False,
                **parsed,
            }
            rows = [record] + [item for item in load_history(self.data_dir / "bench.json") if item.get("key") != key]
            save_history(self.data_dir / "bench.json", rows)
            return record

        run = getattr(self, "_bench", None)
        if run is None:
            run = BenchRun()
            self._bench = run
        run.start(f"http://127.0.0.1:{self.engine_port}", on_done)
        return run.view()

    def cancel_bench(self) -> dict:
        run = getattr(self, "_bench", None)
        if run is not None:
            run.cancel()
        return self.bench_view()

    def _llm_public(self, model: str, ctx: int) -> dict:
        node = None
        names: list[str] = []
        if self.plan is not None and self.plan.devices:
            node = self.plan.devices[0].node_id
            for device in self.plan.devices:
                label = device.node_name or ""
                if label and label not in names:
                    names.append(label)
        elif self.node is not None:
            node = self.node.settings.node_id
            label = getattr(self.node.settings, "name", "") or ""
            if label:
                names.append(label)
        persisted = getattr(self, "_persisted_llm", None) or {}
        if not model and persisted.get("model_path"):
            model = Path(str(persisted["model_path"])).name
        elif not model and persisted.get("hf_repo"):
            model = str(persisted["hf_repo"])
        waiting = str(getattr(self, "_llm_restore_error", "") or "")
        if self.phase == "running":
            state, error = "available", None
        elif self.phase == "starting":
            state, error = "starting", None
        elif self.phase == "error":
            state, error = "failed", self.error or waiting
        elif persisted:
            state, error = "assigned", waiting or None
        else:
            state, error = "assigned", None
            model = model or None
        if error == "":
            error = None
        return {
            "state": state,
            "error": error,
            "model": model or None,
            "node": node,
            "node_name": ", ".join(names),
            "available": state == "available",
            "effective_ctx": ctx,
            "replacing": False,
        }

    def _roles_path(self) -> Path:
        return self.data_dir / "roles.json"

    def _dashboard_scheme(self) -> str:
        client = getattr(self, "client", None)
        scheme = str(getattr(client, "scheme", "") or "")
        return scheme if scheme in {"http", "https"} else "http"

    def _commit_llm(self) -> None:
        """Пишет модель на диск только после успешного запуска. Сбой роли не подменяет 30B на другую."""

        if not self._launch:
            return
        self._persisted_llm = dict(self._launch)
        self._profile = dict(self._launch)
        self._autostart = True
        self._save_persisted()

    def _save_persisted(self) -> None:
        llm = getattr(self, "_persisted_llm", None)
        if llm is None and self._launch and (self._launch.get("model_path") or self._launch.get("hf_repo")):
            llm = dict(self._launch)
        roles = getattr(self, "_roles", {}) or {}
        payload = {
            "llm": llm,
            "profile": getattr(self, "_profile", None),
            "autostart": bool(getattr(self, "_autostart", True)),
            "requirements": {"min_ctx": int(getattr(self, "_min_ctx", 4096) or 4096)},
            "supervisor": self.supervisor_mode(),
            "ports": {"engine": int(getattr(self, "_saved_engine_port", 0) or self.engine_port)},
            "embedding": _persisted_role(roles.get("embedding")),
            "rerank": _persisted_role(roles.get("rerank")),
        }
        path = self._roles_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _load_persisted_roles(self) -> None:
        path = self._roles_path()
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.exception("Не удалось прочитать %s", path)
            return
        if not isinstance(payload, dict):
            return
        llm = payload.get("llm")
        sanitized = False
        if isinstance(llm, dict) and (llm.get("model_path") or llm.get("hf_repo")):
            from fast_aggregation.cluster.v11 import sanitize_override_tensors

            raw_rules = list(llm.get("override_tensors") or [])
            clean_rules = sanitize_override_tensors(raw_rules)
            if clean_rules != raw_rules:
                llm["override_tensors"] = clean_rules
                sanitized = True
            self._persisted_llm = llm
        profile = payload.get("profile")
        if isinstance(profile, dict):
            self._profile = profile
        elif isinstance(llm, dict):
            self._profile = dict(llm)
        if "autostart" in payload:
            self._autostart = bool(payload.get("autostart"))
        requirements = payload.get("requirements") if isinstance(payload.get("requirements"), dict) else {}
        if requirements.get("min_ctx"):
            self._min_ctx = int(requirements["min_ctx"])
        if payload.get("supervisor"):
            self._supervisor_mode = str(payload.get("supervisor"))
        ports = payload.get("ports") if isinstance(payload.get("ports"), dict) else {}
        if ports.get("engine"):
            self._saved_engine_port = int(ports["engine"])
            self.engine_port = int(ports["engine"])
        from fast_aggregation.cluster.roles import SUGGESTED_ROLES

        roles = getattr(self, "_roles", None)
        if roles is None:
            roles = {}
            self._roles = roles
        for key in ("embedding", "rerank"):
            raw = payload.get(key)
            if not isinstance(raw, dict) or not raw.get("node_id"):
                continue
            spec = dict(SUGGESTED_ROLES.get(key) or {})
            spec.update(raw)
            spec["status"] = "assigned"
            spec["state"] = "assigned"
            spec["error"] = None
            spec["replacing"] = False
            spec["tries"] = 0
            spec.setdefault("detail", "Роль восстановлена, ждём узел")
            roles[key] = spec
        self._rewrite_local_role_hosts()
        if sanitized:
            self._save_persisted()

    def _schedule_restore(self) -> None:
        if getattr(self, "_restore_thread", None) is not None:
            return
        thread = threading.Thread(target=self._restore_loop, name="fa-restore", daemon=True)
        self._restore_thread = thread
        thread.start()

    def _restore_loop(self) -> None:
        while not self._stop.wait(2):
            try:
                self.restore_once()
            except Exception:
                log.exception("Не удалось восстановить роли")
            if self._roles_settled():
                return

    def _roles_settled(self) -> bool:
        if (
            getattr(self, "_autostart", True)
            and getattr(self, "_persisted_llm", None)
            and self.phase != "running"
            and not getattr(self, "_llm_restore_give_up", False)
        ):
            return False
        for spec in (getattr(self, "_roles", {}) or {}).values():
            if spec.get("status") in {"assigned", "starting"}:
                return False
        return True

    def _resume_after_node(self, name: str) -> None:
        """Узел, которого не было, снова на связи: временная ошибка запускается заново."""

        if self.phase != "error" or getattr(self, "_retry_on_return", False):
            return
        from fast_aggregation.cluster.v11 import restore_should_give_up

        self._retry_on_return = True
        self._restarts = 0
        if getattr(self, "_restore_same_stop", False):
            return
        if not restore_should_give_up(str(getattr(self, "_llm_restore_error", "") or ""), ot_retried=True):
            self._llm_restore_give_up = False
            self._watch_stopped = False
            self._restore_not_before = 0
            self._restore_attempts = 0
        self._note_recovery("узел вернулся", name, "ok", "связь есть, пробую план ещё раз")
        try:
            self.restore_once()
        except FastAggError as exc:
            self._note_recovery("повтор плана", name, "failed", str(exc), hint=str(exc))

    def _restore_waiting_for_nodes(self, llm: dict) -> str:
        """Разрез прошлого успешного запуска не пересчитывается, пока нет всех его машин."""

        names = [str(item) for item in (llm.get("nodes") or []) if str(item).strip()]
        placement = str(llm.get("placement") or "auto")
        if len(names) < 2 or placement not in {"split", "auto", "replica"}:
            return ""
        online = {node.name for node in self.registry.cluster_nodes() if node.online}
        missing = [name for name in names if name not in online]
        if not missing:
            return ""
        return "Ждём узел " + ", ".join(missing) + ". Разрез не запускаю, пока его нет."

    def restore_once(self) -> None:
        """Поднимает сохранённые роли. Пока узлов нет, LLM остаётся assigned и попытка повторяется."""

        self.publish_local()
        llm = getattr(self, "_persisted_llm", None)
        if (
            llm
            and getattr(self, "_autostart", True)
            and self.phase in {"idle", "error"}
            and not getattr(self, "_llm_restore_give_up", False)
        ):
            if time.time() < float(getattr(self, "_restore_not_before", 0) or 0):
                pass
            elif not self.registry.cluster_nodes():
                self._llm_restore_error = "Ждём появления узла"
                self._watch_banner = self._llm_restore_error
            else:
                waiting = self._restore_waiting_for_nodes(llm)
                if waiting:
                    self._llm_restore_error = waiting
                    self._watch_banner = waiting
                    self.phase = "idle"
                    self.reconcile_aux()
                    return
                self._llm_restore_error = None
                self._restore_call = True
                try:
                    self.start_cluster(
                        model_path=llm.get("model_path"),
                        hf_repo=llm.get("hf_repo"),
                        ctx_size=llm.get("ctx_size"),
                        parallel=int(llm.get("parallel") or 1),
                        allow_cpu=bool(llm.get("allow_cpu")),
                        reserve_mb=int(llm.get("reserve_mb") or 512),
                        cache_type=str(llm.get("cache_type") or "f16"),
                        cache_reuse=int(llm.get("cache_reuse") or 256),
                        slot_save_path=llm.get("slot_save_path") or None,
                        placement=str(llm.get("placement") or "auto"),
                        moe=bool(llm.get("moe")),
                        tune=bool(llm.get("tune")),
                    )
                except FastAggError as exc:
                    from fast_aggregation.cluster.v11 import restore_should_give_up

                    self._llm_restore_error = str(exc)
                    stamp = time.strftime("%H:%M:%S")
                    fatal = restore_should_give_up(str(exc), ot_retried=bool(getattr(self, "_ot_retried", False)))
                    key = str(exc)
                    if key == getattr(self, "_restore_same_error", ""):
                        self._restore_same_count = int(getattr(self, "_restore_same_count", 1) or 1) + 1
                    else:
                        self._restore_same_error = key
                        self._restore_same_count = 1
                    if not fatal and self._restore_same_count >= 2:
                        fatal = True
                        self._restore_same_stop = True
                    if fatal:
                        self._llm_restore_give_up = True
                        self._watch_stopped = True
                        if getattr(self, "_restore_same_stop", False):
                            self._watch_banner = (
                                f"{stamp} Одинаковая ошибка два раза. Автозапуск остановлен. "
                                "Измените контекст, размещение или выгрузку экспертов и нажмите «Развернуть». "
                                f"{exc}"
                            )
                        else:
                            self._watch_banner = f"{stamp} {exc}"
                    else:
                        self._restore_attempts = int(getattr(self, "_restore_attempts", 0) or 0) + 1
                        from fast_aggregation.cluster.launch_extras import watchdog_delay

                        delay = watchdog_delay(self._restore_attempts)
                        self._restore_not_before = time.time() + delay
                        self._watch_stopped = False
                        self._watch_banner = f"{stamp} Повтор запуска через {int(delay)} с. {exc}"
                    log.info("Повторный запуск модели не удался: %s", exc)
                finally:
                    self._restore_call = False
        self.reconcile_aux()

    def assign_role(self, role: str, node_id: str | None = None, model_path: str = "", *, pin: bool | None = None, device: str = "") -> dict:
        from fast_aggregation.cluster.identity import resolve_node
        from fast_aggregation.cluster.modelfolders import find_gguf
        from fast_aggregation.cluster.roles import SUGGESTED_ROLES

        if role not in SUGGESTED_ROLES:
            raise FastAggError("Роль должна быть embedding или rerank")
        self._reset_role_check(role)
        spec = dict(SUGGESTED_ROLES[role])
        if not model_path or not Path(model_path).is_file():
            found = find_gguf(self.model_folders(), model_path or str(spec.get("gguf") or ""))
            if found is not None:
                model_path = str(found)
        tracked = None
        if node_id:
            tracked = self.registry.get(node_id) or resolve_node(self.registry.cluster_nodes(), node_id)
            if tracked is None:
                raise FastAggError("Узел не найден по имени или адресу")
        else:
            tracked = self._best_aux_node(spec, model_path)
            if tracked is None:
                raise FastAggError("Нет узла со свободной памятью для роли")
        spec["node_id"] = tracked.node_id
        spec["host"] = tracked.host if tracked else ""
        spec["status"] = "assigned"
        spec["state"] = "assigned"
        spec["error"] = None
        spec["replacing"] = False
        spec["tries"] = 0
        spec["port"] = self._claim_role_port(int(spec.get("port") or 18081), tracked)
        spec["launch_at"] = time.time()
        if model_path:
            spec["model_path"] = model_path
            spec["detail"] = "Узел выбран, llama-server запустится при следующем опросе"
        else:
            spec["detail"] = "Узел выбран. Укажите model_path к GGUF на этом узле, затем роль поднимется при опросе."
        roles = getattr(self, "_roles", None)
        if roles is None:
            roles = {}
            self._roles = roles
        spec["model"] = Path(model_path).name if model_path else spec.get("gguf")
        spec["node"] = tracked.node_id
        spec["node_label"] = f"{tracked.name} · {tracked.host}" if tracked.host else tracked.name
        if model_path and tracked is not None:
            if device == "cpu":
                self._apply_cpu_fallback(spec, "выбрано вручную")
            else:
                self._apply_aux_placement(spec, tracked)
        spec["pin"] = bool(node_id) if pin is None else bool(pin)
        if device in {"cpu", "gpu"}:
            spec["device"] = device
        roles[role] = spec
        self._save_persisted()
        return spec

    def reconcile_aux(self) -> None:
        """Если узел роли пропал, до трёх раз переносит llama-server на другой узел."""

        roles = getattr(self, "_roles", None) or {}
        if not roles:
            return
        nodes = {item.node_id: item for item in self.registry.cluster_nodes()}
        for spec in roles.values():
            node = nodes.get(str(spec.get("node_id") or ""))
            online = bool(node and node.online)
            status = spec.get("status") or "down"
            if status in {"down", "failed", "stopped"}:
                continue
            if online and status == "up":
                if not self._local_aux_running(spec):
                    spec["status"] = "assigned"
                    spec["state"] = "assigned"
                    spec["error"] = "llama-server роли остановился, поднимаю снова"
                    spec["detail"] = spec["error"]
                    self._try_launch_assigned(spec, node)
                    continue
                spec["tries"] = 0
                spec["replacing"] = False
                spec["state"] = "available"
                spec["error"] = None
                continue
            if online and status in {"assigned", "starting"}:
                retry_after = float(spec.get("retry_after") or 0)
                if retry_after and time.monotonic() < retry_after:
                    continue
                self._try_launch_assigned(spec, node)
                continue
            if node is not None and not self._remote_port_down(node):
                spec["detail"] = "Пульс устарел, порт узла открыт. Роль и модель не трогаю."
                continue
            self._consider_role_move(spec)

    def _best_aux_node(self, spec: dict, model_path: str):
        """GPU, только если роль влезает целиком. Иначе узел с самой свободной ОЗУ и запасом, чтобы не уйти в своп."""

        from fast_aggregation.cluster.aux_runtime import measure_aux

        weight, kv, scratch = measure_aux(model_path, int(spec.get("n_ctx") or 2048))
        cpu_need = int(weight + kv + scratch + 128)
        margin = 2048
        best = None
        best_rank: tuple | None = None
        for node in self.registry.cluster_nodes():
            if not node.online or _node_excluded(node):
                continue
            placement, nvidia = self._placement_on(spec, node, model_path)
            ram = int(node.resources.ram_available_mb or 0) if node.resources else 0
            full_gpu = placement.device == "gpu" and int(placement.ngl) >= 99
            if full_gpu:
                rank = (1, nvidia, ram)
            elif ram >= cpu_need + margin:
                rank = (0, ram, 0)
            else:
                continue
            from fast_aggregation.cluster.b74 import is_slow_link, link_mbps

            slow = 1 if is_slow_link(link_mbps(node)) else 0
            rank = (rank[0], slow, rank[1], rank[2])
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = node
        return best

    def _placement_on(self, spec: dict, node, model_path: str):
        from fast_aggregation.cluster.aux_runtime import choose_aux_placement, context_of_file, measure_aux
        from fast_aggregation.cluster.roles import other_role_vram_mb

        ctx = context_of_file(model_path)
        weight, kv, scratch = measure_aux(model_path, ctx)
        nvidia = 0
        if node is not None and node.resources is not None:
            for gpu in node.resources.gpus:
                if gpu.vendor == "nvidia" and gpu.source == "nvidia-smi" and gpu.vram_free_mb:
                    nvidia = max(nvidia, int(gpu.vram_free_mb))
        other = other_role_vram_mb(
            getattr(self, "_roles", {}) or {},
            node.node_id if node is not None else "",
            str(spec.get("role") or ""),
        )
        placement = choose_aux_placement(
            ctx=ctx,
            weight_mb=weight,
            kv_mb=kv,
            scratch=scratch,
            nvidia_free_mb=nvidia,
            reserve_mb=512,
            other_roles_mb=other,
        )
        return placement, nvidia

    def _apply_aux_placement(self, spec: dict, node) -> None:
        from fast_aggregation.cluster.aux_runtime import apply_placement

        placement, _nvidia = self._placement_on(spec, node, str(spec.get("model_path") or ""))
        apply_placement(spec, placement)

    def _apply_cpu_fallback(self, spec: dict, message: str) -> None:
        from fast_aggregation.cluster.aux_runtime import AuxPlacement, apply_placement

        ctx = int(spec.get("n_ctx") or 2048)
        apply_placement(
            spec,
            AuxPlacement("cpu", 0, ctx, int(spec.get("need_mb") or 1), f"откат на CPU: {message}"),
        )
        spec["error"] = f"GPU не поднялся: {message}"

    def _node_has_model(self, node, path: str) -> bool:
        if not path:
            return False
        local = self.node.settings.node_id if self.node is not None else ""
        if local and node.node_id == local:
            return Path(path).is_file()
        method = getattr(self.client, "model_exists", None)
        if method is None:
            return True
        try:
            data = method(node.host, node.http_port, path)
        except FastAggError as exc:
            text = str(exc).lower()
            if "нет связи" in text or "disconnected" in text or "timed out" in text or "timeout" in text:
                return False
            return True
        return bool(isinstance(data, dict) and data.get("present"))

    def _move_aux_role(self, spec: dict, node, path: str, detail: str) -> None:
        spec["node_id"] = node.node_id
        spec["host"] = node.host
        spec["node"] = node.node_id
        spec["node_label"] = f"{node.name} · {node.host}" if node.host else node.name
        spec["model_path"] = path
        spec["detail"] = detail
        spec["error"] = None
        spec["status"] = "assigned"
        spec["state"] = "assigned"

    def _upload_aux_model(self, node, path: str) -> str:
        upload = getattr(self.client, "upload_model", None)
        status = getattr(self.client, "model_status", None)
        file = Path(path)
        if upload is None or status is None or not file.is_file():
            return ""
        import hashlib

        digest = hashlib.sha256()
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest = digest.hexdigest()
        name = file.name
        try:
            info = status(node.host, node.http_port, {"name": name, "size": file.stat().st_size, "sha256": digest})
        except FastAggError:
            info = {}
        if isinstance(info, dict) and info.get("present") and info.get("path"):
            return str(info["path"])
        try:
            upload(node.host, node.http_port, file, digest)
            info = status(node.host, node.http_port, {"name": name, "size": file.stat().st_size, "sha256": digest})
        except FastAggError as exc:
            log.info("Не удалось отправить %s на %s: %s", name, node.name, exc)
            return ""
        return str(info.get("path") or "") if isinstance(info, dict) else ""

    def _retarget_aux_model(self, spec: dict, node):
        """Файл можно дослать на выбранный узел. На другую машину роль сама не переезжает."""

        path = str(spec.get("model_path") or "")
        if self._node_has_model(node, path):
            return node
        if Path(path).is_file():
            uploaded = self._upload_aux_model(node, path)
            if uploaded:
                spec["model_path"] = uploaded
                spec["detail"] = f"Файл модели отправлен на выбранный узел {node.name}. Роль остаётся на нём."
                return node
        kept = spec.get("node_label") or node.name
        spec["status"] = "failed"
        spec["state"] = "failed"
        spec["replacing"] = False
        spec["error"] = (
            f"Файл модели не найден на узле {node.name}: {path}. "
            f"Роль остаётся на {kept} и не переносится на координатор."
        )
        spec["detail"] = spec["error"]
        self._save_persisted()
        return None

    def _try_launch_assigned(self, spec: dict, node) -> None:
        if not spec.get("model_path"):
            spec["detail"] = "Узел выбран. Укажите model_path к GGUF на этом узле."
            return
        node = self._retarget_aux_model(spec, node)
        if node is None:
            return
        from fast_aggregation.cluster.roles import role_on_cpu

        if not role_on_cpu(spec):
            self._apply_aux_placement(spec, node)
        spec["replacing"] = True
        spec["status"] = "starting"
        spec["state"] = "starting"
        spec["launch_at"] = time.time()
        gpu = spec.get("device") == "gpu"
        agent_port = self._agent_http_port(node, spec)
        try:
            self._launch_aux(node.host, agent_port, spec)
        except FastAggError as exc:
            if gpu and _gpu_runtime_failure(str(exc)):
                self._note_recovery(
                    "роль на GPU",
                    str(spec.get("role") or ""),
                    "failed",
                    str(exc),
                    hint="GPU не поднялся, роль переводится на CPU. LLM не останавливается.",
                )
                self._apply_cpu_fallback(spec, str(exc))
                try:
                    self._launch_aux(node.host, agent_port, spec)
                except FastAggError as again:
                    exc = again
                else:
                    spec["status"] = "up"
                    spec["state"] = "available"
                    spec["replacing"] = False
                    spec["tries"] = 0
                    spec.pop("retry_after", None)
                    spec["detail"] = spec.get("placement_reason") or "роль на CPU после отката с GPU"
                    local = self.node.settings.node_id if self.node is not None else ""
                    if local and str(spec.get("node_id") or "") == local:
                        spec["host"] = "127.0.0.1"
                    self._save_persisted()
                    return
            message = str(exc)
            if _missing_model_text(message):
                message = f"Файл модели не найден на узле {node.name}. Роль не запущена, кластер продолжает работу."
            spec["replacing"] = False
            spec["error"] = message
            spec["detail"] = message
            log.warning("Роль %s не запущена: %s", spec.get("role"), message)
            # 4xx и ошибка сертификата — без ретраев, пока параметры не сменят.
            if _certificate_error(message) or _client_http_error(message):
                spec["status"] = "failed"
                spec["state"] = "failed"
                spec.pop("retry_after", None)
                self._save_persisted()
                return
            tries = int(spec.get("tries") or 0) + 1
            spec["tries"] = tries
            from fast_aggregation.recovery import backoff_seconds

            if tries >= 3:
                spec["status"] = "failed"
                spec["state"] = "failed"
                spec.pop("retry_after", None)
                self._save_persisted()
                return
            spec["status"] = "assigned"
            spec["state"] = "assigned"
            spec["retry_after"] = time.monotonic() + backoff_seconds(tries)
            self._save_persisted()
            return
        spec["status"] = "up"
        spec["state"] = "available"
        spec["error"] = None
        spec["replacing"] = False
        spec["tries"] = 0
        spec.pop("retry_after", None)
        spec["detail"] = "llama-server роли запущен"
        # Свой узел слушает aux на 127.0.0.1 — так же ходим в /v1/embeddings.
        local = self.node.settings.node_id if self.node is not None else ""
        if local and str(spec.get("node_id") or "") == local:
            spec["host"] = "127.0.0.1"
        self._save_persisted()

    def _local_aux_running(self, spec: dict) -> bool:
        """Для своего узла проверяем, что ManagedProcess роли ещё жив."""

        if self.node is None:
            return True
        if str(spec.get("node_id") or "") != self.node.settings.node_id:
            return True
        role = str(spec.get("role") or "")
        item = (getattr(self.node, "_aux", {}) or {}).get(role)
        process = item.get("process") if isinstance(item, dict) else None
        return bool(process is not None and process.running())

    def _failover_role(self, spec: dict, nodes: dict) -> None:
        del nodes
        self._consider_role_move(spec)

    def _role_pinned(self, spec: dict) -> bool:
        return bool(spec.get("pin"))

    def _consider_role_move(self, spec: dict) -> None:
        """Недоступный узел: роль едет на живой, сначала на координатор. Закреплённую только предлагаем."""

        if self._role_pinned(spec):
            self._offer_role_move(spec)
            return
        self._move_role_to_live(spec)

    def _offer_role_move(self, spec: dict) -> None:
        label = spec.get("node_label") or spec.get("node_id") or "выбранном узле"
        role = str(spec.get("role") or "")
        text = f"Роль {role} закреплена на {label}, узел недоступен. Нажмите «Перенести на координатор»."
        spec["move_offer"] = True
        spec["detail"] = text
        spec["error"] = text
        self._role_banner = text
        from fast_aggregation.cluster.v11 import append_audit

        append_audit(self.data_dir, "role", text, "система")
        self._save_persisted()

    def move_role_to_coordinator(self, role: str) -> dict:
        key = "rerank" if role == "reranker" else role
        spec = (getattr(self, "_roles", {}) or {}).get(key)
        if not spec:
            raise FastAggError("Роль не назначена")
        spec["pin"] = False
        spec["move_offer"] = False
        self._role_banner = ""
        self._move_role_to_live(spec)
        return spec

    def _move_role_to_live(self, spec: dict) -> None:
        path = str(spec.get("model_path") or "")
        local = self._coordinator_target()
        if local is not None and path and Path(path).is_file() and not _node_excluded(local):
            self._move_aux_role(spec, local, path, "Роль перенесена на координатор: прежний узел недоступен, файл уже есть локально.")
            spec["pin"] = False
            self._try_launch_assigned(spec, local)
            from fast_aggregation.cluster.v11 import append_audit

            append_audit(self.data_dir, "role", spec.get("detail") or "перенос на координатор", "система")
            return
        target = self._best_aux_node(spec, path)
        previous = str(spec.get("node_id") or "")
        if target is None or target.node_id == previous or self._remote_port_down(target):
            kept = spec.get("node_label") or previous or "выбранном узле"
            spec["status"] = "failed"
            spec["state"] = "failed"
            spec["error"] = f"Роль остаётся на {kept}: живого узла с запасом нет."
            spec["detail"] = spec["error"]
            self._save_persisted()
            return
        self._move_aux_role(spec, target, path, f"Роль перенесена на {target.name}: прежний узел недоступен.")
        spec["pin"] = False
        self._try_launch_assigned(spec, target)

    def _coordinator_target(self):
        if self.node is None:
            return None
        tracked = self.registry.get(self.node.settings.node_id)
        if tracked is not None:
            return tracked
        return type(
            "N",
            (),
            {
                "node_id": self.node.settings.node_id,
                "name": "координатор",
                "host": "127.0.0.1",
                "http_port": int(getattr(self, "public_port", 0) or 0),
                "rpc_port": int(getattr(self, "rpc_port", 0) or 0),
                "limits": None,
                "resources": getattr(self.node, "resources", None),
            },
        )()

    def _remote_port_down(self, node) -> bool:
        """Чужой узел снят только после двух неудачных TCP-проверок порта, не по устаревшему пульсу."""

        if node is None:
            return True
        own = self.node.settings.node_id if self.node is not None else ""
        if own and str(getattr(node, "node_id", "") or "") == own:
            return False
        port = int(getattr(node, "rpc_port", 0) or 0) or int(getattr(node, "http_port", 0) or 0)
        host = str(getattr(node, "host", "") or "")
        if not host or port <= 0:
            return True
        opener = getattr(self, "_tcp_open", None) or _tcp_open
        for _ in range(2):
            try:
                if opener(host, port, timeout=0.4):
                    return False
            except TypeError:
                if opener(host, port):
                    return False
        return True

    def _control_endpoint(self, node_id: str, host: str, port: int) -> tuple[str, int]:
        """Свой узел координатора обслуживается по loopback, не по LAN-IP."""

        local = self.node.settings.node_id if self.node is not None else ""
        if local and node_id == local:
            return "127.0.0.1", int(port)
        return host, int(port)

    def _aux_targets_local_dashboard(self, node_id: str, host: str, port: int) -> bool:
        """Свой узел координатора — это HTTPS-панель, не отдельный HTTP-агент.

        Порт панели на этой машине часто 18090. Обычный POST на него обрывается
        без ответа, даже если роль перед этим числилась на удалённом узле и
        была перенесена сюда, потому что файл лежит только у координатора.
        """

        if self.node is None or getattr(self, "aux_starter", None) is not None:
            return False
        local = self.node.settings.node_id
        if local and node_id == local:
            return True
        dashboard = int(getattr(self, "public_port", 0) or 0)
        return bool(dashboard) and str(host) in {"127.0.0.1", "localhost"} and int(port or 0) == dashboard

    def _agent_http_port(self, node, spec: dict | None) -> int:
        """Перезапуск роли идёт на HTTP агента, не на порт llama-server роли."""

        from fast_aggregation.constants import NODE_HTTP_PORT

        port = int(getattr(node, "http_port", 0) or 0)
        role_port = int((spec or {}).get("bound_port") or (spec or {}).get("port") or 0)
        if port <= 0 or port == role_port or 18080 <= port <= 18099:
            return int(NODE_HTTP_PORT)
        return port

    def _explain_aux_failure(self, node, role: str, message: str, called_port: int | None = None) -> str:
        name = getattr(node, "name", "") or "узел"
        host = getattr(node, "host", "") or ""
        port = int(called_port if called_port is not None else getattr(node, "http_port", 0) or 0)
        lowered = message.lower()
        agent = "disconnected" in lowered or "нет связи" in lowered or "timed out" in lowered or "timeout" in lowered or "таймаут" in lowered
        if 18080 <= port <= 18099:
            lead = (
                f"Перезапуск роли {role} ушёл на порт роли {port}, а не на агент узла {name}. "
                "Процесс не запускался."
            )
        elif agent:
            lead = (
                f"Агент узла {name} ({host}:{port}) недоступен. "
                "Запрос шёл на порт агента, не на порт роли. Процесс роли не запускался."
            )
        else:
            lead = f"Процесс llama-server роли {role} на узле {name} ({host}:{port}) завершился с ошибкой."
        tail = self._read_role_log(node, role)
        text = f"{lead} {message}"
        if tail:
            text += " Журнал: " + tail
        return text

    def _launch_aux(self, host: str, http_port: int, spec: dict) -> None:
        model = str(spec.get("model_path") or "")
        if not model:
            raise FastAggError("На узле не указан локальный путь к GGUF роли")
        node_id = str(spec.get("node_id") or "")
        role = str(spec.get("role") or "")
        if self._aux_targets_local_dashboard(node_id, host, http_port):
            try:
                result = self.node.start_aux(role, model, int(spec.get("port") or 0), list(spec.get("argv") or []))
            except FastAggError as exc:
                raise FastAggError(self._explain_aux_failure(self._local_tracked(), role, str(exc))) from exc
            except Exception as exc:
                raise FastAggError(self._explain_aux_failure(self._local_tracked(), role, str(exc))) from exc
            spec["host"] = "127.0.0.1"
            self._remember_aux_port(spec, result)
            return
        host, http_port = self._control_endpoint(node_id, host, http_port)
        if self._aux_targets_local_dashboard(node_id, host, http_port):
            self._launch_aux(host, http_port, spec)
            return
        payload = {
            "role": spec.get("role"),
            "model_path": model,
            "port": int(spec.get("port") or 0),
            "extra_args": list(spec.get("argv") or []),
        }
        log.info("aux/start %s → %s:%s payload=%s", role, host, http_port, payload)
        starter = getattr(self, "aux_starter", None)
        if starter is not None:
            result = starter(host, http_port, payload)
            self._remember_aux_port(spec, result)
            self._started_aux.append((host, http_port, role))
            return
        method = getattr(self.client, "start_aux", None)
        if method is None:
            raise FastAggError("Клиент узла не запускает вспомогательный llama-server")
        from fast_aggregation.recovery import backoff_seconds

        sleep = getattr(self, "_retry_sleep", time.sleep)
        last: FastAggError | None = None
        tracked = self.registry.get(node_id)
        for attempt in range(3):
            try:
                result = method(host, http_port, payload)
                self._remember_aux_port(spec, result)
                last = None
                break
            except FastAggError as exc:
                last = exc
                text = str(exc)
                log.warning("aux/start %s попытка %s: %s", role, attempt + 1, text)
                if _certificate_error(text) or _client_http_error(text):
                    break
                if attempt < 2:
                    sleep(min(backoff_seconds(attempt), 2))
        if last is not None:
            explained = self._explain_aux_failure(
                tracked or type("N", (), {"name": host, "host": host, "http_port": http_port, "node_id": node_id})(),
                role,
                str(last),
                called_port=http_port,
            )
            spec["log_tail"] = self._read_role_log(tracked, role) if tracked is not None else ""
            raise FastAggError(explained) from last
        self._started_aux.append((host, http_port, role))

    def _remember_aux_port(self, spec: dict, result) -> None:
        if isinstance(result, dict) and result.get("port"):
            spec["port"] = int(result["port"])
            spec["bound_port"] = spec["port"]

    def _local_tracked(self):
        if self.node is None:
            return None
        tracked = self.registry.get(self.node.settings.node_id)
        if tracked is not None:
            return tracked
        return type(
            "N",
            (),
            {
                "name": "координатор",
                "host": "127.0.0.1",
                "http_port": int(getattr(self, "public_port", 0) or 0),
                "node_id": self.node.settings.node_id,
            },
        )()

    def schedule_bench(self) -> None:
        if self._work_busy():
            self._deferred_step = {"reason": "Замер скорости отложен до конца запроса или прогона"}
            return

        def wait_and_run() -> None:
            for _ in range(120):
                if self.phase != "running":
                    return
                if getattr(self, "_chat_active", 0) or self.generation_queue().busy:
                    time.sleep(0.5)
                    continue
                try:
                    started = self.start_bench(manual=False)
                except FastAggError:
                    time.sleep(0.5)
                    continue
                if started.get("status") in {"running", "cached", "done"}:
                    return

        threading.Thread(target=wait_and_run, name="fa-bench-auto", daemon=True).start()

    def model_puller(self):
        from fast_aggregation.models_pull import ModelPuller

        folder = self.models_dir or (self.data_dir / "models")
        folder.mkdir(parents=True, exist_ok=True)
        self.models_dir = folder
        puller = getattr(self, "_model_puller", None)
        if puller is None or puller.folder != folder:
            puller = ModelPuller(folder, self.data_dir)
            self._model_puller = puller
            from fast_aggregation.cluster.pullqueue import PullQueue

            self._pull_queue = PullQueue(puller)
            try:
                self._pull_queue.restore()
            except Exception:
                log.exception("Очередь загрузок не восстановлена")
        return puller

    def pull_queue(self):
        puller = self.model_puller()
        queue = getattr(self, "_pull_queue", None)
        if queue is None or queue.puller is not puller:
            from fast_aggregation.cluster.pullqueue import PullQueue

            queue = PullQueue(puller)
            self._pull_queue = queue
        return queue

    def _check_loras(self, model_path: str | None) -> None:
        from fast_aggregation.cluster.lora import compatibility_error

        if not model_path:
            return
        chosen = list((getattr(self, "_profile", None) or {}).get("loras") or [])
        single = (getattr(self, "_profile", None) or {}).get("lora_path") or ""
        paths = [str(item.get("path") or "") for item in chosen if isinstance(item, dict)]
        if single:
            paths.append(str(single))
        for item in paths:
            if not item:
                continue
            error = compatibility_error(Path(model_path), Path(item))
            if error:
                raise FastAggError(error)

    def _validate_model(self, model_path: str | None, hf_repo: str | None) -> None:
        if bool(model_path) == bool(hf_repo):
            raise FastAggError("Укажите либо путь к GGUF на координаторе, либо репозиторий Hugging Face")
        if model_path and not Path(model_path).is_file():
            raise FastAggError(
                f"Файл модели не найден на координаторе: {model_path}. "
                "GGUF должен лежать на машине координатора, воркеры получают веса по RPC."
            )
        if model_path:
            from fast_aggregation.cluster.b74 import check_gguf, require_disk

            try:
                check_gguf(model_path)
                require_disk(self.data_dir, 256)
            except ValueError as exc:
                raise FastAggError(str(exc)) from exc

    def _job_alive(self, key: str) -> bool:
        jobs = getattr(self, "_bg_jobs", None)
        current = jobs.get(key) if isinstance(jobs, dict) else None
        return bool(current is not None and current.is_alive())

    def _spawn(self, key: str, fn) -> bool:
        jobs = getattr(self, "_bg_jobs", None)
        if not isinstance(jobs, dict):
            jobs = {}
            self._bg_jobs = jobs
        current = jobs.get(key)
        if current is not None and current.is_alive():
            return False

        def wrapped() -> None:
            try:
                fn()
            except Exception:
                log.exception("Фоновая операция %s", key)

        thread = threading.Thread(target=wrapped, name=f"fa-{key}", daemon=True)
        jobs[key] = thread
        thread.start()
        return True

    def _restart_llm(self, launch: dict, reason: str) -> None:
        if self._work_busy():
            self._defer_model_change()
            return
        try:
            self.start_cluster(
                model_path=launch.get("model_path"),
                hf_repo=launch.get("hf_repo"),
                ctx_size=launch.get("ctx_size"),
                parallel=int(launch.get("parallel") or 1),
                allow_cpu=bool(launch.get("allow_cpu")),
                reserve_mb=int(launch.get("reserve_mb") or 512),
                cache_type=str(launch.get("cache_type") or "f16"),
                cache_reuse=int(launch.get("cache_reuse") or 256),
                slot_save_path=launch.get("slot_save_path") or None,
                placement=str(launch.get("placement") or "auto"),
                restart=self.phase == "running",
                draft_path=launch.get("draft_path") or None,
                lora_path=launch.get("lora_path") or None,
                lora_scale=launch.get("lora_scale"),
                mmproj_path=launch.get("mmproj_path") or None,
                jinja=bool(launch.get("jinja")),
                moe=bool(launch.get("moe")),
                tune=bool(launch.get("tune")),
                disable_thinking=bool(launch.get("disable_thinking")),
            )
        except FastAggError as exc:
            if "отложен" in str(exc):
                self._role_banner = str(exc)
                if self.engine is not None and self.engine.running() and self.phase != "running":
                    self.phase = "running"
                    self.error = None
                return
            self.phase = "error"
            self.error = f"{reason}. {exc}"
            self._watch_banner = self.error
            from fast_aggregation.cluster.v11 import append_audit

            append_audit(self.data_dir, "stop", self.error, "система")

    def _note_stable_running(self) -> None:
        if self.phase != "running":
            self._running_since = None
            return
        now = time.time()
        since = getattr(self, "_running_since", None)
        if since is None:
            self._running_since = now
            return
        if now - float(since) >= float(getattr(self, "_stable_after", 300) or 300):
            self._restarts = 0
            self._degrade_once = False

    def _mark_roles_stopped(self) -> None:
        roles = getattr(self, "_roles", {}) or {}
        for spec in roles.values():
            if spec.get("status") in {"up", "starting", "assigned", "replacing"}:
                spec["status"] = "stopped"
                spec["state"] = "stopped"
                spec["host"] = ""
                spec["error"] = None
        if roles:
            self._save_persisted()

    def _work_busy(self) -> bool:
        if int(getattr(self, "_chat_active", 0) or 0) > 0:
            return True
        try:
            if self.generation_queue().busy:
                return True
        except Exception:
            pass
        return time.time() < float(getattr(self, "_run_until", 0) or 0)

    def _defer_model_change(self) -> None:
        text = "Идёт генерация, перезапуск модели отложен"
        self._deferred_step = {"reason": text}
        self._role_banner = text

    def _keep_aux_roles(self) -> None:
        """Перезапуск LLM не трогает роли на других узлах и локальные aux."""

        roles = getattr(self, "_roles", {}) or {}
        for spec in roles.values():
            if spec.get("status") == "stopped" and (spec.get("host") or spec.get("bound_port") or spec.get("port")):
                spec["status"] = "assigned"
                spec["state"] = "assigned"
        self._role_checks = self._heal_role_checks(getattr(self, "_role_checks", {}) or {})

    def _heal_role_checks(self, checks: dict) -> dict:
        healed = dict(checks or {})
        for key, spec in (getattr(self, "_roles", {}) or {}).items():
            row = healed.get(key)
            if not isinstance(row, dict):
                continue
            if spec.get("status") != "stopped" and row.get("detail") == "остановлена":
                row = dict(row)
                row["detail"] = "проверяем…"
                row["state"] = "checking"
                row["error"] = ""
                healed[key] = row
        return healed

    def _shown_check(self, public: dict, shown: dict) -> dict:
        if public.get("status") != "stopped" and shown.get("detail") == "остановлена":
            shown = dict(shown)
            shown["detail"] = "проверяем…"
            shown["state"] = "checking"
            shown["error"] = ""
        return shown

    def _reprobe_kept_roles(self) -> None:
        """После перезапуска модели сразу вернуть живые роли в up по их порту."""

        checks = dict(getattr(self, "_role_checks", {}) or {})
        payloads = {
            "embedding": ({"input": ["ping"]}, "embeddings"),
            "rerank": ({"query": "ping", "documents": ["a"]}, "rerank"),
        }
        for key, (payload, kind) in payloads.items():
            spec = (getattr(self, "_roles", {}) or {}).get(key) or {}
            host = str(spec.get("host") or "")
            port = int(spec.get("bound_port") or spec.get("port") or 0)
            if not host or port <= 0:
                continue
            if spec.get("status") == "stopped":
                spec["status"] = "assigned"
                spec["state"] = "assigned"
            try:
                ok, error, latency = self._probe_aux(key, payload, kind, timeout=3)
            except Exception as exc:
                ok, error, latency = False, str(exc), None
            if ok:
                self._promote_role(key)
                checks[key] = {
                    "state": "ok",
                    "error": "",
                    "detail": "роль отвечает",
                    "last_ok": time.time(),
                    "latency_ms": latency,
                    "fails": 0,
                    "restarts": [],
                    "restart_blocked": False,
                }
            else:
                row = dict(checks.get(key) or {})
                if spec.get("status") != "stopped" and row.get("detail") == "остановлена":
                    row["state"] = "checking"
                    row["detail"] = "проверяем…"
                    row["error"] = ""
                    checks[key] = row
        self._role_checks = self._heal_role_checks(checks)

    def set_requirements(self, min_ctx: int) -> dict:
        value = max(256, int(min_ctx or 4096))
        self._min_ctx = value
        self._save_persisted()
        from fast_aggregation.cluster.v11 import append_audit

        append_audit(self.data_dir, "requirements", f"Минимальный контекст клиента {value}", "клиент")
        return {"min_ctx": value}

    def begin_run(self, ttl_sec: int = 3600) -> dict:
        ttl = max(30, int(ttl_sec or 3600))
        self._run_until = time.time() + ttl
        return {"running": True, "until": self._run_until, "ttl_sec": ttl}

    def end_run(self) -> dict:
        self._run_until = 0
        pending = getattr(self, "_deferred_step", None)
        if pending:
            self._role_banner = "Прогон закончился. " + str(pending.get("reason") or "Можно применить отложенный шаг.")
        return {"running": False, "deferred": pending}

    def confirm_fit(self) -> dict:
        pending = getattr(self, "_pending_confirm", None)
        if not pending:
            raise FastAggError("Нет шага, который ждёт подтверждения")
        if self._work_busy():
            self._defer_model_change()
            raise FastAggError(self._role_banner)
        self._allow_below_min = True
        self._pending_confirm = None
        self._role_banner = ""
        from fast_aggregation.cluster.v11 import append_audit

        append_audit(self.data_dir, "fit", "Подтверждена деградация ниже минимума клиента", "пользователь")
        launch = dict(self._launch or {})
        return self.start_cluster(
            model_path=launch.get("model_path") or pending.get("model_path"),
            hf_repo=launch.get("hf_repo"),
            ctx_size=int(pending.get("ctx_size") or launch.get("ctx_size") or self._client_min_ctx()),
            parallel=1,
            allow_cpu=True,
            reserve_mb=int(launch.get("reserve_mb") or 512),
            cache_type=str(pending.get("cache_type") or launch.get("cache_type") or "f16"),
            placement=str(launch.get("placement") or "auto"),
            moe=bool(launch.get("moe")),
        )

    def _client_min_ctx(self) -> int:
        return max(256, int(getattr(self, "_min_ctx", 4096) or 4096))

    def _fit_before_launch(self, model_path, cache_type, ctx_size, allow_cpu, reserve_mb, credit_mb: float = 0) -> dict:
        from fast_aggregation.cluster.ladder import walk_ladder

        free, ram, weight, kv = self._fit_budget(model_path, ctx_size, reserve_mb)
        free += max(0.0, float(credit_mb or 0))
        if free <= 0 and ram <= 0:
            from fast_aggregation.cluster.v11 import choose_parallel

            picked = choose_parallel(0, int(ctx_size or self._client_min_ctx()), 0, self._client_min_ctx())
            return {
                "deferred": False,
                "cache_type": cache_type or "f16",
                "ctx_size": int(picked["ctx"]),
                "cpu_layers": False,
                "parallel": int(picked["parallel"]),
            }
        form = walk_ladder(
            weight_mb=weight,
            kv_f16_mb=kv,
            base_ctx=int(ctx_size or self._client_min_ctx()),
            ctx=int(ctx_size or self._client_min_ctx()),
            cache=str(cache_type or "f16"),
            free_mb=free,
            min_ctx=self._client_min_ctx(),
            cpu_layers=bool(allow_cpu),
            ram_mb=ram,
        )
        if self._work_busy() and form["steps"]:
            self._deferred_step = {"reason": form["steps"][0]["reason"]}
            self._role_banner = "Идёт запрос или прогон. " + form["steps"][0]["reason"] + " Отложено."
            from fast_aggregation.cluster.v11 import append_audit

            append_audit(self.data_dir, "fit", self._role_banner, "система")
            return {
                "deferred": True,
                "reason": self._role_banner,
                "cache_type": cache_type or "f16",
                "ctx_size": int(ctx_size or self._client_min_ctx()),
                "cpu_layers": False,
                "parallel": 1,
            }
        for step in form["steps"]:
            self._record_fit_step(step["reason"])
        if form.get("confirm") and not getattr(self, "_allow_below_min", False):
            proposed = form["confirm"]
            self._pending_confirm = {
                "cache_type": proposed.get("cache_type") or form["cache_type"],
                "ctx_size": int(proposed.get("ctx_size") or form["ctx_size"]),
                "model_path": model_path,
                "reason": proposed["reason"],
            }
            self._role_banner = form["confirm"]["reason"] + " Нажмите «Подтвердить деградацию»."
            from fast_aggregation.cluster.v11 import append_audit

            append_audit(self.data_dir, "fit", self._role_banner, "система")
            return {
                "deferred": True,
                "reason": self._role_banner,
                "cache_type": form["cache_type"],
                "ctx_size": form["ctx_size"],
                "cpu_layers": form["cpu_layers"],
                "parallel": 1,
            }
        from fast_aggregation.cluster.v11 import choose_parallel

        picked = choose_parallel(int(free), int(form["ctx_size"]), 0, max(int(form["ctx_size"]), self._client_min_ctx()))
        note = ""
        for step in form.get("steps") or []:
            if step.get("kind") == "ctx":
                note = str(step.get("reason") or "")
        return {
            "deferred": False,
            "cache_type": form["cache_type"],
            "ctx_size": int(picked["ctx"]),
            "ctx_reason": note,
            "cpu_layers": form["cpu_layers"],
            "parallel": int(picked["parallel"]),
        }

    def _fit_budget(self, model_path, ctx_size, reserve_mb) -> tuple[float, float, float, float]:
        from fast_aggregation.cluster.vramquota import effective_vram_mb

        weight = 0.0
        if model_path:
            try:
                weight = Path(model_path).stat().st_size / (1024 * 1024)
            except OSError:
                weight = 0.0
        kv = weight * 0.2 * (int(ctx_size or 4096) / 4096)
        free = 0.0
        ram = 0.0
        for node in self.registry.cluster_nodes():
            resources = node.resources
            if resources is None:
                continue
            ram += float(resources.ram_available_mb or 0)
            node_free = 0.0
            for gpu in resources.gpus:
                if gpu.vram_free_mb:
                    node_free += float(gpu.vram_free_mb)
            free += float(
                effective_vram_mb(
                    node_free,
                    local_cap_mb=getattr(node, "max_vram_mb", None),
                    coordinator_cap_mb=node.limits.memory_cap_mb if node.limits else None,
                )
            )
        free = max(0.0, free - float(reserve_mb or 0))
        if free <= 0 and ram:
            free = ram * 0.25
        return free, ram, weight, kv

    def _can_retry_fit(self, exc: BaseException, cache_type, ctx_size, allow_cpu) -> bool:
        text = str(exc).lower()
        if "out of memory" not in text and "oom" not in text and "не хватает" not in text and "не влез" not in text:
            return False
        if self._work_busy() or getattr(self, "_in_fit_retry", False):
            return False
        from fast_aggregation.cluster.ladder import walk_ladder

        free, ram, weight, kv = self._fit_budget("", ctx_size, 512)
        form = walk_ladder(
            weight_mb=max(weight, 1000),
            kv_f16_mb=max(kv, 400),
            base_ctx=int(ctx_size or 4096),
            ctx=int(ctx_size or 4096),
            cache=str(cache_type or "f16"),
            free_mb=max(1.0, free * 0.5),
            min_ctx=self._client_min_ctx(),
            cpu_layers=bool(allow_cpu),
            ram_mb=ram,
        )
        if not form["steps"] or form.get("confirm"):
            if form.get("confirm"):
                self._pending_confirm = {"cache_type": form["cache_type"], "reason": form["confirm"]["reason"]}
                self._role_banner = form["confirm"]["reason"]
            return False
        step = form["steps"][0]
        self._fit_retry = _RetryFit(
            str(step.get("cache_type") or cache_type),
            int(step.get("ctx_size") or ctx_size or 0),
            step.get("kind") == "cpu",
            str(step["reason"]),
        )
        return True

    def _record_fit_step(self, reason: str) -> None:
        self._role_banner = reason
        self._set_deploy("check", reason, 0, detail=reason)
        from fast_aggregation.cluster.v11 import append_audit

        append_audit(self.data_dir, "fit", reason, "система")

    def _claim_engine_port(self) -> int:
        from fast_aggregation.bindpick import choose_listening_port
        from fast_aggregation.constants import ENGINE_PORT

        preferred = int(getattr(self, "_saved_engine_port", 0) or self.engine_port or ENGINE_PORT)
        choice = choose_listening_port(preferred, host="127.0.0.1", ranges=((preferred, preferred + 20),), label="модели")
        self.engine_port = int(choice.port)
        self._saved_engine_port = self.engine_port
        return self.engine_port

    def _claim_role_port(self, preferred: int, node=None) -> int:
        """На чужом узле порт подтверждает сам узел. На координаторе проверяем 127.0.0.1."""

        own = self.node.settings.node_id if self.node is not None else ""
        remote = node is not None and own and str(getattr(node, "node_id", "") or "") != own
        if remote:
            return int(preferred)
        from fast_aggregation.bindpick import choose_listening_port

        choice = choose_listening_port(int(preferred), host="127.0.0.1", ranges=((int(preferred), int(preferred) + 20),), label="роли")
        return int(choice.port)

    def ports_view(self) -> dict:
        roles = getattr(self, "_roles", {}) or {}
        return {
            "engine": self.engine_port,
            "embedding": (roles.get("embedding") or {}).get("port"),
            "rerank": (roles.get("rerank") or {}).get("port"),
            "min_ctx": self._client_min_ctx(),
        }

    def _move_failed_role(self, key: str) -> None:
        spec = (getattr(self, "_roles", {}) or {}).get(key)
        if not spec:
            return
        self._consider_role_move(spec)

    def _self_names(self) -> set[str]:
        names = {str(getattr(self, "_host_name", "") or "")}
        try:
            import platform

            names.add(platform.node())
        except Exception:
            pass
        if self.node is not None:
            names.add(self.node.settings.node_id)
            names.add(str(getattr(self.node.settings, "name", "") or ""))
        return {item.lower() for item in names if item}

    def _is_self_node(self, node) -> bool:
        node_id = str(getattr(node, "node_id", "") or "")
        name = str(getattr(node, "name", "") or "")
        own = self.node.settings.node_id if self.node is not None else ""
        if own and node_id == own:
            return True
        names = self._self_names()
        return bool(node_id.lower() in names or name.lower() in names)

    def _spec_is_coordinator(self, spec: dict) -> bool:
        own = self.node.settings.node_id if self.node is not None else ""
        if own and str(spec.get("node_id") or "") == own:
            return True
        host = str(spec.get("host") or "")
        remembered = {str(getattr(self, "public_host", "") or ""), str(getattr(self, "_lost_lan", "") or "")}
        if host and host in remembered and not host.startswith("127."):
            return True
        label = str(spec.get("node_label") or "").split("·")[0].strip().lower()
        return bool(label and label in self._self_names())

    def loopback_for_role(self, spec: dict) -> str:
        if self._spec_is_coordinator(spec):
            return "127.0.0.1"
        return ""

    def _rewrite_local_role_hosts(self) -> None:
        roles = getattr(self, "_roles", {}) or {}
        changed = False
        for spec in roles.values():
            if not self._spec_is_coordinator(spec):
                continue
            if str(spec.get("host") or "") != "127.0.0.1":
                spec["host"] = "127.0.0.1"
                changed = True
        if changed:
            self._save_persisted()

    def _watch_local_address(self) -> None:
        """Пропажа или смена LAN-адреса не делает координатор недоступным."""

        from fast_aggregation.netinfo import interface_addresses

        try:
            ips = {ip for ip, _name in interface_addresses()}
        except Exception:
            return
        if getattr(self, "_lan_ips", None) is not None:
            ips = set(self._lan_ips)
        previous = str(getattr(self, "public_host", "") or "")
        if not previous or previous.startswith("127."):
            return
        if previous in ips:
            return
        replacement = next((ip for ip in ips if not ip.startswith("127.")), "")
        self._lost_lan = previous
        if getattr(self, "_lan_loss_noted", "") == previous and not replacement:
            self._rewrite_local_role_hosts()
            return
        self._lan_loss_noted = previous
        if replacement:
            detail = f"Адрес координатора сменился с {previous} на {replacement}. Локальные сервисы остаются на 127.0.0.1."
            self.public_host = replacement
        else:
            detail = f"Адрес координатора {previous} пропал с сетевого адаптера. Локальная работа продолжается через 127.0.0.1."
        self._role_banner = detail
        self._rewrite_local_role_hosts()
        from fast_aggregation.cluster.v11 import append_audit

        append_audit(self.data_dir, "network", detail, "система")

    def _poll_loop(self) -> None:
        while not self._stop.wait(self.poll_interval):
            try:
                self._poll_once()
            except Exception:
                continue

    def begin_update(self, *, run=None, online: bool | None = None) -> dict:
        from fast_aggregation.recovery import internet_open, solo_mode
        from fast_aggregation.update import pull_and_install, source_root, subprocess_runner, version_report

        repo = source_root()
        if repo is None:
            raise FastAggError("Это не git-дерево. Обновление не запускалось, файлы на месте.")
        link = self.link_mode()
        is_online = (not solo_mode(link)) if online is None else online
        if is_online and online is None:
            is_online = internet_open()
        commit = pull_and_install(repo, sys.executable, run or subprocess_runner, online=is_online)
        rows = [{"node": "coordinator", "commit": commit, "version": product_version()}]
        if not solo_mode(link):
            for node in self.registry.cluster_nodes():
                if self.node is not None and node.node_id == self.node.settings.node_id:
                    continue
                method = getattr(self.client, "request_update", None)
                if method is None or not node.host:
                    continue
                try:
                    answer = method(node.host, node.http_port)
                    rows.append({"node": node.name, "commit": str(answer.get("commit") or ""), "version": str(answer.get("version") or "")})
                except FastAggError as exc:
                    rows.append({"node": node.name, "commit": "", "version": ""})
                    self._note_recovery(
                        "обновление узла",
                        node.name,
                        "failed",
                        str(exc),
                        hint="Узел ещё без команды update. Один раз обновите его вручную, дальше это сделает координатор.",
                    )
        self._note_recovery("обновление", "git pull и pip install -e .", "ok", commit)
        self._commit_cached = commit
        return {"commit": commit, "nodes": version_report(commit, rows), "restart": True}

    def restart_process(self) -> None:
        import os
        import subprocess

        from fast_aggregation.update import restart_command

        subprocess.Popen(restart_command(), start_new_session=True)
        os._exit(0)

    def source_commit(self) -> str:
        cached = getattr(self, "_commit_cached", None)
        if cached is not None:
            return cached
        from fast_aggregation.update import read_local_commit, source_root

        self._commit_cached = read_local_commit(source_root())
        return self._commit_cached

    def recovery_view(self) -> list[dict]:
        return list(getattr(self, "_recovery", []))[-20:]

    def _archive_recovery(self) -> None:
        rows = list(getattr(self, "_recovery", []) or [])
        if not rows:
            return
        archive = list(getattr(self, "_recovery_archive", []) or [])
        archive.extend(rows)
        self._recovery_archive = archive[-100:]
        self._recovery = []

    def _note_recovery(self, event: str, action: str, result: str, detail: str = "", hint: str | None = None) -> dict:
        row = {"event": event, "action": action, "result": result, "detail": detail, "hint": hint}
        log_rows = getattr(self, "_recovery", None)
        if log_rows is None:
            log_rows = []
            self._recovery = log_rows
        log_rows.append(row)
        del log_rows[:-30]
        return row

    def link_mode(self) -> str:
        from fast_aggregation.recovery import classify_link
        from fast_aggregation.security.certs import all_ipv4_addresses

        mode = classify_link(all_ipv4_addresses() if not hasattr(self, "_link_addresses") else self._link_addresses)
        self._link_mode = mode
        return mode

    def recover_once(self) -> list[dict]:
        """Локальные починки. Сеть не дергается, если адаптеров нет. Повтор ограничен."""

        if time.monotonic() < getattr(self, "_recover_not_before", 0):
            return []
        from fast_aggregation.recovery import (
            legacy_extract_dirs,
            plan_repairs,
            remove_legacy_extract_dirs,
            solo_mode,
        )
        from fast_aggregation.runtime.processes import reap_orphaned_servers

        link = self.link_mode()
        solo = solo_mode(link)
        if not solo and not getattr(self, "_no_internet", False):
            self._deferred_fetch = False
        counts = getattr(self, "_repair_counts", {})
        root = self.data_dir / "runtimes"
        listing = getattr(self, "_orphan_listing", None)
        if listing is None:
            from fast_aggregation.runtime.processes import process_executables

            def listing() -> list[tuple[int, str]]:
                # PID ролей читаем в момент listing, иначе гонка со стартом aux:
                # снимок «до» пустой → только что поднятый llama-server попадает под reap.
                protected = self._live_pids()
                return [(pid, exe) for pid, exe in process_executables() if pid not in protected]

        killed = reap_orphaned_servers(root, listing=listing, kill=getattr(self, "_orphan_kill", None))
        legacy = legacy_extract_dirs(root)
        role_errors = " ".join(str(spec.get("error") or "") for spec in (getattr(self, "_roles", {}) or {}).values())
        snapshot = {
            "solo": solo,
            "no_internet": solo or bool(getattr(self, "_no_internet", False)),
            "orphan_pids": killed,
            "legacy_dirs": [str(path) for path in legacy],
            "runtime_missing": "нужны архивы" in (self.error or "") or "Нет локальной сборки" in (self.error or ""),
            "cert_failed": "CERTIFICATE_VERIFY_FAILED" in role_errors or "certificate verify failed" in role_errors.lower(),
            "cert_attempts": int(counts.get("refresh_trust") or 0),
            "engine_down": self.phase == "running" and self.engine is not None and not self.engine.running(),
            "engine_attempts": int(counts.get("restart_engine") or 0),
            "rpc_down": self.phase == "running"
            and self.node is not None
            and bool(self.node.rpc_backend)
            and not (self.node._process is not None and self.node._process.running()),
            "rpc_attempts": int(counts.get("restart_rpc") or 0),
        }
        actions = plan_repairs(snapshot)
        events = []
        failed = False
        for action in actions:
            kind = action["kind"]
            if kind == "defer_fetch" and getattr(self, "_deferred_fetch", False):
                continue
            result, detail, hint = "ok", "сделано", None
            try:
                detail = self._run_repair(action, legacy_root=root) or "сделано"
                if kind == "defer_fetch":
                    result, hint = "ok", action.get("hint")
                    self._deferred_fetch = True
                elif kind == "advise_vram":
                    result, hint = "failed", action.get("hint")
                    failed = True
            except FastAggError as exc:
                result, detail, hint = "failed", str(exc), action.get("hint") or str(exc)
                failed = True
            counts[kind] = int(counts.get(kind) or 0) + 1
            events.append(self._note_recovery(action["event"], action["action"], result, detail, hint if result == "failed" or kind == "defer_fetch" else None))
        self._repair_counts = counts
        attempt = int(counts.get("_cycles") or 0) + (1 if failed else 0)
        counts["_cycles"] = attempt
        from fast_aggregation.recovery import backoff_seconds

        self._recover_not_before = time.monotonic() + (backoff_seconds(attempt) if failed else 10)
        return events

    def _supervisor_loop(self) -> None:
        while not self._stop.wait(30):
            try:
                self.supervise_once()
            except Exception:
                log.exception("Надзор процессов")

    def supervisor_mode(self) -> str:
        import os

        from fast_aggregation.runtime.supervisor import supervisor_mode as resolve

        env = os.environ.get("FASTAGG_SUPERVISOR", "").strip()
        if env:
            return resolve(env)
        return resolve(getattr(self, "_supervisor_mode", None) or "duplicate")

    def set_supervisor_mode(self, mode: str) -> dict:
        from fast_aggregation.runtime.supervisor import supervisor_mode as resolve

        self._supervisor_mode = resolve(mode)
        self._save_persisted()
        return {"supervisor": self._supervisor_mode}

    def _expected_processes(self) -> list[dict]:
        import os

        rows: list[dict] = []
        own = os.getpid()
        ports = {11435, 18090, 47080, int(getattr(self, "api_port", 0) or 0), int(getattr(self, "public_port", 0) or 0)}
        for port in ports:
            if port:
                rows.append({"role": "agent", "pid": own, "port": int(port)})
        engine = self.engine
        if engine is not None and engine.pid() and (engine.running() or self.phase in {"starting", "running"}):
            port = int(getattr(self, "_traffic_port", 0) or 0) or int(self.engine_port or 0)
            rows.append({"role": "llm", "pid": int(engine.pid()), "port": port})
        node = self.node
        if node is not None:
            proc = getattr(node, "_process", None)
            if proc is not None and proc.running() and proc.pid():
                rows.append({"role": "rpc", "pid": int(proc.pid()), "port": int(node.settings.rpc_port or 0)})
            for role, item in (getattr(node, "_aux", {}) or {}).items():
                aux = item.get("process") if isinstance(item, dict) else None
                if aux is not None and aux.running() and aux.pid():
                    rows.append({"role": str(role), "pid": int(aux.pid()), "port": int(item.get("port") or 0)})
        for port, proc in (getattr(self, "_slot_processes", {}) or {}).items():
            if proc is not None and proc.running() and proc.pid():
                rows.append({"role": "slot", "pid": int(proc.pid()), "port": int(port)})
        return rows

    def _stop_slots(self) -> None:
        for port, process in list((getattr(self, "_slot_processes", {}) or {}).items()):
            if process is None:
                continue
            try:
                _halt(process, force=True)
            except Exception:
                log.exception("Не удалось остановить слот на порту %s", port)
        self._slot_processes = {}
        self._model_slots = []

    def supervise_once(self) -> dict:
        import os

        from fast_aggregation.cluster.v11 import append_audit
        from fast_aggregation.runtime.processes import kill_process_tree
        from fast_aggregation.runtime.supervisor import reconcile_processes, snapshot_processes, supervisor_mode

        snapshot = getattr(self, "_process_snapshot", None)
        seen = snapshot() if callable(snapshot) else snapshot_processes()
        expected = self._expected_processes()
        roots = [self.data_dir / "runtimes"]
        if self.node is not None:
            roots.append(self.node.settings.data_dir / "runtimes")
        serving: set[int] = set()
        engine = self.engine
        if engine is not None and engine.pid() and engine.running():
            serving.add(int(engine.pid()))
        busy = set(serving) if self._work_busy() else set()
        stage = str((self.deploy or {}).get("stage") or "")
        launching = self.phase in {"starting", "stopping"} or stage in {"check", "rpc", "unpack", "load", "switch"}
        result = reconcile_processes(
            expected,
            seen,
            roots=roots,
            serving_pids=serving,
            busy_pids=busy,
            known_pids=self._live_pids(),
            parent_pid=os.getpid(),
            launching=launching,
            mode=self.supervisor_mode(),
        )
        kill = getattr(self, "_process_kill", None) or kill_process_tree
        for stop in result["stops"]:
            if int(stop["pid"]) == os.getpid():
                continue
            try:
                kill(int(stop["pid"]))
            except Exception:
                log.exception("Не удалось остановить pid %s", stop["pid"])
            append_audit(
                self.data_dir,
                "process",
                f"pid {stop['pid']} порт {stop['port']}: {stop['reason']}",
                "система",
            )
        self._process_rows = result["rows"]
        self._process_banner = (
            "Убраны лишние процессы: " + ", ".join(f"{item['role']} pid {item['pid']}" for item in result["stops"])
            if result["stops"]
            else ""
        )
        own = self.node.settings.node_id if self.node is not None else "coordinator"
        views = getattr(self, "_process_views", None)
        if not isinstance(views, dict):
            views = {}
            self._process_views = views
        views[own] = {"rows": self._process_rows, "banner": self._process_banner}
        return result

    def _live_pids(self) -> set[int]:
        found: set[int] = set()
        if self.engine is not None and self.engine.pid():
            found.add(int(self.engine.pid()))
        node = self.node
        if node is not None and getattr(node, "_process", None) is not None and node._process.pid():
            found.add(int(node._process.pid()))
            for item in (getattr(node, "_aux", {}) or {}).values():
                process = item.get("process") if isinstance(item, dict) else None
                if process is not None and process.pid():
                    found.add(int(process.pid()))
        for process in (getattr(self, "_slot_processes", {}) or {}).values():
            if process is not None and process.pid():
                found.add(int(process.pid()))
        return found

    def _reap_engine_leftovers(self, *, keep_aux: bool) -> None:
        """Добивает llama-server основной модели, если ссылка на процесс уже потеряна."""

        from fast_aggregation.runtime.processes import process_executables
        from fast_aggregation.runtime.supervisor import snapshot_processes

        protected = set()
        node = self.node
        if keep_aux and node is not None:
            for item in (getattr(node, "_aux", {}) or {}).values():
                process = item.get("process") if isinstance(item, dict) else None
                if process is not None and process.pid():
                    protected.add(int(process.pid()))
        engine_ports = {int(self.engine_port or 0), int(self.engine_port or 0) + 100, int(getattr(self, "_traffic_port", 0) or 0)}
        engine_ports.discard(0)
        last = getattr(self, "_last_engine_pid", None)
        roots = [self.data_dir / "runtimes"]
        node_data = getattr(getattr(node, "settings", None), "data_dir", None) if node is not None else None
        if node_data:
            roots.append(Path(node_data) / "runtimes")
        seen = []
        try:
            seen = snapshot_processes()
        except Exception:
            seen = []
        targets: set[int] = set()
        for item in seen:
            pid = int(item.get("pid") or 0)
            if pid <= 0 or pid in protected:
                continue
            exe = Path(str(item.get("exe") or ""))
            name = exe.name.lower()
            if name not in {"llama-server", "llama-server.exe"}:
                continue
            if not any(self._path_under(exe, root) for root in roots):
                continue
            argv = [str(part) for part in (item.get("argv") or [])]
            blob = " ".join(argv).lower()
            if "--embedding" in argv or "--rerank" in blob or "--reranking" in blob:
                continue
            ports = {int(port) for port in (item.get("ports") or []) if int(port or 0)}
            if "--rpc" in argv or ports & engine_ports or (last and pid == int(last)):
                targets.add(pid)
        if last and self._pid_is_our_llama(int(last)):
            targets.add(int(last))
        if not seen:
            try:
                for pid, exe in process_executables():
                    path = Path(exe)
                    if path.name.lower() in {"llama-server", "llama-server.exe"} and pid not in protected:
                        if last and int(pid) == int(last) and any(self._path_under(path, root) for root in roots):
                            targets.add(int(pid))
            except Exception:
                pass
        for pid in targets:
            if pid in protected:
                continue
            if self._pid_is_our_llama(pid):
                kill_process_tree(pid)

    def _run_repair(self, action: dict, *, legacy_root: Path) -> str:
        kind = action["kind"]
        if kind == "reap":
            return "остановлены процессы из runtimes"
        if kind == "delete_zip_dir":
            from fast_aggregation.recovery import remove_legacy_extract_dirs

            removed = remove_legacy_extract_dirs(legacy_root)
            return ", ".join(removed) or "папок нет"
        if kind == "defer_fetch":
            return action.get("hint") or ""
        if kind == "fetch_runtime":
            from fast_aggregation.runtime.downloads import fetch_required_runtimes

            saved = fetch_required_runtimes(
                self.data_dir / "runtimes",
                self.release,
                platform.system(),
                normalize_arch(platform.machine()),
                include_server=True,
                rpc_backend=None,
                cuda_build=None,
            )
            return " ".join(path.name for path in saved)
        if kind in {"refresh_trust", "restart_engine", "restart_rpc", "free_our_vram"}:
            if kind == "refresh_trust":
                for spec in (getattr(self, "_roles", {}) or {}).values():
                    if spec.get("status") == "failed" and _certificate_error(str(spec.get("error") or "")):
                        spec["status"] = "assigned"
                        spec["state"] = "assigned"
                return "доверие обновлено, роль повторится на следующем опросе"
            self.restore_once()
            return "модель и роли запрошены снова"
        if kind == "advise_vram":
            return action.get("hint") or ""
        return kind

    def _poll_once(self) -> None:
        from fast_aggregation.recovery import link_failure_kind, solo_mode

        if self.phase == "running":
            self._retry_on_return = False
        self._watch_local_address()
        self._rewrite_local_role_hosts()
        if self.node is not None:
            self.node.refresh_resources()
            self.publish_local()
            self.registry.expire(keep={self.node.settings.node_id})
        else:
            self.registry.expire()
        self._watchdog()
        self._maybe_run_scheduled_prepare()
        try:
            self._maybe_probe_roles()
        except Exception:
            log.exception("Живая проверка ролей не выполнена")
        try:
            from fast_aggregation.coordinator.live import record_metrics

            record_metrics(self)
        except Exception:
            log.exception("Не удалось записать график")
        try:
            from fast_aggregation.cluster.v11 import tick_idle

            tick_idle(self)
        except Exception:
            log.exception("Не удалось проверить простой")
        solo = solo_mode(self.link_mode())
        for node in self.registry.cluster_nodes():
            if self._is_self_node(node):
                continue
            if not node.host or not node.http_port:
                continue
            if solo:
                self.registry.mark_unavailable(node.node_id, "недоступен, нет сети")
                self._sync_replica_link(node.node_id, False)
                continue
            try:
                payload = self.client.fetch(node.host, node.http_port)
            except FastAggError as exc:
                message = str(exc)
                reason = self._reach_reason(node.host, node.http_port, message)
                shown = reason.get("text") or message
                self.registry.mark_error(node.node_id, shown)
                self.registry.upsert_details(node.node_id, reach=reason, seen=False)
                if reason.get("code") == "network":
                    self.wake_node(node.node_id, automatic=True)
                tracked = self.registry.get(node.node_id)
                if tracked is not None and tracked.resources is None:
                    self.registry.upsert_details(node.node_id, resource_error=shown, seen=False)
                if link_failure_kind(message) == "unavailable" and not node.online:
                    self.registry.mark_unavailable(node.node_id, "недоступен")
                    self._sync_replica_link(node.node_id, False)
                continue
            except Exception as exc:
                message = f"Нет связи с узлом {node.host}:{node.http_port}: {exc}"
                self.registry.mark_error(node.node_id, message)
                continue
            tracked = self.registry.get(node.node_id)
            previous_error = (tracked.last_error if tracked is not None else "") or ""
            was_down = previous_error.startswith("недоступен") or not node.online
            manual = node.source == "manual"
            payload["advertise_host"] = node.host
            payload["http_port"] = node.http_port
            self.apply_payload(payload, manual=manual)
            self.registry.mark_error(node.node_id, "")
            self.registry.upsert_details(node.node_id, reach={}, seen=False)
            self._sync_replica_link(node.node_id, True)
            if was_down:
                self._resume_after_node(node.name)
            self._poll_ticks += 1
            self.reconcile_adapter()
            measurer = getattr(self.client, "measure", None)
            busy = self.phase in {"starting", "stopping"} or self.generation_queue().busy or str((self.deploy or {}).get("stage") or "") in {"load", "rpc", "unpack"}
            if measurer and self._poll_ticks % 20 == 0 and not busy:
                try:
                    sample = measurer(node.host, node.http_port)
                    from fast_aggregation.cluster.launch_extras import median_mbps

                    bucket = getattr(self, "_bw_samples", None)
                    if not isinstance(bucket, dict):
                        bucket = {}
                        self._bw_samples = bucket
                    series = list(bucket.get(node.node_id) or [])
                    series.append(float(sample["bandwidth_mbps"]))
                    bucket[node.node_id] = series[-7:]
                    notes = getattr(self, "_net_notes", None)
                    if not isinstance(notes, dict):
                        notes = {}
                        self._net_notes = notes
                    current = dict(notes.get(node.node_id) or {})
                    current["health_ms"] = sample.get("health_ms")
                    current["download_mbps"] = median_mbps(bucket[node.node_id])
                    notes[node.node_id] = current
                    self.registry.upsert_details(
                        node.node_id,
                        bandwidth_mbps=median_mbps(bucket[node.node_id]),
                        seen=False,
                    )
                except (FastAggError, OSError, TypeError, KeyError):
                    pass
        if time.time() - float(getattr(self, "_status_probe_at", 0) or 0) >= 12 and self.phase not in {"starting", "stopping"}:
            self._status_probe_at = time.time()
            self._spawn("cluster-status", self._refresh_cluster_probes)
        self._note_stable_running()
        self._spawn("aux", self.reconcile_aux)
        if self._degrade_pending():
            self._spawn("degrade", self._run_degrade_once)
        try:
            self.recover_once()
        except Exception:
            log.exception("Автоисправление остановилось и будет повторено позже")

    def _degrade_pending(self) -> bool:
        if self.phase != "running" or self.plan is None or not self._launch:
            return False
        if getattr(self, "_degrade_once", False):
            return False
        if time.monotonic() < self._degrade_not_before:
            return False
        return bool(self._confirmed_shed())

    def _confirmed_shed(self) -> list[tuple[str, str]]:
        own = self.node.settings.node_id if self.node is not None else ""
        rough = shed_reasons(self.plan, self.registry.cluster_nodes(), local_id=own, local_names=self._self_names())
        confirmed = []
        for node_id, reason in rough:
            tracked = self.registry.get(node_id)
            if tracked is not None and self._remote_port_down(tracked):
                confirmed.append((node_id, reason))
        return confirmed

    def _run_degrade_once(self) -> None:
        """Один перезапуск, если из плана пропал чужой узел. Роли и свой узел модель не гасят."""

        if getattr(self, "_degrade_once", False) or self.phase != "running":
            return
        if self._work_busy():
            self._defer_model_change()
            return
        reasons = self._confirmed_shed()
        if not reasons:
            return
        self._degrade_once = True
        self._degrade_not_before = time.monotonic() + 20
        self._restarts += 1
        message = "; ".join(reason for _node_id, reason in reasons)
        launch = dict(self._launch or {})
        self._restart_llm(launch, reason=f"узел плана недоступен: {message}")
        if self.plan is not None:
            self.plan.warnings.append("Один перезапуск из-за узла плана: " + message)

    def _maybe_degrade(self) -> None:
        if self._degrade_pending():
            self._run_degrade_once()


def _discrete_gpu(gpus: list) -> dict:
    """Видеокарта для шапки: дискретная NVIDIA, а не пустой Intel UHD в начале списка."""

    rows = [gpu for gpu in gpus or [] if isinstance(gpu, dict)]
    nvidia = [
        gpu
        for gpu in rows
        if str(gpu.get("vendor") or "").lower() == "nvidia" and int(gpu.get("vram_total_mb") or 0) > 0
    ]
    if nvidia:
        return max(nvidia, key=lambda gpu: int(gpu.get("vram_total_mb") or 0))
    usable = [gpu for gpu in rows if int(gpu.get("vram_total_mb") or 0) > 0]
    if usable:
        return usable[0]
    return rows[0] if rows else {}


def _aux_gguf_name(name: str) -> bool:
    from fast_aggregation.cluster.roles import SUGGESTED_ROLES

    lowered = (name or "").lower()
    return any(str(item.get("gguf") or "").lower() == lowered for item in SUGGESTED_ROLES.values())


def _model_preference(path: Path, preferred: Path | None) -> tuple:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    rank = 1
    if preferred is not None and (resolved == preferred or preferred in resolved.parents):
        rank = 0
    return (rank, str(resolved))


def _tcp_open(host: str, port: int, timeout: float = 2) -> bool:
    import socket

    if not host or port <= 0:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def pairing_qr_svg(uri: str) -> str:
    """Чёрные модули на белом квадрате с тихой зоной в 4 модуля."""

    import segno

    code = segno.make(uri, error="m")
    modules = code.symbol_size(scale=1, border=0)[0]
    span = modules + 8
    scale = 4
    for candidate in range(8, 1, -1):
        size = span * candidate
        if 220 <= size <= 260:
            scale = candidate
            break
    return code.svg_inline(scale=scale, border=4, dark="#000", light="#fff")


def _halt(process, *, force: bool) -> None:
    pid = process.pid() if hasattr(process, "pid") else None
    try:
        if force and hasattr(process, "kill"):
            process.kill()
        else:
            process.stop()
    except Exception:
        if pid:
            try:
                import psutil

                failed_name = Path(psutil.Process(int(pid)).name() or "").name.lower()
            except Exception:
                failed_name = ""
            if failed_name in {"llama-server", "llama-server.exe"}:
                kill_process_tree(int(pid))
    still = False
    try:
        still = bool(process.running())
    except Exception:
        still = False
    if pid and still:
        try:
            import psutil

            name = Path(psutil.Process(int(pid)).name() or "").name.lower()
        except Exception:
            name = ""
        if name in {"llama-server", "llama-server.exe"} and pid_alive(int(pid)):
            kill_process_tree(int(pid))


def _persisted_role(spec: dict | None) -> dict | None:
    if not spec or not spec.get("node_id"):
        return None
    keys = (
        "role",
        "node_id",
        "host",
        "model_path",
        "port",
        "need_mb",
        "argv",
        "gguf",
        "embedding_model_id",
        "node",
        "node_label",
        "model",
        "device",
        "placement",
        "placement_reason",
        "n_ctx",
        "n_batch",
        "n_ubatch",
        "pin",
    )
    return {key: spec.get(key) for key in keys}


def _node_free_mb(node) -> int:
    resources = node.resources
    if resources is None:
        return 0
    free = int(resources.ram_available_mb or 0)
    for gpu in resources.gpus:
        if gpu.vram_free_mb is not None:
            free = max(free, int(gpu.vram_free_mb))
    return free


class _RetryFit(Exception):
    def __init__(self, cache: str, ctx: int, cpu: bool, reason: str) -> None:
        self.cache = cache
        self.ctx = int(ctx or 0)
        self.cpu = bool(cpu)
        self.reason = reason


def _slow_aux_response(text: str) -> bool:
    """Медленный ответ уже установленного соединения. Таймаут соединения сюда не входит."""

    lowered = (text or "").lower()
    if "соединения" in lowered or "10061" in lowered or "connection refused" in lowered:
        return False
    return any(marker in lowered for marker in ("не отвечает (таймаут)", "timed out", "timeout"))


def _connect_timeout(text: str) -> bool:
    lowered = (text or "").lower()
    return "таймаут соединения" in lowered or "10060" in lowered or "10061" in lowered


def _node_excluded(node) -> bool:
    limits = getattr(node, "limits", None)
    return bool(limits is not None and getattr(limits, "excluded", False))


def _certificate_error(text: str) -> bool:
    lowered = text.lower()
    return "certificate_verify_failed" in lowered or "certificate verify failed" in lowered


def _missing_model_text(text: str) -> bool:
    lowered = text.lower()
    return "no such file" in lowered or "failed to open gguf" in lowered or "файл модели не найден" in lowered


def _gpu_runtime_failure(text: str) -> bool:
    if _missing_model_text(text):
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in ("out of memory", "oom", "cuda", "не открыл", "health"))


def _client_http_error(text: str) -> bool:
    """Ответ узла 4xx — параметры запроса неверны, бесконечно повторять бессмысленно."""

    return re.search(r"ответил 4\d\d\b", text) is not None


def _public_state(spec: dict) -> str:
    status = str(spec.get("status") or "")
    if status == "up":
        return "available"
    if status in {"replacing", "starting"}:
        return "starting"
    if status in {"failed", "down"}:
        return "failed"
    explicit = str(spec.get("state") or "")
    if explicit in {"assigned", "starting", "available", "failed"}:
        return explicit
    return "assigned"


def _role_public(spec: dict | None) -> dict:
    if not spec:
        return {
            "state": "assigned",
            "error": None,
            "model": None,
            "node": None,
            "available": False,
            "replacing": False,
            "detail": "роль не назначена",
        }
    state = _public_state(spec)
    path = str(spec.get("model_path") or "")
    model = Path(path).name if path else spec.get("model") or spec.get("gguf")
    error = spec.get("error")
    if error in ("", None) and state == "failed":
        error = spec.get("detail") or None
    if error == "":
        error = None
    status = spec.get("status") or ("up" if state == "available" else "assigned")
    return {
        "state": state,
        "error": error,
        "model": model,
        "node": spec.get("node_id") or spec.get("node"),
        "node_name": spec.get("node_label") or "",
        "available": state == "available",
        "replacing": bool(spec.get("replacing")),
        "status": status,
        "node_id": spec.get("node_id"),
        "port": spec.get("port"),
        "embedding_model_id": spec.get("embedding_model_id"),
        "gguf": spec.get("gguf"),
        "quant": spec.get("quant"),
        "dim": spec.get("dim"),
        "detail": spec.get("detail") or "",
        "n_ctx": spec.get("n_ctx"),
        "n_batch": spec.get("n_batch"),
        "n_ubatch": spec.get("n_ubatch"),
        "device": spec.get("device"),
        "placement": spec.get("placement"),
        "placement_reason": spec.get("placement_reason"),
    }


def _unreadable_model(path: Path, exc: BaseException) -> dict:
    size = None
    try:
        if path.is_file():
            size = round(path.stat().st_size / (1024 * 1024), 1)
    except OSError:
        size = None
    return {
        "path": str(path),
        "name": path.name,
        "size_mib": size,
        "need_mib": None,
        "weight_mib": None,
        "kv_mib": None,
        "note": f"Заголовок не прочитан: {exc}",
        "fits": False,
        "error": str(exc),
        "plan": None,
    }


def parse_address(value: str) -> tuple[str, int]:
    text = value.strip()
    if not text:
        raise FastAggError("Пустой адрес узла")
    if "://" in text:
        parsed = urllib.parse.urlparse(text)
        host = parsed.hostname
        port = parsed.port
    elif text.count(":") == 1:
        host, _, port_text = text.partition(":")
        try:
            port = int(port_text)
        except ValueError as exc:
            raise FastAggError("Порт в адресе должен быть числом") from exc
    else:
        raise FastAggError("Адрес нужен в виде host:port")
    if not host or port is None or not (1 <= port <= 65535):
        raise FastAggError("Адрес нужен в виде host:port")
    return host, port


def _read_log_tail(path: Path, limit: int = 200) -> list[str]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return lines[-limit:]


def _default_process(argv: list[str], cwd: Path | None, log_path: Path) -> ManagedProcess:
    return ManagedProcess(argv, cwd=cwd, log_path=log_path)


def _ocr_binary(service) -> Path | None:
    root = service.data_dir / "tesseract"
    names = ("tesseract.exe", "tesseract")
    if not root.is_dir():
        return None
    for name in names:
        direct = root / name
        if direct.is_file():
            return direct
    for name in names:
        found = next(root.rglob(name), None)
        if found is not None and found.is_file():
            return found
    return None
