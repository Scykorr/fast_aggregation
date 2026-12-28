"""Состояние одного устройства: снимок ресурсов и процесс RPC."""

from __future__ import annotations

import os
import platform
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fast_aggregation.version import full_version
from fast_aggregation.cluster.planner import choose_backend
from fast_aggregation.constants import DEFAULT_LLAMA_RELEASE, SOFTWARE
from fast_aggregation.errors import FastAggError, RuntimeError_
from fast_aggregation.models import Announce, MachineResources
from fast_aggregation.resources.probe import apply_vram_override, probe_machine
from fast_aggregation.runtime.commands import rpc_server_argv
from fast_aggregation.runtime.downloads import ensure_runtime, executable
from fast_aggregation.runtime.ports import wait_for_port
from fast_aggregation.runtime.processes import ManagedProcess

Prober = Callable[[], MachineResources]
RuntimeFetcher = Callable[[str, str], Path]
ProcessFactory = Callable[[list[str], Path | None, Path], ManagedProcess]
PortReady = Callable[[int], bool]


@dataclass
class NodeSettings:
    node_id: str
    name: str
    http_port: int
    rpc_port: int
    advertise_host: str
    data_dir: Path
    preferred_backend: str = "auto"
    vram_override_mb: int | None = None
    max_vram_mb: int | None = None
    cuda_build: str | None = None
    release: str = ""
    runtime_mirror: str | None = None
    allow_download: bool = False
    bind_host: str = ""
    include_server_runtime: bool = False


class NodeService:
    def __init__(
        self,
        settings: NodeSettings,
        *,
        prober: Prober | None = None,
        runtime_fetcher: RuntimeFetcher | None = None,
        process_factory: ProcessFactory | None = None,
        port_ready: PortReady | None = None,
    ) -> None:
        self.settings = settings
        self._prober = prober
        self._runtime_fetcher = runtime_fetcher
        self._process_factory = process_factory or _default_process
        self._port_ready = port_ready
        self._lock = threading.Lock()
        self._process: ManagedProcess | None = None
        self._deep_probe = prober is None
        self.rpc_backend: str | None = None
        self.rpc_error: str | None = None
        self.rpc_mem_warning: str | None = None
        self.cuda_build_used: str | None = None
        self.cuda_reason: str | None = None
        self.probe_error = ""
        self._announce: Announce | None = None
        self._maintain: threading.Thread | None = None
        self._aux: dict[str, dict] = {}
        self._load_local_settings()
        self.resources = self.refresh_resources()
        try:
            from fast_aggregation.runtime.processes import reap_orphaned_servers

            reap_orphaned_servers(self.settings.data_dir / "runtimes", pid_file=self.settings.data_dir / "servers.pids")
        except Exception:
            pass

    def refresh_resources(self, *, force: bool = False) -> MachineResources:
        if not force and time.time() - float(getattr(self, "_resources_at", 0) or 0) < 12 and getattr(self, "resources", None) is not None:
            return self.resources
        try:
            if self._prober is not None:
                resources = self._prober()
            else:
                resources = probe_machine(deep_vulkan=self._deep_probe)
                self._deep_probe = False
        except Exception as exc:
            self.probe_error = f"снимок ресурсов: {exc}"
            if not hasattr(self, "resources"):
                self.resources = _empty_resources()
            self._touch_announce()
            return self.resources
        apply_vram_override(resources, self.settings.vram_override_mb)
        self.resources = resources
        self._resources_at = time.time()
        self.probe_error = _probe_error(resources)
        self._touch_announce()
        return resources

    def attach_announce(self, announce: Announce) -> None:
        self._announce = announce
        self._touch_announce()

    def _note_server_pid(self, process) -> None:
        from fast_aggregation.runtime.processes import remember_server_pid

        pid = process.pid() if process is not None and hasattr(process, "pid") else None
        if not pid:
            return
        try:
            remember_server_pid(self.settings.data_dir, int(pid))
        except (OSError, TypeError, ValueError):
            pass

    def ensure_listen_firewall(self) -> dict:
        if getattr(self, "_firewall_checked", False):
            return {"ok": True, "banner": getattr(self, "firewall_banner", "") or ""}
        self._firewall_checked = True
        from fast_aggregation.node.firewall import ensure_firewall_rules

        result = ensure_firewall_rules()
        self.firewall_banner = str(result.get("banner") or "")
        return result

    def start_maintenance(self) -> None:
        """Обновляет снимок и поднимает ggml-rpc-server, если его нет."""

        self.ensure_listen_firewall()
        if self._maintain is not None:
            return
        stop = threading.Event()
        self._maintain_stop = stop

        def loop() -> None:
            stop.wait(1)
            while not stop.is_set():
                try:
                    self.refresh_resources()
                    self.ensure_rpc_once()
                    if not callable(getattr(self, "_supervisor_delegate", None)):
                        self.supervise_once()
                except Exception as exc:
                    self.rpc_error = str(exc)
                    self._touch_announce()
                stop.wait(30)

        self._maintain = threading.Thread(target=loop, name="fa-node-maintain", daemon=True)
        self._maintain.start()

    def ensure_rpc_once(self, *, online: bool | None = None) -> None:
        process = self._process
        if process is not None and process.running():
            self.rpc_error = None
            self._touch_announce()
            return
        if not _has_nvidia(self.resources):
            self.rpc_error = "GPU не найден, ggml-rpc-server не запущен"
            self._touch_announce()
            return
        if online is None:
            from fast_aggregation.recovery import internet_open

            online = internet_open(timeout=1.5)
        release = self.settings.release or DEFAULT_LLAMA_RELEASE
        previous = self.settings.allow_download
        if online:
            self.settings.allow_download = True
        try:
            self.start_rpc(release, "cuda")
        except Exception as exc:
            text = str(exc)
            if not online and _missing_runtime(text):
                self.rpc_error = f"нет CUDA runtime {release}, сеть недоступна — скачивание отложено"
            else:
                self.rpc_error = text
        finally:
            self.settings.allow_download = previous
            self._touch_announce()

    def _touch_announce(self) -> None:
        announce = self._announce
        if announce is None:
            return
        process = self._process
        running = bool(process and process.running())
        announce.resources = _announce_resources(self.resources)
        announce.resource_error = self.probe_error
        announce.rpc_running = running
        announce.rpc_error = self.rpc_error or ""
        announce.rpc_pid = process.pid() if running and process is not None else None
        announce.http_scheme = "http"

    def announce(self) -> Announce:
        process = self._process
        running = bool(process and process.running())
        return Announce(
            node_id=self.settings.node_id,
            name=self.settings.name,
            advertise_host=self.settings.advertise_host,
            http_port=self.settings.http_port,
            rpc_port=self.settings.rpc_port,
            os_name=self.resources.os_name,
            arch=self.resources.arch,
            preferred_backend=self.settings.preferred_backend,
            software=SOFTWARE,
            version=full_version(),
            resources=_announce_resources(self.resources),
            resource_error=self.probe_error,
            rpc_running=running,
            rpc_error=self.rpc_error or "",
            rpc_pid=process.pid() if running and process is not None else None,
            http_scheme="http",
            max_vram_mb=self.settings.max_vram_mb,
        )

    def describe(self) -> dict:
        process = self._process
        running = bool(process and process.running())
        return {
            "node_id": self.settings.node_id,
            "name": self.settings.name,
            "software": SOFTWARE,
            "version": full_version(),
            "advertise_host": self.settings.advertise_host,
            "http_port": self.settings.http_port,
            "rpc_port": self.settings.rpc_port,
            "hostname": platform.node() or self.settings.name,
            "mac": _local_mac(),
            "preferred_backend": self.settings.preferred_backend,
            "resources": self.resources.to_dict(),
            "probe_error": self.probe_error,
            "max_vram_mb": self.settings.max_vram_mb,
            "rpc": {
                "running": running,
                "backend": self.rpc_backend,
                "port": self.settings.rpc_port,
                "pid": process.pid() if running and process is not None else None,
                "cuda_build": self.cuda_build_used,
                "cuda_reason": self.cuda_reason,
                "error": self.rpc_error,
                "mem_warning": self.rpc_mem_warning,
                "log_tail": process.tail(40) if process else [],
            },
            "rpc_cache": self.rpc_cache_public(),
            "firewall_banner": getattr(self, "firewall_banner", "") or "",
            "processes": list(getattr(self, "_process_rows", []) or []),
            "process_banner": getattr(self, "_process_banner", "") or "",
        }

    def process_view(self) -> dict:
        return {
            "processes": list(getattr(self, "_process_rows", []) or []),
            "process_banner": getattr(self, "_process_banner", "") or "",
        }

    def _expected_processes(self) -> list[dict]:
        rows: list[dict] = [{"role": "agent", "pid": os.getpid(), "port": int(self.settings.http_port or 0)}]
        for fixed in (11435, 18090, 47080):
            rows.append({"role": "agent", "pid": os.getpid(), "port": fixed})
        process = self._process
        if process is not None and process.running() and process.pid():
            rows.append({"role": "rpc", "pid": int(process.pid()), "port": int(self.settings.rpc_port or 0)})
        for role, item in (self._aux or {}).items():
            proc = item.get("process") if isinstance(item, dict) else None
            if proc is None or not proc.running() or not proc.pid():
                continue
            rows.append({"role": str(role), "pid": int(proc.pid()), "port": int(item.get("port") or 0)})
        return rows

    def supervise_once(self) -> dict:
        delegate = getattr(self, "_supervisor_delegate", None)
        if callable(delegate):
            return delegate()
        from fast_aggregation.cluster.v11 import append_audit
        from fast_aggregation.runtime.supervisor import reconcile_processes, snapshot_processes, supervisor_mode

        snapshot = getattr(self, "_process_snapshot", None)
        seen = snapshot() if callable(snapshot) else snapshot_processes()
        expected = self._expected_processes()
        result = reconcile_processes(
            expected,
            seen,
            roots=[self.settings.data_dir / "runtimes"],
            serving_pids={int(row["pid"]) for row in expected if row.get("role") == "rpc"},
            known_pids={int(row["pid"]) for row in expected},
            parent_pid=os.getpid(),
            mode=supervisor_mode(getattr(self, "_supervisor_mode", None)),
        )
        kill = getattr(self, "_process_kill", None)
        if kill is None:
            from fast_aggregation.runtime.processes import kill_process_tree

            kill = kill_process_tree
        for stop in result["stops"]:
            if int(stop["pid"]) == os.getpid():
                continue
            try:
                kill(int(stop["pid"]))
            except Exception:
                continue
            append_audit(
                self.settings.data_dir,
                "process",
                f"pid {stop['pid']} порт {stop['port']}: {stop['reason']}",
                "система",
            )
        self._process_rows = result["rows"]
        if result["stops"]:
            self._process_banner = "Убраны лишние процессы: " + ", ".join(
                f"{item['role']} pid {item['pid']}" for item in result["stops"]
            )
        else:
            self._process_banner = ""
        return result

    def rpc_cache_public(self) -> dict:
        from fast_aggregation.cluster.rpccache import cache_rpc_dir, drive_free_mb, folder_size_bytes, legacy_rpc_dir

        view = self._rpc_cache_resolved()
        folder = str(view.get("path") or "")
        rpc_dir = cache_rpc_dir(folder) if folder else legacy_rpc_dir()
        legacy = legacy_rpc_dir()
        return {
            "path": folder,
            "enabled": bool(view.get("enabled", True)),
            "source": view.get("source") or "",
            "free_mb": drive_free_mb(folder) if folder else None,
            "size_mb": round(folder_size_bytes(rpc_dir) / (1024 * 1024), 1),
            "legacy_mb": round(folder_size_bytes(legacy) / (1024 * 1024), 1),
        }

    def apply_rpc_cache(self, path: str, enabled: bool) -> dict:
        folder = (path or "").strip()
        if enabled and not folder:
            raise FastAggError("Укажите папку кэша или выключите кэш")
        self._write_rpc_cache({"path": folder, "enabled": bool(enabled), "source": "user"})
        self._applied_cache = None
        process = self._process
        if process is not None and process.running():
            release = self.settings.release or DEFAULT_LLAMA_RELEASE
            backend = self.rpc_backend
            self.stop_rpc()
            self.start_rpc(release, backend)
        return self.rpc_cache_public()

    def move_rpc_cache(self) -> dict:
        from fast_aggregation.cluster.rpccache import legacy_rpc_dir, move_rpc_cache

        view = self._rpc_cache_resolved()
        folder = str(view.get("path") or "").strip()
        if not folder:
            raise FastAggError("Сначала сохраните папку кэша RPC")
        result = move_rpc_cache(legacy_rpc_dir(), folder)
        result["cache"] = self.rpc_cache_public()
        return result

    def clear_rpc_cache(self) -> dict:
        from fast_aggregation.cluster.rpccache import clear_rpc_cache

        view = self._rpc_cache_resolved()
        folder = str(view.get("path") or "").strip()
        if not folder:
            raise FastAggError("Сначала сохраните папку кэша RPC")
        result = clear_rpc_cache(folder)
        result["cache"] = self.rpc_cache_public()
        return result

    def _rpc_cache_resolved(self) -> dict:
        saved = self._read_rpc_cache()
        from fast_aggregation.cluster.rpccache import list_fixed_drives, resolve_cache

        resolved = resolve_cache(
            saved,
            os.environ.get("LLAMA_CACHE") or "",
            list_fixed_drives(),
            self.resources.os_name,
        )
        if not str(resolved.get("path") or "").strip():
            resolved = {
                "path": str(self.settings.data_dir / "rpc-cache"),
                "enabled": bool(resolved.get("enabled", True)),
                "source": resolved.get("source") or "auto",
            }
        if saved is None:
            self._write_rpc_cache(resolved)
        return resolved

    def _read_rpc_cache(self) -> dict | None:
        import json

        path = self.settings.data_dir / "rpc-cache.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _write_rpc_cache(self, payload: dict) -> None:
        import json

        path = self.settings.data_dir / "rpc-cache.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "path": payload.get("path") or "",
                    "enabled": bool(payload.get("enabled", True)),
                    "source": payload.get("source") or "auto",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def _stamp_llama_env(self, process) -> None:
        view = self._rpc_cache_resolved()
        folder = str(view.get("path") or "").strip()
        if not folder or not hasattr(process, "env"):
            return
        try:
            Path(folder).mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise FastAggError(f"Не удалось создать папку кэша {folder}: {exc}") from exc
        current = dict(process.env or {})
        current["LLAMA_CACHE"] = folder
        process.env = current

    def start_rpc(
        self,
        release: str,
        backend: str | None = None,
        cache: bool = True,
        mem_mb: int | None = None,
    ) -> dict:
        with self._lock:
            self.refresh_resources()
            chosen = choose_backend(
                self.resources,
                backend or self.settings.preferred_backend,
                self.resources.os_name,
            )
            view = self._rpc_cache_resolved()
            use_cache = bool(view.get("enabled", True)) and bool(cache)
            wanted_mem = self._resolve_rpc_mem(mem_mb)
            signature = (use_cache, str(view.get("path") or ""), wanted_mem)
            adopted = False
            if use_cache:
                from fast_aggregation.cluster.rpccache import maybe_adopt_legacy_cache

                try:
                    adopted = maybe_adopt_legacy_cache(str(view.get("path") or "")) is not None
                except OSError as exc:
                    self.rpc_error = f"Старый кэш RPC не перенесён: {exc}"
            process = self._process
            if (
                process is not None
                and process.running()
                and not adopted
                and (self.rpc_backend or "").lower() == chosen
                and getattr(self, "_applied_cache", None) == signature
            ):
                self.rpc_error = None
                self._touch_announce()
                return self.describe()["rpc"]
            cuda_build = self._resolve_cuda_build(chosen)
            cpu_note = ""
            try:
                folder = self._fetch_runtime(release, chosen, cuda_build)
            except RuntimeError_ as exc:
                if chosen == "cuda" and _missing_runtime(str(exc)):
                    cpu_note = (
                        "Архив CUDA llama.cpp не найден. Узел работает на CPU. "
                        "Уже лежащие сборки CUDA в профиле не удаляются."
                    )
                    chosen = "cpu"
                    folder = self._fetch_runtime(release, "cpu", None)
                else:
                    raise
            binary = executable(folder, self.resources.os_name, "rpc")
            self._stop_locked()
            log_path = self.settings.data_dir / "logs" / "rpc-server.log"
            host = self.settings.bind_host or "127.0.0.1"
            if host == "0.0.0.0":
                host = "127.0.0.1"
            mem_flag, mem_warning = self._rpc_mem_argv(binary, wanted_mem)
            self.rpc_mem_warning = mem_warning
            argv = rpc_server_argv(
                binary,
                host=host,
                port=self.settings.rpc_port,
                cache=use_cache,
                mem_mb=mem_flag,
            )
            try:
                self.supervise_once()
            except Exception:
                pass
            process = self._process_factory(argv, binary.parent, log_path)
            self._stamp_llama_env(process)
            process.start()
            self._process = process
            self._note_server_pid(process)
            if not self._probe_port(self.settings.rpc_port, host):
                tail_lines = process.tail(30)
                tail = "\n".join(tail_lines)
                logged = endpoint_from_log(tail_lines)
                seen = logged or f"{host}:{self.settings.rpc_port}"
                self.rpc_error = (
                    f"ggml-rpc-server не открыл {host}:{self.settings.rpc_port}. "
                    f"В журнале endpoint: {seen}. " + tail
                )
                code = process.exit_code()
                self._stop_locked()
                suffix = f" Код выхода: {code}." if code not in (None, 0) else ""
                raise RuntimeError_(self.rpc_error + suffix)
            # Порт мог быть занят чужим процессом: наш сервер тогда падает
            # сразу после старта, а проверка порта всё равно успешна.
            deadline = time.monotonic() + 0.8
            while time.monotonic() < deadline and process.running() and not _rpc_failed(process.tail(40)):
                time.sleep(0.1)
            if not process.running() or _rpc_failed(process.tail(40)):
                tail = "\n".join(process.tail(40))
                code = process.exit_code()
                self.rpc_error = "ggml-rpc-server не удержался на порту. " + tail
                self._stop_locked()
                suffix = f" Код выхода: {code}." if code not in (None, 0) else ""
                raise RuntimeError_(self.rpc_error + suffix)
            self.rpc_backend = chosen
            self.rpc_error = cpu_note or None
            self._applied_cache = signature
            self._touch_announce()
            return self.describe()["rpc"]

    def model_exists(self, path: str) -> dict:
        file = Path(path)
        return {"present": file.is_file(), "path": str(file)}

    def start_aux(self, role: str, model_path: str, port: int, extra_args: list[str]) -> dict:
        # -ngl 0 — CPU-сборка. -ngl > 0 — CUDA. «auto» в resolve_asset нет.
        if not Path(model_path).is_file():
            raise FastAggError(f"Файл модели не найден на этом узле: {model_path}")
        args = list(extra_args)
        ngl = _ngl_value(args)
        if ngl is None:
            args.extend(["-ngl", "0"])
            ngl = 0
        backend = "cpu" if ngl == 0 else "cuda"
        folder = self._fetch_runtime(self.settings.release or "b12359", backend, role="server")
        binary = executable(folder, self.resources.os_name, "server")
        host = self.settings.bind_host or "127.0.0.1"
        if host == "0.0.0.0":
            host = "127.0.0.1"
        self.ensure_listen_firewall()
        self.stop_aux(role)
        try:
            self.supervise_once()
        except Exception:
            pass
        from fast_aggregation.bindpick import exclusive_bind_free

        log_path = self.settings.data_dir / "logs" / f"aux-{role}.log"
        last_error = ""
        for candidate in range(int(port or 0), int(port or 0) + 20):
            if not exclusive_bind_free(candidate, host):
                last_error = f"Порт {host}:{candidate} уже занят другим процессом"
                continue
            argv = [str(binary), "--host", host, "--port", str(candidate), "--model", model_path, *args]
            process = self._process_factory(argv, binary.parent, log_path)
            self._stamp_llama_env(process)
            process.start()
            self._note_server_pid(process)
            if self._probe_port(candidate, host):
                self._aux[role] = {"process": process, "port": candidate, "model": model_path, "running": True}
                return {"role": role, "port": candidate, "running": True, "model": model_path}
            tail = "\n".join(process.tail(40))
            code = process.exit_code()
            process.stop()
            last_error = f"llama-server роли {role} не открыл {host}:{candidate}. {tail}".rstrip()
            if code is None:
                raise RuntimeError_(last_error)
        raise RuntimeError_(last_error or f"llama-server роли {role} не открыл порт")

    def model_file(self, name: str) -> Path:
        safe = Path(name).name
        return self.settings.data_dir / "models" / safe

    def weight_present(self, name: str, size: int, fingerprint: str) -> dict:
        from fast_aggregation.cluster.bench import file_fingerprint

        path = self.model_file(name)
        if not path.is_file() or path.stat().st_size != int(size or 0):
            return {"present": False, "path": str(path)}
        got = file_fingerprint(path)
        return {"present": bool(fingerprint) and got == fingerprint, "path": str(path), "fingerprint": got}

    def model_status(self, name: str, size: int, sha256: str) -> dict:
        from fast_aggregation.cluster.replicas import file_sha256, should_copy

        path = self.model_file(name)
        remote_size = path.stat().st_size if path.is_file() else None
        remote_hash = file_sha256(path) if path.is_file() else None
        present = path.is_file() and not should_copy(size, sha256, remote_size, remote_hash)
        return {"present": present, "path": str(path), "size": remote_size, "sha256": remote_hash}

    def open_model_partial(self, name: str) -> Path:
        path = self.model_file(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        legacy = path.with_name(path.name + ".partial")
        if legacy.is_file() and not partial.is_file():
            return legacy
        return partial

    def finish_model_upload(self, name: str, partial: Path, sha256: str) -> dict:
        from fast_aggregation.cluster.replicas import file_sha256

        digest = file_sha256(partial)
        if sha256 and digest.lower() != sha256.lower():
            partial.unlink(missing_ok=True)
            raise RuntimeError_(f"Контрольная сумма {name} не сошлась")
        path = self.model_file(name)
        partial.replace(path)
        return {"present": True, "path": str(path), "size": path.stat().st_size, "sha256": digest}

    def save_model_bytes(self, name: str, payload: bytes, sha256: str) -> dict:
        import hashlib

        path = self.model_file(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(payload).hexdigest()
        if digest.lower() != sha256.lower():
            raise RuntimeError_(f"Контрольная сумма {name} не сошлась")
        temporary = path.with_suffix(path.suffix + ".partial")
        temporary.write_bytes(payload)
        temporary.replace(path)
        return {"present": True, "path": str(path), "size": len(payload), "sha256": digest}

    def start_replica(self, model_path: str, port: int) -> dict:
        backend = self.settings.preferred_backend or "cpu"
        if backend.strip().lower() in {"", "auto"}:
            backend = choose_backend(self.resources, "auto", self.resources.os_name)
        folder = self._fetch_runtime(self.settings.release or "b12359", backend, role="server")
        binary = executable(folder, self.resources.os_name, "server")
        host = self.settings.bind_host or "0.0.0.0"
        argv = [str(binary), "--host", host if host != "127.0.0.1" else "127.0.0.1", "--port", str(port), "--model", model_path]
        log_path = self.settings.data_dir / "logs" / "replica.log"
        previous = self._aux.pop("replica", None)
        if previous and previous.get("process") is not None:
            previous["process"].stop()
        process = self._process_factory(argv, binary.parent, log_path)
        self._stamp_llama_env(process)
        process.start()
        self._note_server_pid(process)
        self._aux["replica"] = {"process": process, "port": port, "model": model_path, "running": True}
        return {"port": port, "running": True, "model": model_path, "path": model_path}

    def stop_aux(self, role: str, *, force: bool = False) -> dict:
        item = self._aux.pop(role, None)
        if item and item.get("process") is not None:
            _halt(item["process"], force=force)
        return {"role": role, "running": False}

    def aux_status(self) -> dict:
        return {
            role: {"port": item["port"], "model": item["model"], "running": bool(item.get("process") and item["process"].running())}
            for role, item in self._aux.items()
        }

    def _probe_port(self, port: int, host: str) -> bool:
        if self._port_ready is None:
            return wait_for_port(port, timeout=25, host=host)
        try:
            return bool(self._port_ready(port, host))
        except TypeError:
            return bool(self._port_ready(port))

    def apply_program_update(self, url: str, sha256: str, token: str = "") -> dict:
        alive = getattr(self, "_update_thread", None)
        if alive is not None and alive.is_alive():
            return {"status": "accepted", "stage": (self._program_progress or {}).get("stage") or "download"}
        self._program_progress = {"stage": "accepted", "done": 0, "total": 0, "percent": 0}

        def work() -> None:
            try:
                self._apply_program_update_sync(url, sha256, token)
            except Exception as exc:
                self._program_progress = {"stage": "error", "detail": str(exc), "percent": 0}

        self._update_thread = threading.Thread(target=work, name="fa-node-update", daemon=True)
        self._update_thread.start()
        return {"status": "accepted"}

    def _apply_program_update_sync(self, url: str, sha256: str, token: str = "") -> dict:
        from fast_aggregation.cluster.fetchfile import download_resume
        from fast_aggregation.cluster.program_update import silent_install_argv
        from fast_aggregation.cluster.rollout import backup_machine, verify_sha256

        folder = self.settings.data_dir / "updates"
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / "fastagg-setup.exe"
        previous = folder / "previous.exe"
        if dest.is_file():
            previous.write_bytes(dest.read_bytes())
        self._program_progress = {"stage": "backup", "done": 0, "total": 0, "percent": 0}
        backup_machine(self.settings.data_dir, self.settings.data_dir / "backup" / "before-update")
        headers = {"Authorization": f"Bearer {token}"} if token else None

        def on_progress(done: int, total: int) -> None:
            percent = int(100 * done / total) if total else 0
            self._program_progress = {"stage": "download", "done": done, "total": total, "percent": percent}

        download_resume(url, dest, headers=headers, on_progress=on_progress)
        self._program_progress = {"stage": "sha256", "done": 0, "total": 0, "percent": 100}
        if sha256:
            verify_sha256(dest, sha256)
        linux = url.endswith(".tar.gz") or url.endswith(".sh") or (
            __import__("platform").system() != "Windows" and not url.lower().endswith(".exe")
        )
        if linux:
            from fast_aggregation.cluster.v11 import install_linux_bundle

            payload = folder / ("fastagg-node.tar.gz" if url.endswith(".tar.gz") else dest.name)
            if payload != dest and dest.is_file():
                payload.write_bytes(dest.read_bytes())
            self._program_progress = {"stage": "install", "done": 0, "total": 0, "percent": 100}
            installed = install_linux_bundle(
                payload if payload.is_file() else dest,
                self.settings.data_dir / "program",
                self.settings.data_dir,
                runner=getattr(self, "_linux_runner", None),
            )
            return {"status": "installing", "version": full_version(), "linux": installed}
        import subprocess

        self._program_progress = {"stage": "install", "done": 0, "total": 0, "percent": 100}
        subprocess.Popen(silent_install_argv(dest))
        return {"status": "installing", "version": full_version()}

    def read_logs(self, role: str, *, errors_only: bool = False) -> dict:
        from fast_aggregation.cluster.launch_extras import filter_log_lines

        names = {
            "rpc": "rpc-server.log",
            "embedding": "aux-embedding.log",
            "rerank": "aux-rerank.log",
            "llama": "replica.log",
        }
        path = self.settings.data_dir / "logs" / names.get(role, "rpc-server.log")
        lines: list[str] = []
        if path.is_file():
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                lines = []
        return {"role": role, "lines": filter_log_lines(lines, errors_only=errors_only)}

    def program_progress(self) -> dict:
        current = getattr(self, "_program_progress", None)
        if not isinstance(current, dict):
            return {"stage": "idle", "done": 0, "total": 0, "percent": 0}
        return dict(current)

    def set_power_limit(self, watts: int) -> dict:
        from fast_aggregation.cluster.v11 import apply_power_limit

        gpus = [gpu for gpu in (self.resources.gpus if self.resources is not None else []) if gpu.vram_total_mb or gpu.vram_free_mb]
        if not gpus:
            return {"ok": True, "detail": "На этом узле нет видеокарты, лимит не нужен."}
        return {"ok": True, "detail": apply_power_limit(watts)}

    def program_smoke(self) -> dict:
        import socket

        hook = getattr(self, "_smoke_generate", None)
        if hook is not None:
            try:
                text = str(hook())
            except Exception as exc:
                return {"ok": False, "detail": f"Генерация после обновления не прошла: {exc}", "generated": False}
            return {"ok": bool(text), "detail": text or "пустой ответ", "generated": True}
        host = "127.0.0.1"
        port = int(getattr(self.settings, "rpc_port", 0) or 0)
        rpc_open = False
        if port:
            try:
                with socket.create_connection((host, port), 0.4):
                    rpc_open = True
            except OSError:
                rpc_open = False
        gpus = [gpu for gpu in (self.resources.gpus if self.resources is not None else []) if gpu.vram_total_mb or gpu.vram_free_mb]
        if not gpus:
            return {
                "ok": True,
                "detail": "Только CPU или без карты: health прошёл, генерация слоёв на этом узле не требуется.",
                "generated": False,
            }
        if port and not rpc_open:
            return {"ok": False, "detail": "Порт RPC после обновления закрыт", "generated": False}
        return {"ok": True, "detail": "health и порт RPC открыты", "generated": False}

    def rollback_program(self) -> dict:
        from fast_aggregation.cluster.program_update import silent_install_argv

        previous = self.settings.data_dir / "updates" / "previous.exe"
        if not previous.is_file():
            raise FastAggError("Нет сохранённого установщика для отката")
        import subprocess

        subprocess.Popen(silent_install_argv(previous))
        return {"status": "rolling_back"}

    def restart_rpc(self) -> dict:
        release = self.settings.release or DEFAULT_LLAMA_RELEASE
        backend = self.rpc_backend
        self.stop_rpc(force=True)
        return self.start_rpc(release, backend)

    def stop_rpc(self, force: bool = False) -> dict:
        with self._lock:
            self._stop_locked(force=force)
            self.rpc_backend = None
            return {"running": False, "backend": None, "error": self.rpc_error}

    def _stop_locked(self, *, force: bool = False) -> None:
        if self._process is not None:
            _halt(self._process, force=force)
            self._process = None

    def _settings_path(self) -> Path:
        return self.settings.data_dir / "node-settings.json"

    def _load_local_settings(self) -> None:
        import json

        from fast_aggregation.cluster.vramquota import normalize_cap_mb

        path = self._settings_path()
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        if "max_vram_mb" in payload:
            self.settings.max_vram_mb = normalize_cap_mb(payload.get("max_vram_mb"))

    def set_max_vram_mb(self, value) -> dict:
        import json

        from fast_aggregation.cluster.vramquota import mb_to_gb, normalize_cap_mb

        previous = self.settings.max_vram_mb
        self.settings.max_vram_mb = normalize_cap_mb(value)
        path = self._settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {}
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
            except (OSError, ValueError):
                payload = {}
        payload["max_vram_mb"] = self.settings.max_vram_mb
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._touch_announce()
        running = bool(self._process and self._process.running())
        restart_needed = running and previous != self.settings.max_vram_mb
        return {
            "max_vram_mb": self.settings.max_vram_mb,
            "max_vram_gb": mb_to_gb(self.settings.max_vram_mb),
            "restart_needed": restart_needed,
            "detail": (
                "Локальная квота сохранена. Чтобы rpc-server применил --mem, перезапустите его."
                if restart_needed
                else "Локальная квота сохранена."
            ),
        }

    def _available_vram_mb(self) -> int:
        total = 0
        for gpu in self.resources.gpus if self.resources is not None else []:
            total += int(gpu.vram_free_mb if gpu.vram_free_mb is not None else (gpu.vram_total_mb or 0))
        return total

    def _resolve_rpc_mem(self, requested: int | None) -> int | None:
        from fast_aggregation.cluster.vramquota import normalize_cap_mb, rpc_mem_mb

        return rpc_mem_mb(
            self._available_vram_mb(),
            local_cap_mb=self.settings.max_vram_mb,
            coordinator_cap_mb=normalize_cap_mb(requested),
        )

    def _rpc_mem_argv(self, binary: Path, mem_mb: int | None) -> tuple[int | None, str | None]:
        if mem_mb is None or int(mem_mb) <= 0:
            return None, None
        import subprocess

        from fast_aggregation.runtime.commands import rpc_supports_mem

        help_text = ""
        try:
            proc = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=8)
            help_text = (proc.stdout or "") + (proc.stderr or "")
        except (OSError, subprocess.SubprocessError, ValueError):
            help_text = ""
        if help_text and not rpc_supports_mem(help_text):
            return None, (
                f"Эта сборка ggml-rpc-server не поддерживает --mem. "
                f"Квота {int(mem_mb)} МиБ учтена в планировщике, но rpc-server ею не ограничен."
            )
        if not help_text:
            return None, (
                f"Не удалось прочитать --help ggml-rpc-server. "
                f"Квота {int(mem_mb)} МиБ учтена в планировщике, флаг --mem не передан."
            )
        return int(mem_mb), None

    def _resolve_cuda_build(self, backend: str) -> str | None:
        if backend != "cuda":
            return None
        from fast_aggregation.cluster.v11 import cuda_for_node
        from fast_aggregation.runtime.cuda_select import select_windows_cuda_build

        preference = self.settings.cuda_build or "auto"
        driver = next((gpu.driver for gpu in self.resources.gpus if gpu.vendor == "nvidia" and gpu.driver), None)
        gpu_name = next((gpu.name for gpu in self.resources.gpus if gpu.vendor == "nvidia"), "")
        if preference not in {"", "auto"} and (self.resources.os_name.lower() != "windows" or self.resources.arch != "x64"):
            return preference
        if self.resources.os_name.lower() == "windows" and self.resources.arch == "x64" and preference not in {"", "auto"}:
            choice = select_windows_cuda_build(preference, driver)
            self.cuda_build_used = choice.build
            self.cuda_reason = choice.reason
            return choice.build
        picked = cuda_for_node(self.resources.os_name, self.resources.arch, driver, gpu_name)
        self.cuda_build_used = picked["build"]
        self.cuda_reason = picked["reason"]
        return picked["build"] or None

    def _fetch_runtime(
        self,
        release: str,
        backend: str,
        cuda_build: str | None = None,
        *,
        role: str = "rpc",
    ) -> Path:
        if self._runtime_fetcher is not None:
            return self._runtime_fetcher(release, backend)
        cache = self.settings.data_dir / "runtimes"
        try:
            return ensure_runtime(
                release,
                self.resources.os_name,
                self.resources.arch,
                backend,
                cache,
                role=role,
                cuda_build=cuda_build,
                allow_download=self.settings.allow_download,
                mirror=self.settings.runtime_mirror,
            )
        except RuntimeError_ as exc:
            if "Для этой машины нужны архивы" not in str(exc):
                raise
            from fast_aggregation.runtime.downloads import missing_runtime_message, required_runtime_names

            rows = required_runtime_names(
                release,
                self.resources.os_name,
                self.resources.arch,
                include_server=self.settings.include_server_runtime,
                rpc_backend=backend,
                cuda_build=cuda_build,
            )
            raise RuntimeError_(missing_runtime_message(cache, release, rows)) from exc
        except FastAggError:
            raise
        except OSError as exc:
            raise RuntimeError_(f"Не удалось подготовить сборку llama.cpp: {exc}") from exc


def _announce_resources(resources: MachineResources) -> dict:
    data = resources.to_dict()
    data.pop("backends", None)
    data.pop("os_version", None)
    return data


def _probe_error(resources: MachineResources) -> str:
    if resources.ram_total_mb <= 0 and not resources.cpu_model:
        return "не удалось прочитать CPU и RAM"
    if not resources.gpus:
        return "GPU не найден"
    return ""


def _has_nvidia(resources: MachineResources) -> bool:
    return any(gpu.vendor == "nvidia" and (gpu.vram_total_mb or 0) > 0 for gpu in resources.gpus)


def _missing_runtime(text: str) -> bool:
    lowered = text.lower()
    return "архив" in lowered or "runtime" in lowered or "сборк" in lowered


def _empty_resources() -> MachineResources:
    return MachineResources(
        os_name=platform.system(),
        os_version="",
        arch=platform.machine(),
        cpu_model="",
        cpu_physical=None,
        cpu_logical=os.cpu_count() or 1,
        ram_total_mb=0,
        ram_available_mb=0,
    )


def _default_process(argv: list[str], cwd: Path | None, log_path: Path) -> ManagedProcess:
    return ManagedProcess(argv, cwd=cwd, log_path=log_path)


def _ngl_value(args: list[str]) -> int | None:
    for index, token in enumerate(args):
        if token in {"-ngl", "--n-gpu-layers"} and index + 1 < len(args):
            try:
                return int(args[index + 1])
            except ValueError:
                return 0
        if token.startswith("-ngl=") or token.startswith("--n-gpu-layers="):
            try:
                return int(token.split("=", 1)[1])
            except ValueError:
                return 0
    return None


def _halt(process, *, force: bool) -> None:
    if force and hasattr(process, "kill"):
        process.kill()
        return
    process.stop()


def default_node_name() -> str:
    return platform.node() or "node"


_ENDPOINT = re.compile(r"endpoint\s*:\s*(\*|[\d.]+):(\d+)", re.IGNORECASE)


def endpoint_from_log(lines: list[str]) -> str:
    for line in reversed(lines):
        match = _ENDPOINT.search(line)
        if match:
            return f"{match.group(1)}:{match.group(2)}"
    return ""


def _local_mac() -> str:
    try:
        from fast_aggregation.netinfo import hardware_mac

        return hardware_mac()
    except OSError:
        return ""


def _rpc_failed(lines: list[str]) -> bool:
    text = "\n".join(lines)
    markers = (
        "Failed to create server socket",
        "No devices found",
        "Failed to find RPC backend",
        "Failed to obtain RPC backend",
    )
    return any(marker in text for marker in markers)
