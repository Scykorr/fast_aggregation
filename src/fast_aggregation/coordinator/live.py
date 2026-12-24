"""Живые операции 1.0: диагностика, слоты моделей, каталог, графики, лимиты."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fast_aggregation.cluster.accounts import delete_user, load_accounts, public_account, save_accounts, upsert_user, verify_password
from fast_aggregation.cluster.hetero import assign_models, heavy_gate, node_capacity
from fast_aggregation.cluster.reach import probe_host
from fast_aggregation.cluster.v10 import catalog_with_fit, check_limit, diagnose_node, downsample, find_loras, find_mmproj, load_catalog, telegram_status, wizard_commands
from fast_aggregation.errors import FastAggError
from fast_aggregation.version import versions_differ


def _nodes_for_mix(service) -> list[dict]:
    rows = []
    for node in service.listed_nodes():
        resources = node.get("resources") or {}
        rows.append(
            {
                "name": node.get("label") or node.get("name") or node.get("host"),
                "os_name": resources.get("os_name") or node.get("os_name") or "",
                "device_class": resources.get("device_class") or "",
                "ram_mb": resources.get("ram_available_mb") or 0,
                "gpus": resources.get("gpus") or [],
                "host": node.get("host"),
                "http_port": node.get("http_port"),
                "rpc_port": node.get("rpc_port"),
                "node_id": node.get("node_id"),
            }
        )
    return rows


def diagnose_live(service, name: str) -> dict:
    from fast_aggregation.cluster.identity import resolve_node

    text = (name or "").strip()
    if not text:
        raise FastAggError("Выберите узел по имени компьютера")
    found = resolve_node(service.registry.cluster_nodes(), text)
    if found is None:
        raise FastAggError("Узел не найден. Выберите его по имени компьютера.")
    http_port = int(found.http_port or 47000)
    rpc_port = int(found.rpc_port or 50052)
    ping_http, tcp_http = probe_host(found.host, http_port)
    _ping_rpc, tcp_rpc = probe_host(found.host, rpc_port)
    tracked = service.registry.get(found.node_id) if hasattr(service.registry, "get") else None
    version = str(getattr(tracked, "version", "") or "")
    mismatch = versions_differ(version) if version else True
    try:
        from fast_aggregation.netinfo import local_ipv4_addresses

        local = found.host in set(local_ipv4_addresses())
    except Exception:
        local = False
    probe = {
        "host": found.host,
        "http_port": http_port,
        "rpc_port": rpc_port,
        "discovery_port": 45221,
        "ping_ok": ping_http,
        "ports": {str(http_port): tcp_http, "HTTP": tcp_http, str(rpc_port): tcp_rpc, "RPC": tcp_rpc},
        "version_mismatch": mismatch,
        "link_mbps": found.bandwidth_mbps,
        "service_running": tcp_http == "open",
        "local": local,
    }
    result = diagnose_node(probe)
    result["name"] = found.name
    result["host"] = found.host
    result["version"] = version
    result["commands"] = [] if local else wizard_commands(found.host, http_port, rpc_port)
    result["notes"] = [explain for explain in [__import__("fast_aggregation.cluster.hetero", fromlist=["explain_weak"]).explain_weak({
        "name": found.name,
        "os_name": found.resources.os_name if found.resources else "",
        "device_class": found.resources.device_class if found.resources else "",
        "ram_mb": found.resources.ram_available_mb if found.resources else 0,
        "gpus": [gpu.to_dict() for gpu in found.resources.gpus] if found.resources else [],
    })] if explain]
    return result


def slot_state(service) -> dict:
    slots = list(getattr(service, "_model_slots", []) or [])
    mix = _nodes_for_mix(service)
    plan = assign_models(
        [{"name": item.get("name"), "need_mib": item.get("need_mib") or 0} for item in slots],
        mix,
    )
    return {"slots": slots, "plan": plan, "gate": heavy_gate("several", mix)}


def start_model_slot(service, name: str, path: str) -> dict:
    mix = _nodes_for_mix(service)
    need = 0
    file = Path(path)
    if file.is_file():
        need = int(file.stat().st_size / (1024 * 1024))
    gate = heavy_gate("several", mix)
    if not gate["ok"]:
        raise FastAggError(gate["detail"])
    plan = assign_models([{"name": name or file.name, "need_mib": need}], mix)
    placed = plan["placed"][0]
    if placed["mode"] == "none":
        raise FastAggError(placed["reason"])
    port = 18100 + len(getattr(service, "_model_slots", []) or [])
    binary = _server_binary(service)
    argv = [str(binary), "--host", "127.0.0.1", "--port", str(port), "--model", path]
    node_name = placed.get("node") or ""
    if placed["mode"] == "split":
        endpoints = []
        for node in mix:
            if node_capacity(node)["kind"] == "gpu":
                endpoints.append(f"{node['host']}:{node['rpc_port']}")
        if endpoints:
            argv.extend(["--rpc", ",".join(endpoints)])
    elif node_name:
        target = next((node for node in mix if node["name"] == node_name), None)
        if target and target.get("host"):
            argv.extend(["--rpc", f"{target['host']}:{target['rpc_port']}"])
    mmproj = find_mmproj(path, [str(folder) for folder in service.model_folders()])
    if mmproj:
        argv.extend(["--mmproj", mmproj])
    log_path = service.data_dir / "logs" / f"slot-{port}.log"
    if hasattr(service, "supervise_once"):
        try:
            service.supervise_once()
        except Exception:
            pass
    process = service._process_factory(argv, binary.parent if binary.parent.exists() else None, log_path)
    try:
        process.start()
    except Exception as exc:
        raise FastAggError(f"Не удалось запустить модель: {exc}") from exc
    slot = {
        "name": name or file.name,
        "path": path,
        "port": port,
        "node": node_name,
        "mode": placed["mode"],
        "reason": placed["reason"],
        "need_mib": need,
        "running": True,
    }
    service._model_slots = list(getattr(service, "_model_slots", []) or [])
    service._slot_processes = getattr(service, "_slot_processes", {})
    service._slot_processes[port] = process
    service._model_slots.append(slot)
    return slot_state(service)


def stop_model_slot(service, name: str) -> dict:
    slots = list(getattr(service, "_model_slots", []) or [])
    kept = []
    for slot in slots:
        if slot.get("name") == name:
            process = (getattr(service, "_slot_processes", {}) or {}).pop(slot.get("port"), None)
            if process is not None:
                try:
                    process.stop()
                except Exception:
                    pass
            continue
        kept.append(slot)
    service._model_slots = kept
    return slot_state(service)


def slot_port(service, model_name: str) -> int | None:
    for slot in getattr(service, "_model_slots", []) or []:
        if slot.get("name") == model_name and slot.get("running"):
            return int(slot["port"])
    active = service.active_model() or {}
    if model_name and model_name in {active.get("name"), "local"} and service.phase == "running":
        return int(service.engine_port)
    return None


def _server_binary(service) -> Path:
    system = "Windows"
    if service.node is not None:
        system = service.node.resources.os_name
    name = "llama-server.exe" if system.lower().startswith("win") else "llama-server"
    folder = service.data_dir / "runtimes"
    if folder.is_dir():
        for path in folder.rglob(name):
            return path
    return Path(name)


def catalog_view(service) -> dict:
    mix = _nodes_for_mix(service)
    usable = sum(node_capacity(item)["vram_free_mb"] for item in mix) or 0
    rows = load_catalog(service.data_dir / "catalog.json")
    models = catalog_with_fit(usable, rows)
    notes = []
    for item in models:
        placed = assign_models([{"name": item["name"], "need_mib": item["need_mib"]}], mix)
        item["where"] = placed["placed"][0]["reason"] if placed["placed"] else ""
        item["fits"] = bool(placed["placed"] and placed["placed"][0]["mode"] != "none") if mix else item["fits"]
    for item in mix:
        text = __import__("fast_aggregation.cluster.hetero", fromlist=["explain_weak"]).explain_weak(item)
        if text:
            notes.append(text)
    return {"models": models, "notes": notes, "job": getattr(service, "_catalog_job", None)}


def download_catalog(service, model_id: str) -> dict:
    rows = load_catalog(service.data_dir / "catalog.json")
    item = next((row for row in rows if row.get("id") == model_id), None)
    if item is None:
        raise FastAggError("В каталоге нет такой модели")
    mix = _nodes_for_mix(service)
    placed = assign_models([{"name": item["name"], "need_mib": item.get("size_mib") or 0}], mix)
    if mix and placed["placed"] and placed["placed"][0]["mode"] == "none":
        raise FastAggError(placed["placed"][0]["reason"])
    folder = service.models_dir or (service.data_dir / "models")
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / item["name"]
    url = f"https://huggingface.co/{item['repo']}/resolve/main/{item['name']}"
    job = {"id": model_id, "status": "running", "percent": 0, "detail": "Скачивание", "path": str(dest)}
    service._catalog_job = job

    def work() -> None:
        from fast_aggregation.cluster.fetchfile import download_resume

        try:
            def on_progress(done: int, total: int) -> None:
                job["percent"] = int(100 * done / total) if total else 0
                job["done"] = done
                job["total"] = total
                service._catalog_job = dict(job)

            opener = getattr(service, "_catalog_opener", None)
            download_resume(url, dest, on_progress=on_progress, opener=opener)
            copied = []
            upload = getattr(service.client, "upload_model", None)
            if upload is not None and dest.is_file():
                from fast_aggregation.cluster.rollout import file_sha256

                digest = file_sha256(dest)
                for node in mix:
                    if node_capacity(node)["kind"] in {"cpu", "phone"}:
                        continue
                    if not node.get("host"):
                        continue
                    try:
                        upload(node["host"], int(node["http_port"] or 47000), dest, digest)
                        copied.append(node["name"])
                    except Exception:
                        continue
            job["status"] = "done"
            job["percent"] = 100
            job["detail"] = "Файл у координатора" + (f", отдан: {', '.join(copied)}" if copied else "")
        except Exception as exc:
            job["status"] = "error"
            job["detail"] = str(exc)
        service._catalog_job = dict(job)

    threading.Thread(target=work, name="fa-catalog", daemon=True).start()
    return job


def record_metrics(service) -> None:
    mix = _nodes_for_mix(service)
    sample = {
        "t": time.time(),
        "queue": service.generation_queue().snapshot().get("waiting", 0),
        "errors": 1 if service.error else 0,
        "nodes": [
            {
                "name": item["name"],
                "vram_free_mb": node_capacity(item)["vram_free_mb"],
                "ram_mb": item["ram_mb"],
                "kind": node_capacity(item)["kind"],
            }
            for item in mix
        ],
    }
    rows = list(getattr(service, "_metrics", []) or [])
    rows.append(sample)
    cutoff = sample["t"] - 24 * 3600
    rows = [item for item in rows if float(item.get("t") or 0) >= cutoff][-2000:]
    service._metrics = downsample(rows)
    path = service.data_dir / "metrics.jsonl"
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in service._metrics), encoding="utf-8")


def load_metrics(service) -> None:
    path = service.data_dir / "metrics.jsonl"
    rows = []
    if path.is_file():
        cutoff = time.time() - 24 * 3600
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if float(item.get("t") or 0) >= cutoff:
                rows.append(item)
    service._metrics = downsample(rows)


def probe_rag(service) -> dict:
    raw = ""
    path = service.data_dir / "rag-link.json"
    if path.is_file():
        try:
            raw = str(json.loads(path.read_text(encoding="utf-8")).get("url") or "")
        except (OSError, json.JSONDecodeError):
            raw = ""
    if not raw:
        return {"alive": False, "detail": "Адрес RAG не задан. Репозиторий RAG не меняется.", "embedding": "не проверялся", "rerank": "не проверялся"}
    import httpx

    try:
        response = httpx.get(raw.rstrip("/") + "/health", timeout=1.5, trust_env=False)
        alive = response.status_code < 500
        detail = f"Ответ {response.status_code}"
    except Exception as exc:
        alive = False
        detail = f"RAG не отвечает: {exc}"
    roles = getattr(service, "_roles", {}) or {}
    return {
        "alive": alive,
        "detail": detail,
        "url": raw,
        "embedding": (roles.get("embedding") or {}).get("status") or "не запущен",
        "rerank": (roles.get("rerank") or {}).get("status") or "не запущен",
    }


def save_rag_url(service, url: str) -> dict:
    path = service.data_dir / "rag-link.json"
    path.write_text(json.dumps({"url": url.strip()}, ensure_ascii=False), encoding="utf-8")
    return probe_rag(service)


def image_gate(service, payload: dict) -> str:
    if not isinstance(payload, dict):
        return ""
    messages = payload.get("messages") or []
    found = False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(isinstance(part, dict) and part.get("type") == "image_url" for part in content):
            found = True
            break
    if not found:
        return ""
    gate = heavy_gate("multimodal", _nodes_for_mix(service))
    return "" if gate["ok"] else gate["detail"]


def enforce_quota(service, identity: str, tokens: int) -> str:
    limits = _limits(service)
    usage = _usage(service)
    bucket = usage.setdefault(identity or "anon", {"requests": 0, "tokens": 0})
    rule = (limits.get("keys") or {}).get(identity) or (limits.get("users") or {}).get(identity) or {}
    message = check_limit(bucket, rule)
    if message:
        return message
    bucket["requests"] = int(bucket.get("requests") or 0) + 1
    bucket["tokens"] = int(bucket.get("tokens") or 0) + max(0, tokens)
    _save_usage(service, usage)
    return ""


def _limits(service) -> dict:
    path = service.data_dir / "limits-usage.json"
    if not path.is_file():
        return {"users": {}, "keys": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"users": {}, "keys": {}}
    return data if isinstance(data, dict) else {"users": {}, "keys": {}}


def _usage(service) -> dict:
    path = service.data_dir / "usage.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_usage(service, usage: dict) -> None:
    (service.data_dir / "usage.json").write_text(json.dumps(usage, ensure_ascii=False), encoding="utf-8")


def set_quota(service, kind: str, name: str, requests_per_day: int, tokens_per_day: int) -> dict:
    data = _limits(service)
    data.setdefault("users" if kind == "user" else "keys", {})[name] = {
        "requests_per_day": int(requests_per_day),
        "tokens_per_day": int(tokens_per_day),
    }
    (service.data_dir / "limits-usage.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def quota_view(service) -> dict:
    return {"limits": _limits(service), "usage": _usage(service)}


def admin_users(service) -> dict:
    rows = load_accounts(service.data_dir / "accounts.json")
    return {"users": [public_account(row) for row in rows]}


def admin_save_user(service, name: str, *, password: str = "", role: str = "", disabled: bool | None = None) -> dict:
    path = service.data_dir / "accounts.json"
    rows = load_accounts(path)
    if not name.strip():
        raise FastAggError("Нужно имя")
    if role and role not in {"admin", "user"}:
        raise FastAggError("Роль должна быть admin или user")
    upsert_user(rows, name.strip(), password=password, role=role or "user", disabled=disabled)
    save_accounts(path, rows)
    return admin_users(service)


def admin_delete_user(service, name: str) -> dict:
    path = service.data_dir / "accounts.json"
    rows = load_accounts(path)
    try:
        rows = delete_user(rows, name)
    except ValueError as exc:
        raise FastAggError(str(exc)) from exc
    save_accounts(path, rows)
    return admin_users(service)


def change_own_password(service, name: str, old: str, new: str) -> dict:
    path = service.data_dir / "accounts.json"
    rows = load_accounts(path)
    found = next((row for row in rows if row.get("name") == name), None)
    if found is None or not verify_password(old, found):
        raise FastAggError("Старый пароль не подошёл")
    upsert_user(rows, name, password=new)
    save_accounts(path, rows)
    return {"ok": True}


def restore_backup(service, payload: bytes) -> dict:
    import io
    import zipfile

    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise FastAggError("Это не архив резервной копии") from exc
    names = set(archive.namelist())
    if "manifest.json" not in names:
        raise FastAggError("В архиве нет manifest.json")
    allowed = {"accounts.json", "presets.json", "api-keys.json", "roles.json", "rpc-cache.json", "prepare.json", "node-limits.json", "limits-usage.json", "prompts.json", "manifest.json"}
    for name in names:
        if name not in allowed:
            raise FastAggError(f"Лишний файл в архиве: {name}")
        target = service.data_dir / name
        target.write_bytes(archive.read(name))
    if hasattr(service, "_load_persisted_roles"):
        service._load_persisted_roles()
    load_metrics(service)
    service._documents = None
    return {"applied": sorted(names), "restart": False, "detail": "Настройки уже подхвачены, перезапуск не нужен."}


def download_whisper(service) -> dict:
    gate = heavy_gate("whisper", _nodes_for_mix(service))
    if not gate["ok"]:
        raise FastAggError(gate["detail"])
    folder = service.data_dir / "whisper"
    folder.mkdir(parents=True, exist_ok=True)
    binary_name = "whisper-cli.exe" if __import__("os").name == "nt" else "whisper-cli"
    job = {"status": "running", "percent": 0, "detail": "Скачивание распознавания"}
    service._whisper_job = job

    def work() -> None:
        from fast_aggregation.cluster.fetchfile import download_resume

        opener = getattr(service, "_whisper_opener", None)
        binary_url = "https://github.com/ggml-org/whisper.cpp/releases/download/v1.7.6/whisper-bin-x64.zip"
        model_url = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin"
        try:
            archive = folder / "whisper-bin.zip"
            model = folder / "ggml-small.bin"
            binary = folder / binary_name

            def progress(done: int, total: int) -> None:
                job["percent"] = int(100 * done / total) if total else job.get("percent") or 0
                service._whisper_job = dict(job)

            if opener is not None:
                download_resume(binary_url, binary, on_progress=progress, opener=opener)
                download_resume(model_url, model, on_progress=progress, opener=opener)
            else:
                download_resume(binary_url, archive, on_progress=progress)
                download_resume(model_url, model, on_progress=progress)
                _unpack_whisper(archive, folder, binary_name)
            job["status"] = "done"
            job["percent"] = 100
            job["detail"] = "Распознавание скачано. Кнопка «Микрофон» пишет текст в поле ввода."
        except Exception as exc:
            job["status"] = "error"
            job["detail"] = f"Распознавание не скачалось: {exc}"
        service._whisper_job = dict(job)

    threading.Thread(target=work, name="fa-whisper", daemon=True).start()
    return job


def _unpack_whisper(archive: Path, folder: Path, binary_name: str) -> None:
    import zipfile

    if not archive.is_file():
        return
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(folder)
    for path in folder.rglob(binary_name):
        target = folder / binary_name
        if path != target:
            target.write_bytes(path.read_bytes())
        break


def lora_list(service) -> list[str]:
    return find_loras([str(folder) for folder in service.model_folders()])


def lora_details(service) -> list[dict]:
    from fast_aggregation.cluster.lora import list_loras

    return list_loras(list(service.model_folders()))


def transcribe(service, audio: bytes, lang: str) -> dict:
    gate = heavy_gate("whisper", _nodes_for_mix(service))
    if not gate["ok"]:
        raise FastAggError(gate["detail"])
    hook = getattr(service, "_transcriber", None)
    if hook is not None:
        return {"text": hook(audio, lang)}
    binary = service.data_dir / "whisper" / ("whisper-cli.exe" if __import__("os").name == "nt" else "whisper-cli")
    model = service.data_dir / "whisper" / "ggml-small.bin"
    if not binary.is_file() or not model.is_file():
        raise FastAggError("Нет whisper.cpp. Нажмите «Скачать распознавание» на странице администратора.")
    import subprocess
    import tempfile

    folder = Path(tempfile.mkdtemp(prefix="fa-whisper-"))
    wav = folder / "speech.wav"
    wav.write_bytes(audio)
    try:
        completed = subprocess.run(
            [str(binary), "-m", str(model), "-f", str(wav), "-l", lang if lang in {"ru", "en"} else "ru", "-otxt"],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception as exc:
        raise FastAggError(f"Распознавание не запустилось: {exc}") from exc
    text_path = folder / "speech.wav.txt"
    text = text_path.read_text(encoding="utf-8", errors="replace") if text_path.is_file() else (completed.stdout or "")
    if completed.returncode != 0 and not text.strip():
        raise FastAggError(completed.stderr.strip() or "whisper.cpp не вернул текст")
    return {"text": text.strip()}


def ask_slots(service, prompt: str, left: str, right: str) -> dict:
    gate = heavy_gate("side", _nodes_for_mix(service))
    if not gate["ok"]:
        raise FastAggError(gate["detail"])
    hook = getattr(service, "_compare_runner", None)

    def one(name: str) -> dict:
        if hook is not None:
            return hook(name, prompt)
        port = slot_port(service, name)
        if port is None:
            raise FastAggError(f"Модель {name} не запущена")
        import httpx

        started = time.perf_counter()
        response = httpx.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={"model": name, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64},
            timeout=180,
            trust_env=False,
        )
        elapsed = time.perf_counter() - started
        data = response.json()
        text = ""
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            text = str(data)[:500]
        return {"text": text, "seconds": round(elapsed, 2)}

    return {"left": {"name": left, **one(left)}, "right": {"name": right, **one(right)}}


def prompt_library(service) -> list[dict]:
    path = service.data_dir / "prompts.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def save_prompt(service, title: str, text: str) -> list[dict]:
    rows = [item for item in prompt_library(service) if item.get("title") != title]
    rows.append({"title": title, "text": text})
    (service.data_dir / "prompts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def telegram_settings(service) -> dict:
    path = service.data_dir / "telegram.json"
    if not path.is_file():
        return {"enabled": False, "token": "", "allowed": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    return {"enabled": bool(data.get("enabled")), "token": str(data.get("token") or ""), "allowed": list(data.get("allowed") or [])}


def save_telegram(service, enabled: bool, token: str, allowed: list[str]) -> dict:
    payload = {"enabled": bool(enabled), "token": token.strip(), "allowed": [str(item).strip() for item in allowed if str(item).strip()]}
    (service.data_dir / "telegram.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if payload["enabled"] and payload["token"]:
        _ensure_telegram(service)
    return telegram_status(payload["enabled"], True)


def _ensure_telegram(service) -> None:
    current = getattr(service, "_telegram_thread", None)
    if current is not None and current.is_alive():
        return

    def loop() -> None:
        while True:
            settings = telegram_settings(service)
            if not settings["enabled"] or not settings["token"]:
                return
            try:
                telegram_tick(service)
            except Exception:
                pass
            time.sleep(2)

    thread = threading.Thread(target=loop, name="fa-telegram", daemon=True)
    service._telegram_thread = thread
    thread.start()


def _cluster_blurb(service) -> str:
    names = []
    try:
        for node in service.listed_nodes():
            names.append(str(node.get("label") or node.get("name") or node.get("host") or ""))
    except Exception:
        names = []
    shown = ", ".join(item for item in names if item) or "узлов нет"
    return f"Кластер: {getattr(service, 'phase', 'idle')}. Узлы: {shown}."


def _bot_reply(service, text: str) -> str:
    hook = getattr(service, "_bot_reply", None)
    if hook is not None:
        return str(hook(text))
    if getattr(service, "phase", "") != "running":
        return "Модель не запущена. Кластер при этом жив."
    try:
        import httpx

        response = httpx.post(
            f"http://127.0.0.1:{service.engine_port}/v1/chat/completions",
            json={"model": "local", "messages": [{"role": "user", "content": text}], "max_tokens": 128},
            timeout=30,
            trust_env=False,
        )
        data = response.json()
        return str(data["choices"][0]["message"]["content"])[:3500]
    except Exception:
        return "Модель не ответила. Бот остаётся включённым."


def telegram_tick(service) -> dict:
    settings = telegram_settings(service)
    if not settings["enabled"]:
        return telegram_status(False, False)
    opener = getattr(service, "_telegram_opener", None)
    import httpx

    def default_open(method, url, **kwargs):
        return httpx.request(method, url, timeout=5, trust_env=False, **kwargs)

    call = opener or default_open
    token = settings["token"]
    try:
        response = call(
            "GET",
            f"https://api.telegram.org/bot{token}/getUpdates",
            params={"timeout": 0, "offset": int(getattr(service, "_telegram_offset", 0) or 0)},
        )
        if getattr(response, "status_code", 200) >= 400:
            return telegram_status(True, True, f"Telegram ответил {response.status_code}")
        try:
            payload = response.json() if hasattr(response, "json") else {}
        except Exception:
            payload = {}
        allowed = {item.lower() for item in settings.get("allowed") or []}
        offset = int(getattr(service, "_telegram_offset", 0) or 0)
        for update in payload.get("result") or []:
            offset = max(offset, int(update.get("update_id") or 0) + 1)
            message = update.get("message") or {}
            user = str((message.get("from") or {}).get("username") or "")
            if allowed and user.lower() not in allowed:
                continue
            text = str(message.get("text") or "")
            chat = message.get("chat") or {}
            if chat.get("id") is None or not text:
                continue
            if text.startswith("/status") or text.strip().lower() == "статус":
                reply = _cluster_blurb(service)
            else:
                reply = _bot_reply(service, text)
            call(
                "POST",
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat["id"], "text": reply[:3500]},
            )
        service._telegram_offset = offset
        return telegram_status(True, True)
    except Exception as exc:
        return telegram_status(True, False, f"Бот молчит: {exc}")
