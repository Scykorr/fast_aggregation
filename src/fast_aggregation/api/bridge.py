"""Мост совместимого порта к кластеру и ролям."""

from __future__ import annotations

from pathlib import Path

import httpx

from fast_aggregation.api.compat import CompatError
from fast_aggregation.cluster.roles import SUGGESTED_ROLES, place_auxiliary
from fast_aggregation.cluster.roles import AuxCandidate


class ServiceBridge:
    def __init__(self, service) -> None:
        self.service = service

    def llm_ready(self) -> bool:
        return self.service.phase == "running"

    def cluster_ctx(self) -> int:
        slot = getattr(self.service, "slot_context", None)
        if callable(slot):
            try:
                return max(1, int(slot()))
            except (TypeError, ValueError):
                pass
        launch = self.service._launch or {}
        total = int(launch.get("ctx_size") or 4096)
        parallel = max(1, int(launch.get("parallel") or 1))
        if parallel > 1:
            return max(1, total // parallel)
        return total

    def primary_name(self) -> str:
        path = (self.service._launch or {}).get("model_path") or ""
        return Path(path).name or "fastagg"

    def tags(self) -> list[dict]:
        names: list[str] = []
        for alias in (self.primary_name(), "fastagg", "qwen3:8b"):
            if alias and alias not in names:
                names.append(alias)
        return [{"name": name, "size": 0, "digest": "fastagg", "modified_at": ""} for name in names]

    def ps(self) -> dict:
        ctx = self.cluster_ctx()
        if not self.llm_ready():
            return {"models": []}
        return {"models": [{"name": self.primary_name(), "context_length": ctx, "effective_ctx": ctx}]}

    def show(self, name: str | None) -> dict:
        ctx = self.cluster_ctx()
        return {
            "model": name or self.primary_name(),
            "parameters": f"num_ctx {ctx}",
            "context_length": ctx,
            "effective_ctx": ctx,
            "details": {"family": "fastagg", "parameter_count": ""},
        }

    def _default_temperature(self, temperature):
        if temperature is not None:
            return temperature
        from fast_aggregation.cluster.autodeploy import default_sampling_for_ctx, is_small_ctx

        ctx = int(self.cluster_ctx() or 0)
        if is_small_ctx(ctx):
            return float(default_sampling_for_ctx(ctx).get("temperature") or 0.5)
        return 0.8

    def complete(self, prompt: str, *, system: str, temperature, num_predict: int, stop, sampling: dict | None = None) -> list[str]:
        from fast_aggregation.cluster.autodeploy import empty_generation_error, is_small_ctx, trim_messages_for_ctx

        ctx = int(self.cluster_ctx() or 0)
        text = f"{system}\n{prompt}".strip() if system else prompt
        if is_small_ctx(ctx) and system and len(str(system)) > 800:
            text = prompt
        payload: dict = {
            "prompt": text,
            "n_predict": num_predict,
            "temperature": self._default_temperature(temperature),
            "stream": False,
        }
        payload.update(sampling or {})
        if self._prompt_cache_enabled():
            payload["cache_prompt"] = True
        if stop:
            payload["stop"] = stop if isinstance(stop, list) else [stop]
        try:
            response = httpx.post(
                f"http://127.0.0.1:{self.service.engine_port}/completion",
                json=payload,
                timeout=300,
            )
        except httpx.HTTPError as exc:
            raise CompatError(503, f"llama-server недоступен: {exc}") from exc
        if response.status_code >= 400:
            raise CompatError(503, f"llama-server ответил {response.status_code}")
        data = response.json()
        content = str(data.get("content") or "")
        predicted = int(data.get("tokens_predicted") or data.get("n_decoded") or 0)
        if not content.strip() and predicted == 0:
            raise CompatError(502, empty_generation_error("completion без токенов"))
        return [content]

    def complete_chat(self, messages: list, *, temperature, num_predict: int, stop, disable_thinking: bool = True, sampling: dict | None = None, reasoning_budget: int | None = None) -> list[str]:
        """Отдаёт messages в /v1/chat/completions, чтобы llama-server применил jinja-шаблон."""

        from fast_aggregation.cluster.autodeploy import empty_generation_error, trim_messages_for_ctx

        ctx = int(self.cluster_ctx() or 0)
        prepared = []
        marked = False
        for item in messages:
            if not isinstance(item, dict):
                continue
            row = dict(item)
            if disable_thinking and not marked and row.get("role") == "user":
                content = row.get("content") or ""
                if isinstance(content, str) and not content.lstrip().startswith("/no_think"):
                    row["content"] = "/no_think\n" + content
                marked = True
            prepared.append(row)
        prepared = trim_messages_for_ctx(prepared, ctx)
        payload: dict = {
            "messages": prepared,
            "temperature": self._default_temperature(temperature),
            "max_tokens": num_predict,
            "stream": False,
        }
        payload.update(sampling or {})
        if self._prompt_cache_enabled():
            payload["cache_prompt"] = True
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif reasoning_budget:
            payload["reasoning_budget"] = int(reasoning_budget)
        if stop:
            payload["stop"] = stop if isinstance(stop, list) else [stop]
        try:
            response = httpx.post(
                f"http://127.0.0.1:{self.service.engine_port}/v1/chat/completions",
                json=payload,
                timeout=300,
            )
        except httpx.HTTPError as exc:
            raise CompatError(503, f"llama-server недоступен: {exc}") from exc
        if response.status_code >= 400:
            raise CompatError(503, f"llama-server ответил {response.status_code}")
        data = response.json()
        choices = data.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        content = str(message.get("content") or "")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        predicted = int(usage.get("completion_tokens") or data.get("tokens_predicted") or data.get("n_decoded") or 0)
        if not content.strip() and predicted == 0:
            raise CompatError(502, empty_generation_error("chat completion без токенов"))
        return [content]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return _proxy_role(self.service, "embedding", {"input": texts}, "embeddings")

    def rerank(self, query: str, documents: list[str], top_n) -> dict:
        from fast_aggregation.cluster.reranksafe import rerank_safely
        from fast_aggregation.cluster.roles import SUGGESTED_ROLES

        spec = (getattr(self.service, "_roles", {}) or {}).get("rerank") or SUGGESTED_ROLES["rerank"]
        batch = int(spec.get("max_batch") or 8)
        limit = int(spec.get("max_input_tokens") or 512)

        def call(text: str, docs: list[str]) -> dict:
            payload = {"query": text, "documents": docs}
            return _proxy_role(self.service, "rerank", payload, "rerank")

        return rerank_safely(query, documents, top_n, call, batch_size=min(batch, 8), token_limit=limit)

    def _prompt_cache_enabled(self) -> bool:
        profile = getattr(self.service, "_profile", None) or {}
        launch = getattr(self.service, "_launch", None) or {}
        if "prompt_cache" in profile:
            return bool(profile.get("prompt_cache"))
        if "prompt_cache" in launch:
            return bool(launch.get("prompt_cache"))
        return True

    def embedding_identity(self) -> dict:
        spec = (getattr(self.service, "_roles", {}) or {}).get("embedding") or SUGGESTED_ROLES["embedding"]
        return {
            "gguf": spec.get("gguf"),
            "embedding_model_id": spec.get("embedding_model_id"),
            "quant": spec.get("quant"),
            "dim": spec.get("dim"),
            "normalized": spec.get("normalized", True),
        }

    def health(self) -> dict:
        view = self.service.integration_view()
        checks = getattr(self.service, "_role_checks", {}) or {}
        llm_check = checks.get("llm") or {}
        ready = llm_check.get("state") == "ok"
        return {
            "ok": ready,
            "status": "up" if ready else (llm_check.get("state") or "checking"),
            "roles": {
                "llm": view["llm"],
                "embedding": view["embedding"],
                "reranker": view["reranker"],
            },
            "failover_budget_sec": view["failover_budget_sec"],
            "ports": view.get("ports") or {},
            "adapter": view.get("adapter") or "",
            "recommendation": "При 503 RAG может временно вернуться к локальному Ollama (профиль compose ollama).",
            "recovery": self.service.recovery_view() if hasattr(self.service, "recovery_view") else [],
            "replicas": view.get("replicas") or [],
            "link": getattr(self.service, "_link_mode", "lan"),
            "effective_ctx": self.cluster_ctx(),
            "context_length": self.cluster_ctx(),
        }

    def pull_hf(self, name: str) -> str:
        return f"Ссылка {name} не качается этим портом автоматически. Выполните fastagg pull на координаторе."

    def assign_role(self, role: str, node_id: str, model_path: str = "") -> dict:
        return self.service.assign_role(role, node_id or None, model_path)


def _role_not_ready(service, role: str) -> str:
    checks = getattr(service, "_role_checks", {}) or {}
    row = checks.get(role)
    if row is None:
        return "Роль ещё проверяется"
    if row.get("state") == "ok":
        return ""
    if row.get("state") == "checking":
        return "Роль ещё проверяется"
    return str(row.get("error") or row.get("detail") or "Роль не готова")


def _role_node_name(spec: dict, host: str) -> str:
    label = str(spec.get("node_label") or "")
    if "·" in label:
        return label.split("·", 1)[0].strip() or host
    return label or host


def _role_port_error(spec: dict, host: str, port: int, *, filtered: bool) -> CompatError:
    name = _role_node_name(spec, host)
    if filtered:
        return CompatError(503, f"порт {port} закрыт брандмауэром на узле {name}")
    return CompatError(503, f"Порт роли {port} на узле {name} не слушает процесс")


def _call_role(service, role: str, payload: dict, kind: str, *, timeout: float = 8, allow_starting: bool = False):
    """Прямой запрос к llama-server роли, без проверки «уже живая»."""

    spec = (getattr(service, "_roles", {}) or {}).get(role)
    status = str((spec or {}).get("status") or "")
    allowed = {"up"} | ({"assigned", "starting", "replacing"} if allow_starting else set())
    if not spec or status not in allowed:
        raise CompatError(503, f"Роль {role} не размещена или узел недоступен")
    host = str(spec.get("host") or "127.0.0.1")
    port = int(spec.get("bound_port") or spec.get("port") or 0)
    loopback = getattr(service, "loopback_for_role", None)
    if loopback:
        forced = loopback(spec)
        if forced:
            host = forced
    url = f"http://{host}:{port}/v1/{'embeddings' if kind == 'embeddings' else 'rerank'}"
    try:
        response = httpx.post(url, json=payload, timeout=timeout, trust_env=False)
    except httpx.ConnectTimeout as exc:
        raise _role_port_error(spec, host, port, filtered=True) from exc
    except httpx.HTTPError as exc:
        text = str(exc)
        if "10061" in text or "connection refused" in text.lower():
            raise _role_port_error(spec, host, port, filtered=False) from exc
        if "timed out" in text.lower() or "10060" in text or "Timeout" in text:
            raise _role_port_error(spec, host, port, filtered=True) from exc
        name = _role_node_name(spec, host)
        raise CompatError(503, f"Порт роли {port} на узле {name} не отвечает: {text}") from exc
    if response.status_code >= 400:
        raise CompatError(503, f"Узел роли {role} ответил {response.status_code}: {response.text.strip()[:300]}")
    data = response.json()
    if kind == "embeddings":
        return [item["embedding"] for item in data.get("data") or []]
    return data


def _proxy_role(service, role: str, payload: dict, kind: str):
    spec = (getattr(service, "_roles", {}) or {}).get(role)
    if not spec or spec.get("status") != "up":
        raise CompatError(503, f"Роль {role} не размещена или узел недоступен")
    reason = _role_not_ready(service, role)
    if reason:
        raise CompatError(503, reason)
    from fast_aggregation.cluster.roles import role_on_cpu

    timeout = 120 if role_on_cpu(spec) else 45
    from fast_aggregation.cluster.role_retry import call_with_retry

    return call_with_retry(lambda: _call_role(service, role, payload, kind, timeout=timeout))


def candidates_for(service, *, device: str = "auto") -> list[AuxCandidate]:
    weights: dict[str, int] = {}
    if service.plan is not None:
        for planned in service.plan.devices:
            weights[planned.node_id] = weights.get(planned.node_id, 0) + int(planned.weight or planned.memory_mb)
    found = []
    for node in service.registry.cluster_nodes():
        resources = node.resources
        free = 0
        backend = node.preferred_backend or "cpu"
        if resources is not None:
            ram = int(resources.ram_available_mb or 0)
            vram = 0
            for gpu in resources.gpus:
                if (gpu.vram_free_mb or 0) > vram:
                    vram = int(gpu.vram_free_mb or 0)
                    backend = gpu.vendor or backend
            if device == "cpu":
                free = ram
                backend = "cpu"
            elif device == "vram":
                free = vram
            else:
                free = max(ram, vram)
        found.append(AuxCandidate(node.node_id, int(free or 0), backend, weights.get(node.node_id, 0), node.bandwidth_mbps))
    return found
