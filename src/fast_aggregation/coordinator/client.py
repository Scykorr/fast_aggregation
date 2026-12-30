"""HTTP-клиент к узлам. В тестах подменяется фейком."""

from __future__ import annotations

import ssl
import time
from typing import Protocol

import httpx

from fast_aggregation.errors import FastAggError
from fast_aggregation.netmeasure import megabits_per_second


class NodeClient(Protocol):
    def fetch(self, host: str, port: int) -> dict: ...

    def start_rpc(self, host: str, port: int, payload: dict) -> dict: ...

    def stop_rpc(self, host: str, port: int) -> dict: ...


class HttpNodeClient:
    def __init__(self, token: str = "", scheme: str = "http", verify: bool | str = True) -> None:
        self.token = token
        self.scheme = scheme
        self.verify = verify
        self._schemes: dict[tuple[str, int], str] = {}

    def fetch(self, host: str, port: int) -> dict:
        """Снимок узла. Сначала схема, которая уже сработала, иначе обычный HTTP.

        Узлы 0.6.0+23 говорят plain HTTP. HTTPS к ним даёт WRONG_VERSION_NUMBER.
        Если /v1/node не открылся, берём публичный /health: там те же ресурсы и RPC.
        """

        errors: list[str] = []
        for scheme in self._scheme_order(host, port):
            for path in ("/v1/node", "/health"):
                try:
                    data = self._call(scheme, host, port, "GET", path, timeout=5)
                except FastAggError as exc:
                    errors.append(str(exc))
                    if _transport_failure(str(exc)):
                        break
                    continue
                if isinstance(data, dict) and (isinstance(data.get("resources"), dict) or data.get("node_id")):
                    self._schemes[(host, port)] = scheme
                    return data
                errors.append(f"Узел {scheme}://{host}:{port}{path} вернул неожиданный ответ")
        raise FastAggError(errors[-1] if errors else f"Нет связи с узлом {host}:{port}")

    def start_rpc(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/rpc/start", timeout=600, json=payload)

    def set_rpc_cache(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/rpc/cache", timeout=120, json=payload)

    def move_rpc_cache(self, host: str, port: int) -> dict:
        return self._request_path("POST", host, port, "/v1/rpc/cache/move", timeout=600)

    def clear_rpc_cache(self, host: str, port: int) -> dict:
        return self._request_path("POST", host, port, "/v1/rpc/cache/clear", timeout=600)

    def stop_rpc(self, host: str, port: int) -> dict:
        return self._request_path("POST", host, port, "/v1/rpc/stop", timeout=60)

    def restart_rpc(self, host: str, port: int) -> dict:
        return self._request_path("POST", host, port, "/v1/rpc/restart", timeout=120)

    def start_aux(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/aux/start", timeout=60, json=payload, fallback_schemes=True)

    def model_exists(self, host: str, port: int, path: str) -> dict:
        data = self._request_path("POST", host, port, "/v1/models/exists", timeout=5, json={"path": path})
        return data if isinstance(data, dict) else {"present": False, "path": path}

    def stop_aux(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/aux/stop", timeout=60, json=payload, fallback_schemes=True)

    def weight_present(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/models/weight", timeout=20, json=payload, fallback_schemes=True)

    def request_update(self, host: str, port: int) -> dict:
        return self._request_path("POST", host, port, "/v1/maintenance/update", timeout=3)

    def model_status(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/models/status", timeout=30, json=payload)

    def upload_model(self, host: str, port: int, path, sha256: str, on_progress=None) -> dict:
        import httpx

        file_path = path
        size = file_path.stat().st_size

        def chunks():
            sent = 0
            with file_path.open("rb") as handle:
                while True:
                    block = handle.read(1024 * 1024)
                    if not block:
                        break
                    sent += len(block)
                    if on_progress is not None:
                        on_progress(sent, size)
                    yield block

        errors: list[str] = []
        for scheme in self._scheme_order(host, port):
            url = f"{scheme}://{host}:{port}/v1/models/upload"
            try:
                response = httpx.post(
                    url,
                    content=chunks(),
                    headers={**self._headers(), "X-File-Name": file_path.name, "X-Sha256": sha256},
                    timeout=httpx.Timeout(60.0, read=600.0),
                    verify=False if scheme == "http" else self.verify,
                    trust_env=False,
                )
            except (httpx.HTTPError, ssl.SSLError, OSError, TimeoutError) as exc:
                errors.append(f"Нет связи с узлом {url}: {exc}")
                continue
            if response.status_code >= 400:
                from fast_aggregation.errors import FastAggError

                raise FastAggError(f"Узел {url} ответил {response.status_code}: {response.text.strip()}")
            self._schemes[(host, port)] = scheme
            return response.json()
        from fast_aggregation.errors import FastAggError

        raise FastAggError(errors[-1] if errors else f"Нет связи с узлом {host}:{port}")

    def read_logs(self, host: str, port: int, role: str, errors_only: bool = False) -> dict:
        return self._request_path(
            "GET",
            host,
            port,
            f"/v1/logs?role={role}&errors={1 if errors_only else 0}",
            timeout=5,
        )

    def program_progress(self, host: str, port: int) -> dict | None:
        from fast_aggregation.errors import FastAggError

        try:
            data = self._request_path("GET", host, port, "/v1/program/progress", timeout=3)
        except FastAggError as exc:
            text = str(exc)
            if "404" in text or "405" in text:
                return None
            return None
        return data if isinstance(data, dict) else None

    def install_program(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/program/update", timeout=600, json=payload)

    def rollback_program(self, host: str, port: int) -> dict:
        return self._request_path("POST", host, port, "/v1/program/rollback", timeout=600)

    def set_power_limit(self, host: str, port: int, watts: int) -> dict:
        return self._request_path("POST", host, port, "/v1/power", timeout=20, json={"watts": int(watts)})

    def program_smoke(self, host: str, port: int) -> dict:
        try:
            return self._request_path("POST", host, port, "/v1/program/smoke", timeout=30)
        except Exception as exc:
            return {"ok": False, "detail": str(exc), "generated": False}

    def start_replica(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/replica/start", timeout=120, json=payload)

    def gpu_apps(self, host: str, port: int) -> dict:
        return self._request_path("GET", host, port, "/v1/gpu", timeout=4)

    def measure(self, host: str, port: int) -> dict[str, float]:
        scheme = self._schemes.get((host, port), self.scheme or "http")
        verify = False if scheme == "http" else self.verify
        started = time.perf_counter()
        httpx.get(f"{scheme}://{host}:{port}/health", timeout=3, verify=verify, trust_env=False)
        rtt_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        response = httpx.get(
            f"{scheme}://{host}:{port}/v1/bench?bytes=33554432",
            headers=self._headers(),
            timeout=20,
            verify=verify,
            trust_env=False,
        )
        response.raise_for_status()
        elapsed = max(time.perf_counter() - started, 1e-6)
        return {
            "health_ms": round(rtt_ms, 2),
            "bandwidth_mbps": round(megabits_per_second(len(response.content), elapsed), 2),
        }

    def _url(self, host: str, port: int, path: str) -> str:
        scheme = self._schemes.get((host, port), self.scheme)
        return f"{scheme}://{host}:{port}{path}"

    def _verify_for(self, host: str, port: int) -> bool | str:
        scheme = self._schemes.get((host, port), self.scheme)
        return self.verify if scheme == "https" else False

    def _headers(self) -> dict[str, str]:
        if not self.token:
            return {}
        return {"Authorization": f"Bearer {self.token}"}

    def _scheme_order(self, host: str, port: int) -> list[str]:
        remembered = self._schemes.get((host, port))
        if remembered in {"http", "https"}:
            preferred = remembered
        elif self.scheme in {"http", "https"}:
            preferred = self.scheme
        else:
            preferred = "http"
        other = "https" if preferred == "http" else "http"
        return [preferred, other]

    def _call(self, scheme: str, host: str, port: int, method: str, path: str, timeout: float, json: dict | None = None) -> dict:
        url = f"{scheme}://{host}:{port}{path}"
        verify = False if scheme == "http" else self.verify
        return _request(method, url, timeout, json=json, headers=self._headers(), verify=verify)

    def _request_path(
        self,
        method: str,
        host: str,
        port: int,
        path: str,
        timeout: float,
        json: dict | None = None,
        fallback_schemes: bool = True,
    ) -> dict:
        errors: list[str] = []
        schemes = self._scheme_order(host, port)
        for scheme in schemes:
            try:
                data = self._call(scheme, host, port, method, path, timeout, json=json)
            except FastAggError as exc:
                errors.append(str(exc))
                if _transport_failure(str(exc)):
                    continue
                raise
            self._schemes[(host, port)] = scheme
            return data
        raise FastAggError(errors[0] if errors else f"Нет связи с узлом {host}:{port}")

    def _request(self, method: str, url: str, timeout: float, json: dict | None = None) -> dict:
        return _request(method, url, timeout, json=json, headers=self._headers(), verify=self.verify)


def _transport_failure(message: str) -> bool:
    text = (message or "").lower()
    if message.startswith("Нет связи"):
        return True
    markers = (
        "wrong_version_number",
        "wrong version number",
        "ssl",
        "certificate",
        "tls",
        "protocol",
        "empty reply",
        "connect",
        "connection",
        "timed out",
        "timeout",
        "refused",
        "unreachable",
        "eof occurred",
        "вернул не json",
        "неожиданный ответ",
    )
    return any(marker in text for marker in markers)


def _request(
    method: str,
    url: str,
    timeout: float,
    json: dict | None = None,
    headers: dict[str, str] | None = None,
    verify: bool | str = True,
) -> dict:
    try:
        response = httpx.request(
            method,
            url,
            json=json,
            headers=headers,
            timeout=timeout,
            verify=verify,
            trust_env=False,
        )
    except (httpx.HTTPError, ssl.SSLError, OSError, TimeoutError) as exc:
        raise FastAggError(f"Нет связи с узлом {url}: {exc}") from exc
    if response.status_code >= 400:
        detail = response.text.strip()
        try:
            body = response.json()
            if isinstance(body, dict) and body.get("detail"):
                detail = str(body["detail"])
        except ValueError:
            pass
        raise FastAggError(f"Узел {url} ответил {response.status_code}: {detail}")
    try:
        data = response.json()
    except ValueError as exc:
        raise FastAggError(f"Узел {url} вернул не JSON") from exc
    if not isinstance(data, dict):
        raise FastAggError(f"Узел {url} вернул неожиданный ответ")
    return data
