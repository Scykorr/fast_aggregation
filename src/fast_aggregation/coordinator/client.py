"""HTTP-клиент к узлам. В тестах подменяется фейком."""

from __future__ import annotations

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
        return self._request_path("GET", host, port, "/v1/node", timeout=5)

    def start_rpc(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/rpc/start", timeout=600, json=payload)

    def stop_rpc(self, host: str, port: int) -> dict:
        return self._request_path("POST", host, port, "/v1/rpc/stop", timeout=60)

    def start_aux(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/aux/start", timeout=60, json=payload)

    def stop_aux(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/aux/stop", timeout=60, json=payload)

    def request_update(self, host: str, port: int) -> dict:
        return self._request_path("POST", host, port, "/v1/maintenance/update", timeout=3)

    def model_status(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/models/status", timeout=30, json=payload)

    def upload_model(self, host: str, port: int, path, sha256: str, on_progress=None) -> dict:
        import httpx

        file_path = path
        size = file_path.stat().st_size
        sent = 0

        def chunks():
            nonlocal sent
            with file_path.open("rb") as handle:
                while True:
                    block = handle.read(1024 * 1024)
                    if not block:
                        break
                    sent += len(block)
                    if on_progress is not None:
                        on_progress(sent, size)
                    yield block

        url = self._url(host, port, "/v1/models/upload")
        try:
            response = httpx.post(
                url,
                content=chunks(),
                headers={**self._headers(), "X-File-Name": file_path.name, "X-Sha256": sha256},
                timeout=httpx.Timeout(60.0, read=600.0),
                verify=self._verify_for(host, port),
            )
        except httpx.HTTPError as exc:
            from fast_aggregation.errors import FastAggError

            raise FastAggError(f"Нет связи с узлом {url}: {exc}") from exc
        if response.status_code >= 400:
            from fast_aggregation.errors import FastAggError

            raise FastAggError(f"Узел {url} ответил {response.status_code}: {response.text.strip()}")
        return response.json()

    def start_replica(self, host: str, port: int, payload: dict) -> dict:
        return self._request_path("POST", host, port, "/v1/replica/start", timeout=120, json=payload)

    def measure(self, host: str, port: int) -> dict[str, float]:
        started = time.perf_counter()
        httpx.get(self._url(host, port, "/health"), timeout=3, verify=self.verify)
        rtt_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        response = httpx.get(
            self._url(host, port, "/v1/bench?bytes=524288"),
            headers=self._headers(),
            timeout=10,
            verify=self.verify,
        )
        response.raise_for_status()
        elapsed = max(time.perf_counter() - started, 1e-6)
        return {
            "rtt_ms": round(rtt_ms, 2),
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

    def _request_path(
        self,
        method: str,
        host: str,
        port: int,
        path: str,
        timeout: float,
        json: dict | None = None,
    ) -> dict:
        preferred = self._schemes.get((host, port), self.scheme)
        schemes = [preferred]
        other = "http" if preferred == "https" else "https"
        if other not in schemes:
            schemes.append(other)
        errors: list[str] = []
        for scheme in schemes:
            url = f"{scheme}://{host}:{port}{path}"
            verify = self.verify if scheme == "https" else False
            try:
                data = _request(method, url, timeout, json=json, headers=self._headers(), verify=verify)
            except FastAggError as exc:
                errors.append(str(exc))
                if not _transport_failure(str(exc)):
                    raise
                continue
            self._schemes[(host, port)] = scheme
            return data
        raise FastAggError(errors[-1] if errors else f"Нет связи с узлом {host}:{port}")

    def _request(self, method: str, url: str, timeout: float, json: dict | None = None) -> dict:
        return _request(method, url, timeout, json=json, headers=self._headers(), verify=self.verify)


def _transport_failure(message: str) -> bool:
    if message.startswith("Нет связи"):
        return True
    return "вернул не JSON" in message or "неожиданный ответ" in message


def _request(
    method: str,
    url: str,
    timeout: float,
    json: dict | None = None,
    headers: dict[str, str] | None = None,
    verify: bool | str = True,
) -> dict:
    try:
        response = httpx.request(method, url, json=json, headers=headers, timeout=timeout, verify=verify)
    except httpx.HTTPError as exc:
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
