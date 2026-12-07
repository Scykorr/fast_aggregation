"""Ubuntu runner: скрипт установки поднимает узел, координатор его принимает."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def _wait(url: str, timeout: float = 40) -> None:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            response = httpx.get(url, timeout=2, trust_env=False)
            if response.status_code == 200:
                return
            last = response.text[:200]
        except Exception as exc:
            last = str(exc)
        time.sleep(0.4)
    raise SystemExit(f"нет ответа {url}: {last}")


def main() -> None:
    base = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "fastagg-linux-node"
    coord = base / "coord"
    node = base / "node"
    prefix = base / "opt"
    coord.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CI"] = "1"
    env["FA_NO_PAUSE"] = "1"
    coordinator = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "fast_aggregation",
            "coordinator",
            "--port",
            "18091",
            "--no-participate",
            "--open",
            "--insecure-http",
            "--data-dir",
            str(coord),
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait("http://127.0.0.1:18091/health")
        subprocess.check_call(
            [
                "sh",
                str(ROOT / "packaging" / "linux" / "install-node.sh"),
                "--prefix",
                str(prefix),
                "--data",
                str(node),
                "--no-systemd",
                "--start",
                "--http-port",
                "47011",
            ],
            cwd=str(ROOT),
            env=env,
        )
        _wait("http://127.0.0.1:47011/health")
        with httpx.Client(trust_env=False, timeout=10) as client:
            login = client.post("http://127.0.0.1:18091/api/login", json={"name": "admin", "password": "admin"})
            login.raise_for_status()
            added = client.post("http://127.0.0.1:18091/api/nodes", json={"address": "127.0.0.1:47011"})
            if added.status_code >= 400:
                raise SystemExit(added.text[:400])
            body = added.json()
            if not (body.get("name") or body.get("host")):
                raise SystemExit(str(body)[:400])
        print("joined", body.get("name"), body.get("host"))
    finally:
        coordinator.terminate()
        pid = prefix / "fastagg-node.pid"
        if pid.is_file():
            subprocess.call(["kill", pid.read_text(encoding="utf-8").strip()])


if __name__ == "__main__":
    main()
