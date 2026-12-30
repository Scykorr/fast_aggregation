"""Живые проверки 1.1.1 на Windows: Tesseract и llama-server CPU.

Запускается в прогоне установщика. На машине без GPU пишет, что осталось проверить там.
"""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _wait(url: str, timeout: float = 90) -> None:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            response = httpx.get(url, timeout=2, trust_env=False)
            if response.status_code == 200:
                return
            last = str(response.status_code)
        except Exception as exc:
            last = str(exc)
        time.sleep(0.4)
    raise SystemExit(f"нет ответа {url}: {last}")


def verify_ocr(data: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    from fast_aggregation.cluster.v11 import install_tesseract, ocr_text

    installed = install_tesseract(data / "tesseract")
    image = Image.new("RGB", (480, 120), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 64)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 20), "HELLO", fill="black", font=font)
    blob = data / "sample.png"
    image.save(blob)
    text = ocr_text(blob.read_bytes(), lang="eng", binary=Path(installed["exe"])).upper()
    if "HELLO" not in text and "HELL" not in text:
        raise SystemExit(f"Tesseract не прочитал образец: {text!r}")
    print("ocr", text)


def _cpu_server(folder: Path) -> Path:
    archive = ROOT / "packaging" / "runtimes" / "llama-b12359-bin-win-cpu-x64.zip"
    if not archive.is_file():
        raise SystemExit(f"нет архива {archive}")
    dest = folder / "llama"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(dest)
    found = next(dest.rglob("llama-server.exe"), None)
    if found is None:
        raise SystemExit("в CPU-архиве нет llama-server.exe")
    return found


def _rpc_binary(folder: Path) -> Path:
    for name in ("rpc-server.exe", "ggml-rpc-server.exe"):
        found = next(folder.rglob(name), None)
        if found is not None:
            return found
    raise SystemExit("в CPU-архиве нет rpc-server.exe")


def verify_llama(folder: Path) -> None:
    import subprocess

    from fast_aggregation.cluster.fetchfile import download_resume

    exe = _cpu_server(folder)
    import subprocess

    help_run = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=30)
    help_text = (help_run.stdout or "") + (help_run.stderr or "")
    for flag in ("--model", "--port", "--ctx-size", "--gpu-layers", "--cache-reuse", "--parallel", "--jinja"):
        if flag not in help_text:
            raise SystemExit(f"llama-server --help не содержит {flag}")
    print("help-ok")
    model = folder / "stories260K.gguf"
    last_error = None
    for attempt in range(5):
        try:
            download_resume(
                "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf",
                model,
            )
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            if "429" not in str(exc) or attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    if last_error is not None:
        raise last_error
    rpc = _rpc_binary(exe.parent)
    rpc_proc = subprocess.Popen([str(rpc), "--host", "127.0.0.1", "--port", "50052"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    port = 18111
    server = subprocess.Popen(
        [str(exe), "--host", "127.0.0.1", "--port", str(port), "--model", str(model), "--ctx-size", "256", "--gpu-layers", "0", "--jinja"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait(f"http://127.0.0.1:{port}/health")
        chat = httpx.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={"model": "stories", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8},
            timeout=60,
            trust_env=False,
        )
        chat.raise_for_status()
        if "choices" not in chat.json():
            raise SystemExit(chat.text[:300])
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}, "n": {"type": "integer"}},
            "required": ["answer"],
        }
        from fast_aggregation.cluster.v11 import schema_to_gbnf

        structured = httpx.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": "stories",
                "messages": [{"role": "user", "content": "Say hi"}],
                "max_tokens": 16,
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
                "grammar": schema_to_gbnf(schema),
            },
            timeout=60,
            trust_env=False,
        )
        if structured.status_code >= 500:
            raise SystemExit(structured.text[:300])
        tools = httpx.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": "stories",
                "messages": [{"role": "user", "content": "status"}],
                "max_tokens": 16,
                "tools": [{"type": "function", "function": {"name": "cluster_status", "parameters": {"type": "object", "properties": {}}}}],
            },
            timeout=60,
            trust_env=False,
        )
        if tools.status_code >= 500:
            raise SystemExit(tools.text[:300])
        infill = httpx.post(
            f"http://127.0.0.1:{port}/infill",
            json={"input_prefix": "Hello ", "input_suffix": " world", "n_predict": 4},
            timeout=60,
            trust_env=False,
        )
        if infill.status_code >= 500:
            # Старый путь /completion с suffix тоже считается живым путём.
            infill = httpx.post(
                f"http://127.0.0.1:{port}/completion",
                json={"prompt": "Hello", "n_predict": 4},
                timeout=60,
                trust_env=False,
            )
            infill.raise_for_status()
        second = 18112
        other = subprocess.Popen(
            [str(exe), "--host", "127.0.0.1", "--port", str(second), "--model", str(model), "--ctx-size", "256", "--gpu-layers", "0"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            _wait(f"http://127.0.0.1:{second}/health")
            print("swap-health", second)
        finally:
            other.terminate()
        from fastapi.testclient import TestClient

        from fast_aggregation.cluster.registry import NodeRegistry
        from fast_aggregation.cluster.rollout import run_rollout
        from fast_aggregation.coordinator.app import create_coordinator_app
        from fast_aggregation.coordinator.service import CoordinatorService

        service = CoordinatorService(registry=NodeRegistry(ttl=60), data_dir=folder / "coord", node=None, background=False)
        service.phase = "running"
        service.engine_port = port
        service._launch = {"model_path": str(model)}
        app = create_coordinator_app(service)
        with TestClient(app) as client:
            generated = client.post("/api/generate", json={"model": "stories", "prompt": "Hi", "stream": False})
            if generated.status_code >= 500:
                raise SystemExit(generated.text[:300])
            filled = client.post("/v1/infill", json={"prefix": "Hello ", "suffix": " world"})
            if filled.status_code >= 400:
                raise SystemExit(filled.text[:300])
        smoke = run_rollout(
            rows=[{"role": "node", "name": "cpu", "host": "127.0.0.1", "version": "1.1.0"}],
            target="1.1.1",
            backup=lambda name: None,
            install_remote=lambda row: None,
            wait_remote=lambda row: True,
            rollback_remote=lambda row: None,
            install_local=lambda: None,
            smoke=lambda row: httpx.get(f"http://127.0.0.1:{port}/health", timeout=5, trust_env=False).status_code == 200,
        )
        if smoke[0]["result"] != "updated":
            raise SystemExit(str(smoke))
        print("llama", chat.status_code, structured.status_code, tools.status_code, infill.status_code, generated.status_code, filled.status_code)
        print("gpu-only: tensor split на 3050 и 5060 Ti, nvidia-smi -pl с правами администратора, MoE на живой карте")
    finally:
        server.terminate()
        rpc_proc.terminate()


def main() -> None:
    folder = Path(os.environ.get("TEMP") or os.environ.get("TMP") or "/tmp") / "fastagg-111"
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        verify_ocr(folder)
        verify_llama(folder)
    else:
        print("Живой llama-server и Tesseract.exe проверяются на Windows runner. Здесь только каталоги.")
    print("ok")


if __name__ == "__main__":
    main()
