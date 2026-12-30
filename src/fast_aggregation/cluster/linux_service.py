"""Userspace-сервис Linux без sudo: systemd --user и скрипты start/stop/status."""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path


UNIT_NAME = "fastagg-coordinator.service"


def default_unit_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / UNIT_NAME


def scripts_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "bin"


def build_exec_start(
    *,
    python: str | None = None,
    data_dir: Path,
    bind: str = "127.0.0.1",
    ui_port: int | None = None,
    api_port: int | None = None,
    llm_port: int | None = None,
    rpc_port: int | None = None,
    node_port: int | None = None,
    llama_bin_dir: str | None = None,
    max_vram_gb: float | None = None,
    extra_args: list[str] | None = None,
) -> list[str]:
    exe = python or sys.executable or "python3"
    argv = [exe, "-m", "fast_aggregation", "coordinator", "--data-dir", str(Path(data_dir)), "--bind", bind]
    if ui_port:
        argv.extend(["--ui-port", str(int(ui_port))])
    if api_port:
        argv.extend(["--api-port", str(int(api_port))])
    if llm_port:
        argv.extend(["--llm-port", str(int(llm_port))])
    if rpc_port:
        argv.extend(["--rpc-port", str(int(rpc_port))])
    if node_port:
        argv.extend(["--node-port", str(int(node_port))])
    if llama_bin_dir:
        argv.extend(["--llama-bin-dir", str(llama_bin_dir)])
    if max_vram_gb:
        argv.extend(["--max-vram-gb", str(max_vram_gb)])
    if extra_args:
        argv.extend(list(extra_args))
    return argv


def unit_text(exec_start: list[str], *, data_dir: Path, description: str = "fast_aggregation coordinator") -> str:
    workdir = str(Path(data_dir))
    command = " ".join(shlex.quote(part) for part in exec_start)
    env_lines = [
        "Environment=PYTHONUNBUFFERED=1",
    ]
    bin_dir = os.environ.get("FASTAGG_LLAMA_BIN_DIR")
    if bin_dir:
        env_lines.append(f"Environment=FASTAGG_LLAMA_BIN_DIR={shlex.quote(bin_dir)}")
    return "\n".join(
        [
            "[Unit]",
            f"Description={description}",
            "After=network-online.target",
            "Wants=network-online.target",
            "",
            "[Service]",
            "Type=simple",
            f"WorkingDirectory={shlex.quote(workdir)}",
            *env_lines,
            f"ExecStart={command}",
            "Restart=on-failure",
            "RestartSec=5",
            "",
            "[Install]",
            "WantedBy=default.target",
            "",
        ]
    )


def script_texts(exec_start: list[str], *, unit_path: Path) -> dict[str, str]:
    command = " ".join(shlex.quote(part) for part in exec_start)
    unit = shlex.quote(str(unit_path))
    start = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f'UNIT={unit}',
            'if command -v systemctl >/dev/null 2>&1; then',
            '  systemctl --user daemon-reload || true',
            '  systemctl --user enable --now "$(basename "$UNIT")" || systemctl --user start "$(basename "$UNIT")"',
            '  systemctl --user status "$(basename "$UNIT")" --no-pager || true',
            "  exit 0",
            "fi",
            f"exec {command}",
            "",
        ]
    )
    stop = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f'UNIT={unit}',
            'if command -v systemctl >/dev/null 2>&1; then',
            '  systemctl --user stop "$(basename "$UNIT")" || true',
            '  exit 0',
            "fi",
            'echo "systemctl --user недоступен: остановите процесс fastagg вручную"',
            "",
        ]
    )
    status = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f'UNIT={unit}',
            'if command -v systemctl >/dev/null 2>&1; then',
            '  systemctl --user status "$(basename "$UNIT")" --no-pager',
            "  exit $?",
            "fi",
            'pgrep -af "fast_aggregation|fastagg" || true',
            "",
        ]
    )
    return {"start_fastagg.sh": start, "stop_fastagg.sh": stop, "status_fastagg.sh": status}


def write_user_service(
    data_dir: Path,
    *,
    bind: str = "127.0.0.1",
    ui_port: int | None = None,
    api_port: int | None = None,
    llm_port: int | None = None,
    rpc_port: int | None = None,
    node_port: int | None = None,
    llama_bin_dir: str | None = None,
    max_vram_gb: float | None = None,
    unit_path: Path | None = None,
    extra_args: list[str] | None = None,
) -> dict:
    target_unit = Path(unit_path) if unit_path else default_unit_path()
    exec_start = build_exec_start(
        data_dir=data_dir,
        bind=bind,
        ui_port=ui_port,
        api_port=api_port,
        llm_port=llm_port,
        rpc_port=rpc_port,
        node_port=node_port,
        llama_bin_dir=llama_bin_dir,
        max_vram_gb=max_vram_gb,
        extra_args=extra_args,
    )
    text = unit_text(exec_start, data_dir=data_dir)
    target_unit.parent.mkdir(parents=True, exist_ok=True)
    target_unit.write_text(text, encoding="utf-8")
    folder = scripts_dir(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    written = {"unit": str(target_unit), "scripts": {}}
    for name, body in script_texts(exec_start, unit_path=target_unit).items():
        path = folder / name
        path.write_text(body, encoding="utf-8")
        try:
            path.chmod(0o755)
        except OSError:
            pass
        written["scripts"][name] = str(path)
    written["hint"] = (
        "Без sudo: systemctl --user daemon-reload && systemctl --user enable --now fastagg-coordinator.service "
        f"или запустите {folder / 'start_fastagg.sh'}"
    )
    written["exec_start"] = exec_start
    return written
