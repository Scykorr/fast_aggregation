"""Запуск внешних утилит инвентаризации. В тестах подменяется."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def decode_output(data: bytes | str | None) -> str:
    """utf-8, затем cp866 и cp1251: так говорит консоль русской Windows."""

    if data is None:
        return ""
    if isinstance(data, str):
        return data
    if not data:
        return ""
    for encoding in ("utf-8", "cp866", "cp1251"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "replace")


def resolve_tool(name: str, found: str | None, system_root: str, exists: set[str]) -> str | None:
    """Имя из PATH, иначе полный путь в System32.

    Автозапуск onefile часто получает урезанный PATH, а nvidia-smi лежит
    в C:\\Windows\\System32\\nvidia-smi.exe.
    """

    if found:
        return found
    lowered = name.lower()
    if lowered in {"nvidia-smi", "nvidia-smi.exe"}:
        filename = "nvidia-smi.exe"
    elif lowered in {"powershell", "powershell.exe"}:
        filename = "powershell.exe"
    else:
        return None
    candidate = system_root.rstrip("\\/") + "\\System32\\" + filename
    if candidate in exists:
        return candidate
    return None


class SubprocessRunner:
    def resolve(self, name: str) -> str | None:
        system_root = os.environ.get("SystemRoot", r"C:\Windows")
        found = shutil.which(name)
        if os.name != "nt":
            return found
        filename = "powershell.exe" if "powershell" in name.lower() else "nvidia-smi.exe"
        candidate = system_root.rstrip("\\/") + "\\System32\\" + filename
        exists = {candidate} if Path(candidate).is_file() else set()
        return resolve_tool(name, found, system_root, exists)

    def which(self, name: str) -> bool:
        if self.resolve(name) is not None:
            return True
        return shutil.which(name) is not None

    def run(self, args: list[str], timeout: float) -> CommandResult:
        command = list(args)
        if command:
            found = self.resolve(command[0])
            if found:
                command[0] = found
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
                **_windows_kwargs(),
            )
        except FileNotFoundError:
            return CommandResult(127, "", "not found")
        except subprocess.TimeoutExpired as exc:
            return CommandResult(124, decode_output(exc.stdout), "timeout")
        return CommandResult(
            completed.returncode,
            decode_output(completed.stdout),
            decode_output(completed.stderr),
        )


class FakeRunner:
    """Ответы по имени исполняемого файла. Для тестов Windows-веток на Linux."""

    def __init__(
        self,
        responses: dict[str, CommandResult] | None = None,
        present: set[str] | None = None,
    ) -> None:
        self.responses = responses or {}
        self.present = present or set(self.responses)
        self.calls: list[list[str]] = []

    def which(self, name: str) -> bool:
        return name in self.present

    def run(self, args: list[str], timeout: float) -> CommandResult:
        del timeout
        self.calls.append(list(args))
        key = args[0] if args else ""
        if key not in self.responses:
            return CommandResult(127, "", "not found")
        return self.responses[key]


def _windows_kwargs() -> dict:
    if os.name != "nt":
        return {}
    flag = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flag}
