"""Долгоживущий процесс llama.cpp с кольцевым буфером журнала."""

from __future__ import annotations

import logging
import os
import subprocess
import threading
from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path

log = logging.getLogger("fast_aggregation")

_RUNTIME_NAMES = frozenset(
    {
        "ggml-rpc-server",
        "ggml-rpc-server.exe",
        "llama-server",
        "llama-server.exe",
    }
)


class ManagedProcess:
    def __init__(self, args: list[str], *, cwd: Path | None, log_path: Path, env: dict[str, str] | None = None) -> None:
        self.args = list(args)
        self.cwd = cwd
        self.log_path = log_path
        self.env = env
        self._proc: subprocess.Popen[str] | None = None
        self._lines: deque[str] = deque(maxlen=400)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if self.running():
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        environment = os.environ.copy()
        environment.setdefault("GGML_RPC_NO_RDMA", "1")
        if self.env:
            environment.update(self.env)
        self._proc = subprocess.Popen(
            self.args,
            cwd=str(self.cwd) if self.cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=environment,
            creationflags=creationflags,
        )
        self._thread = threading.Thread(target=self._pump, name="fa-proc-log", daemon=True)
        self._thread.start()

    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def exit_code(self) -> int | None:
        if self._proc is None:
            return None
        return self._proc.poll()

    def pid(self) -> int | None:
        if self._proc is None:
            return None
        return self._proc.pid

    def stop(self, timeout: float = 8) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                kill_process_tree(proc.pid)
                try:
                    proc.kill()
                except OSError:
                    pass
                proc.wait(timeout=3)
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._proc = None

    def kill(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            kill_process_tree(proc.pid)
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._proc = None

    def tail(self, limit: int = 80) -> list[str]:
        with self._lock:
            rows = list(self._lines)
        if limit <= 0:
            return rows
        return rows[-limit:]

    def _pump(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        with self.log_path.open("a", encoding="utf-8", errors="replace") as handle:
            for line in proc.stdout:
                clean = line.rstrip("\r\n")
                with self._lock:
                    self._lines.append(clean)
                handle.write(line)
            handle.flush()


def kill_process_tree(pid: int) -> None:
    """Гасит процесс и его потомков. psutil может не увидеть уже завершившийся pid."""

    import psutil

    try:
        proc = psutil.Process(pid)
    except psutil.Error:
        return
    for child in proc.children(recursive=True):
        try:
            child.kill()
        except psutil.Error:
            continue
    try:
        proc.kill()
    except psutil.Error:
        return


def reap_orphaned_servers(
    runtimes_dir: Path,
    *,
    listing: Callable[[], Iterable[tuple[int, str]]] | None = None,
    kill: Callable[[int], None] | None = None,
) -> list[int]:
    """Останавливает ggml-rpc-server и llama-server, запущенные из каталога сборок.

    Совпадение только по пути исполняемого файла под ``runtimes_dir``. Чужие
    llama-server из других каталогов не трогаются.
    """

    root = Path(runtimes_dir).resolve()
    rows = list((listing or process_executables)())
    stopper = kill or kill_process_tree
    stopped: list[int] = []
    for pid, exe in rows:
        path = _exe_path(exe)
        if path is None or path.name.lower() not in _RUNTIME_NAMES:
            continue
        if not _is_under(path, root):
            continue
        log.info(
            "Останавливаю осиротевший %s, pid %s: процесс из %s остался после прошлого запуска и занимает видеопамять",
            path.name,
            pid,
            root,
        )
        stopper(int(pid))
        stopped.append(int(pid))
    return stopped


def process_executables() -> list[tuple[int, str]]:
    import psutil

    found: list[tuple[int, str]] = []
    for proc in psutil.process_iter(["pid", "exe"]):
        try:
            exe = proc.info.get("exe") or ""
            pid = int(proc.info["pid"])
        except (psutil.Error, TypeError, ValueError, KeyError):
            continue
        if exe:
            found.append((pid, str(exe)))
    return found


def _exe_path(exe: str) -> Path | None:
    text = str(exe or "").strip()
    if not text:
        return None
    try:
        return Path(text).resolve()
    except OSError:
        return None


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        left = os.path.normcase(os.path.abspath(str(path)))
        right = os.path.normcase(os.path.abspath(str(root)))
        return left == right or left.startswith(right.rstrip("\\/") + os.sep)
