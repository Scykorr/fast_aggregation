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
            ensure_kill_job()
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
        _assign_pid(self._proc.pid)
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
                self._force_end(proc)
        if proc.poll() is None:
            self._force_end(proc)
        if self._thread is not None:
            self._thread.join(timeout=2)
        if proc.poll() is not None:
            self._proc = None

    def kill(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            self._force_end(proc)
        if self._thread is not None:
            self._thread.join(timeout=2)
        if proc.poll() is not None:
            self._proc = None

    def _force_end(self, proc: subprocess.Popen[str]) -> None:
        kill_process_tree(proc.pid)
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            kill_process_tree(proc.pid)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass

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


def pid_alive(pid: int) -> bool:
    """Жив ли процесс. На Windows одного кода выхода мало: проверяем сам pid."""

    if int(pid or 0) <= 0:
        return False
    try:
        import psutil

        proc = psutil.Process(int(pid))
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except Exception:
        pass
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True


def kill_process_tree(pid: int) -> None:
    """Гасит процесс и его потомков. psutil может не увидеть уже завершившийся pid."""

    import psutil

    try:
        proc = psutil.Process(pid)
    except psutil.Error:
        proc = None
    if proc is not None:
        for child in proc.children(recursive=True):
            try:
                child.kill()
            except psutil.Error:
                continue
        try:
            proc.kill()
        except psutil.Error:
            pass
    if pid_alive(pid):
        try:
            os.kill(int(pid), 9)
        except OSError:
            pass


KILL_ON_JOB_CLOSE = 0x2000


def ensure_kill_job():
    """Windows Job Object: при закрытии консоли потомки llama.cpp завершаются вместе с нами."""

    if os.name != "nt":
        return None
    global _KILL_JOB
    if _KILL_JOB:
        return _KILL_JOB
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    kernel.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    kernel.SetInformationJobObject.restype = ctypes.c_bool
    kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel.AssignProcessToJobObject.restype = ctypes.c_bool
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle.restype = ctypes.c_bool
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        return None
    info = Extended()
    info.BasicLimitInformation.LimitFlags = KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        kernel.CloseHandle(job)
        return None
    kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())
    _KILL_JOB = job
    return job


def _assign_pid(pid: int | None) -> None:
    """Кладёт уже запущенный процесс в Job Object. На других ОС ничего не делает."""

    if os.name != "nt" or not _KILL_JOB or not pid:
        return
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel.AssignProcessToJobObject.restype = ctypes.c_bool
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle.restype = ctypes.c_bool
    handle = kernel.OpenProcess(0x0100 | 0x0001, False, int(pid))
    if not handle:
        return
    try:
        kernel.AssignProcessToJobObject(_KILL_JOB, handle)
    finally:
        kernel.CloseHandle(handle)


def install_close_handler(callback) -> bool:
    """CTRL_CLOSE_EVENT, завершение сеанса и выключение Windows. На других ОС ничего не делает."""

    if os.name != "nt" or callback is None:
        return False
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)
    def _handler(event):
        if event in {2, 5, 6}:
            try:
                callback()
            except Exception:
                pass
            return True
        return False

    global _CLOSE_HANDLER
    _CLOSE_HANDLER = _handler
    prototype = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)
    kernel.SetConsoleCtrlHandler.argtypes = [prototype, ctypes.c_bool]
    kernel.SetConsoleCtrlHandler.restype = ctypes.c_bool
    return bool(kernel.SetConsoleCtrlHandler(_handler, True))


_KILL_JOB = None
_CLOSE_HANDLER = None


def remember_server_pid(data_dir: Path, pid: int) -> None:
    path = Path(data_dir) / "servers.pids"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{int(pid)}\n")


def reap_orphaned_servers(
    runtimes_dir: Path,
    *,
    listing: Callable[[], Iterable[tuple[int, str]]] | None = None,
    kill: Callable[[int], None] | None = None,
    pid_file: Path | None = None,
) -> list[int]:
    """Останавливает llama-server и rpc-server из нашего каталога сборок.

    Совпадение по пути под ``runtimes_dir`` либо по pid-файлу, если текущий
    исполняемый файл всё ещё лежит там же. Чужой llama-server из другого
    каталога не трогается, даже если его pid когда-то попал в файл.
    """

    root = Path(runtimes_dir).resolve()
    rows = list((listing or process_executables)())
    remembered = _read_pid_file(pid_file)
    stopper = kill or kill_process_tree
    stopped: list[int] = []
    for pid, exe in rows:
        path = _exe_path(exe)
        if path is None or not _is_under(path, root):
            continue
        named = path.name.lower() in _RUNTIME_NAMES
        if not named and int(pid) not in remembered:
            continue
        log.info(
            "Останавливаю осиротевший %s, pid %s: процесс из %s остался после прошлого запуска и занимает видеопамять",
            path.name,
            pid,
            root,
        )
        stopper(int(pid))
        if kill is None and pid_alive(int(pid)):
            kill_process_tree(int(pid))
        if kill is not None or not pid_alive(int(pid)):
            stopped.append(int(pid))
    return stopped


def _read_pid_file(path: Path | None) -> set[int]:
    if path is None or not Path(path).is_file():
        return set()
    found: set[int] = set()
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if text.isdigit():
            found.add(int(text))
    return found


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
