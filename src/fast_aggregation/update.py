"""Обновление дерева исходников: git pull и pip install -e . Ничего не трогает при локальных правках."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

from fast_aggregation.errors import FastAggError

Runner = Callable[[list[str]], tuple[int, str, str]]


def source_root() -> Path | None:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists() and (parent / "pyproject.toml").is_file():
            return parent
    return None


def inspect_worktree(repo: Path, run: Runner) -> None:
    code, out, err = run(["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"])
    if code != 0 or out.strip() != "true":
        raise FastAggError("Это не git-дерево. Обновление не запускалось, файлы на месте.")
    code, dirty, err = run(["git", "-C", str(repo), "status", "--porcelain"])
    if code != 0:
        raise FastAggError(f"git status не выполнился: {err or dirty}")
    if dirty.strip():
        raise FastAggError("Есть локальные изменения. git pull не выполнен, чтобы ничего не сломать.")


def current_commit(repo: Path, run: Runner) -> str:
    code, out, err = run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"])
    if code != 0:
        raise FastAggError(err or out or "не удалось прочитать коммит")
    return out.strip()


def read_local_commit(repo: Path | None) -> str:
    """Только локальный git, без сети. Пустая строка, если дерева нет."""

    if repo is None:
        return ""
    import subprocess

    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=1,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def subprocess_runner(args: list[str]) -> tuple[int, str, str]:
    import subprocess

    try:
        completed = subprocess.run(args, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, "", str(exc)
    return completed.returncode, completed.stdout, completed.stderr


def pull_and_install(repo: Path, python: str, run: Runner, *, online: bool = True) -> str:
    if not online:
        from fast_aggregation.recovery import DEFER_UPDATE

        raise FastAggError(DEFER_UPDATE)
    inspect_worktree(repo, run)
    code, out, err = run(["git", "-C", str(repo), "pull", "--ff-only"])
    if code != 0:
        raise FastAggError(f"git pull не прошёл, дерево не переписано: {err or out}")
    code, out, err = run([python, "-m", "pip", "install", "-e", str(repo)])
    if code != 0:
        raise FastAggError(f"pip install -e . не прошёл: {err or out}")
    return current_commit(repo, run)


def restart_command() -> list[str]:
    return [sys.executable, "-m", "fast_aggregation", *sys.argv[1:]]


def version_report(local_commit: str, nodes: list[dict]) -> list[dict]:
    """nodes: {node, commit, version}. Пустой commit — узел не ответил."""

    rows = []
    for node in nodes:
        commit = str(node.get("commit") or "")
        mismatch = bool(commit) and commit != local_commit
        rows.append(
            {
                "node": node.get("node") or node.get("node_id"),
                "commit": commit,
                "version": node.get("version") or "",
                "mismatch": mismatch or not commit,
                "detail": ""
                if commit == local_commit
                else ("нет ответа" if not commit else f"коммит {commit}, у координатора {local_commit}"),
            }
        )
    return rows
