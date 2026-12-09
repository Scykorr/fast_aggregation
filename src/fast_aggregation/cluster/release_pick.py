"""Какой готовый установщик прикладывать к выпуску GitHub.

Номер сборки workflow «Release small installer» не используется: у тега v0.7.1
он дал b1, у v0.7.2 — b2, и файлы пришлось менять вручную. Берётся артефакт
успешного прогона Windows installer того же коммита. Прогон, который запустил
сам тег, пропускается.
"""

from __future__ import annotations

from fast_aggregation.cluster.rollout import version_from_installer_name
from fast_aggregation.version import version_parts


def is_small_installer(name: str) -> bool:
    lowered = (name or "").lower()
    return lowered.startswith("fastagg-setup-") and "cuda" not in lowered and not lowered.endswith(".sha256")


def choose_artifact(runs: list[dict], *, tag: str) -> dict | None:
    """Самый старший маленький установщик. Прогон с веткой, равной тегу, не берём."""

    best: dict | None = None
    best_key: tuple[int, int, int, int] | None = None
    tag_name = (tag or "").strip()
    for run in runs:
        if not isinstance(run, dict):
            continue
        if str(run.get("conclusion") or "") not in {"success", ""}:
            continue
        if str(run.get("status") or "completed") not in {"completed", ""}:
            continue
        branch = str(run.get("head_branch") or "")
        if tag_name and branch == tag_name:
            continue
        for artifact in run.get("artifacts") or []:
            if not isinstance(artifact, dict):
                continue
            name = str(artifact.get("name") or "")
            if not is_small_installer(name):
                continue
            key = version_parts(version_from_installer_name(name))
            if best_key is None or key > best_key:
                best_key = key
                best = {"run_id": run.get("id"), "name": name, "version": version_from_installer_name(name)}
    return best
