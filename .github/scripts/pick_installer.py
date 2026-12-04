"""Скачать утверждённый маленький установщик этого коммита и положить рядом SHA256.

Запуск из корня репозитория:
  python .github/scripts/pick_installer.py --sha SHA --tag v0.8.0 --out dist/release
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fast_aggregation.cluster.release_pick import choose_artifact  # noqa: E402


def _gh_json(args: list[str]) -> dict | list:
    completed = subprocess.run(["gh", "api", *args], check=True, capture_output=True, text=True)
    return json.loads(completed.stdout or "null")


def collect_runs(repo: str, sha: str) -> list[dict]:
    payload = _gh_json([f"repos/{repo}/actions/workflows/windows-installer.yml/runs?head_sha={sha}&per_page=30"])
    runs = payload.get("workflow_runs") if isinstance(payload, dict) else []
    chosen = []
    for run in runs or []:
        if run.get("conclusion") != "success":
            continue
        artifacts = _gh_json([f"repos/{repo}/actions/runs/{run['id']}/artifacts"])
        chosen.append(
            {
                "id": run.get("id"),
                "head_branch": run.get("head_branch") or "",
                "conclusion": run.get("conclusion") or "",
                "status": run.get("status") or "",
                "artifacts": [{"name": item.get("name") or ""} for item in (artifacts.get("artifacts") or [])],
            }
        )
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    repo = os.environ.get("GITHUB_REPOSITORY") or "Scykorr/fast_aggregation"
    picked = choose_artifact(collect_runs(repo, args.sha), tag=args.tag)
    if picked is None:
        print("Нет готового маленького установщика для этого коммита. Дождитесь прогона Windows installer.", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gh", "run", "download", str(picked["run_id"]), "--repo", repo, "--name", picked["name"], "--dir", str(out)],
        check=True,
    )
    exe = next(out.glob("*.exe"))
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    (out / f"{exe.name}.sha256").write_text(f"{digest}  {exe.name}\n", encoding="ascii")
    print(picked["name"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
