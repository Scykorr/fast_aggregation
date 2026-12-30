"""Очередь загрузок GGUF: пауза, лимит скорости и продолжение после перезапуска."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fast_aggregation.models_pull import ModelPuller, RemoteFile


def queue_path(data_dir: Path) -> Path:
    return Path(data_dir) / "pull-queue.json"


def load_queue(data_dir: Path) -> dict:
    path = queue_path(data_dir)
    if not path.is_file():
        return {"status": "idle", "files": [], "speed_mb_s": 0}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"status": "idle", "files": [], "speed_mb_s": 0}
    return data if isinstance(data, dict) else {"status": "idle", "files": [], "speed_mb_s": 0}


def save_queue(data_dir: Path, payload: dict) -> None:
    path = queue_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def files_from_queue(payload: dict) -> list[RemoteFile]:
    rows = []
    for item in payload.get("files") or []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        rows.append(
            RemoteFile(
                path=str(item.get("path") or item.get("name") or "model.gguf"),
                url=str(item["url"]),
                size=item.get("size"),
                sha256=item.get("sha256"),
            )
        )
    return rows


class PullQueue:
    def __init__(self, puller: ModelPuller) -> None:
        self.puller = puller
        self.speed_mb_s = float(load_queue(puller.data_dir).get("speed_mb_s") or 0)
        puller.speed_limit_bps = self.speed_mb_s * 1024 * 1024

    def set_speed(self, mb_s: float) -> dict:
        self.speed_mb_s = max(0.0, float(mb_s or 0))
        self.puller.speed_limit_bps = self.speed_mb_s * 1024 * 1024
        saved = load_queue(self.puller.data_dir)
        saved["speed_mb_s"] = self.speed_mb_s
        save_queue(self.puller.data_dir, saved)
        return self.view()

    def remember(self, files: list[RemoteFile], status: str) -> None:
        save_queue(
            self.puller.data_dir,
            {
                "status": status,
                "speed_mb_s": self.speed_mb_s,
                "updated": time.time(),
                "files": [
                    {"path": item.path, "url": item.url, "size": item.size, "sha256": item.sha256}
                    for item in files
                ],
            },
        )

    def start(self, files: list[RemoteFile]) -> dict:
        self.remember(files, "running")
        view = self.puller.start(files)
        return view

    def pause(self) -> dict:
        view = self.puller.pause()
        saved = load_queue(self.puller.data_dir)
        saved["status"] = "paused"
        save_queue(self.puller.data_dir, saved)
        return view

    def resume(self) -> dict:
        saved = load_queue(self.puller.data_dir)
        if self.puller.snapshot.status in {"idle", "paused", "error", "cancelled"} and saved.get("files"):
            if self.puller.snapshot.status != "paused" or self.puller._thread is None or not self.puller._thread.is_alive():
                files = files_from_queue(saved)
                if files:
                    self.puller.start(files)
                    saved["status"] = "running"
                    save_queue(self.puller.data_dir, saved)
                    return self.puller.view()
        view = self.puller.resume()
        saved["status"] = "running"
        save_queue(self.puller.data_dir, saved)
        return view

    def restore(self) -> dict:
        saved = load_queue(self.puller.data_dir)
        status = str(saved.get("status") or "")
        files = files_from_queue(saved)
        if status == "running" and files and self.puller.snapshot.status == "idle":
            self.puller.start(files)
        elif status == "paused" and files:
            self.puller.snapshot.status = "paused"
            self.puller.snapshot.name = Path(files[0].path).name
        return self.view()

    def view(self) -> dict:
        view = self.puller.view()
        view["speed_mb_s"] = self.speed_mb_s
        view["queue"] = load_queue(self.puller.data_dir)
        return view
