"""Очередь генерации. Чат, Ollama и замер скорости делят одни слоты.

Порядок честный: при равном числе уже обслуженных запросов побеждает тот,
кто пришёл раньше. Клиент, который только что получил ответ, пропускает
вперёд того, кто ещё ничего не получил.
"""

from __future__ import annotations

import threading


class GenerationQueue:
    def __init__(self, *, limit: int = 1, max_waiting: int = 8) -> None:
        self.limit = max(1, limit)
        self.max_waiting = max(0, max_waiting)
        self._lock = threading.Condition()
        self.active = 0
        self.waiting = 0
        self._waiters: list[dict] = []
        self._holders: list[str] = []
        self._seq = 0
        self._turns: dict[str, int] = {}
        self.started_at: float | None = None

    def snapshot(self) -> dict:
        with self._lock:
            waiters = [
                {"position": index + 1, "client": item["client"] or "аноним"}
                for index, item in enumerate(self._ordered())
            ]
            return {
                "active": self.active,
                "waiting": self.waiting,
                "limit": self.limit,
                "max_waiting": self.max_waiting,
                "waiters": waiters,
            }

    def full_message(self) -> str:
        snap = self.snapshot()
        return f"Очередь генерации заполнена. Активно {snap['active']}, ждёт {snap['waiting']}."

    def _ordered(self) -> list[dict]:
        return sorted(self._waiters, key=lambda item: (self._turns.get(item["client"], 0), item["seq"]))

    def acquire(self, client: str = "") -> bool:
        """False, если очередь уже длиннее max_waiting. Тогда клиенту нужен 429."""

        name = (client or "")[:40]
        with self._lock:
            if self.waiting >= self.max_waiting:
                return False
            ticket = {"client": name, "seq": self._seq}
            self._seq += 1
            self._waiters.append(ticket)
            self.waiting += 1
            while True:
                ordered = self._ordered()
                if self.active < max(1, self.limit) and ordered and ordered[0] is ticket:
                    self._waiters.remove(ticket)
                    self.waiting -= 1
                    self.active += 1
                    self._holders.append(name)
                    if self.started_at is None:
                        import time

                        self.started_at = time.time()
                    return True
                self._lock.wait()

    def release(self, client: str | None = None) -> None:
        with self._lock:
            self.active = max(0, self.active - 1)
            if self.active == 0:
                self.started_at = None
            finished = ""
            if client and client in self._holders:
                self._holders.remove(client)
                finished = client
            elif self._holders:
                finished = self._holders.pop(0)
            if finished:
                self._turns[finished] = self._turns.get(finished, 0) + 1
            self._lock.notify_all()

    @property
    def busy(self) -> bool:
        snap = self.snapshot()
        return snap["active"] > 0 or snap["waiting"] > 0
