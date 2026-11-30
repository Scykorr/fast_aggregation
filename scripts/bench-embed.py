"""Замер эмбеддингов на уже запущенной роли. GPU в этой среде нет — скрипт для ноутбука.

Пример:
  python scripts/bench-embed.py --url http://127.0.0.1:18081/v1/embeddings --count 100
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18081/v1/embeddings")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--chars", type=int, default=1400)
    args = parser.parse_args()
    text = ("абвг " * ((args.chars // 5) + 1))[: args.chars]
    durations = []
    for index in range(args.count):
        body = json.dumps({"input": text}).encode("utf-8")
        request = urllib.request.Request(args.url, data=body, headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = json.loads(response.read().decode("utf-8"))
        durations.append(time.perf_counter() - started)
        if index == 0 and not (payload.get("data") or payload.get("embedding")):
            print("неожиданный ответ", payload)
            return 1
    durations.sort()
    mean = sum(durations) / len(durations)
    print(f"чанков {len(durations)}, символов {args.chars}, среднее {mean:.3f} с, медиана {durations[len(durations)//2]:.3f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
