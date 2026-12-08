"""Closed-loop latency benchmark of the variants and the router (run inside the compose network).

    docker compose run --rm tools python scripts/latency_benchmark.py

Writes reports/results/latency_benchmark.json. The router requests use throw-away user ids, so run it
against a scratch exposure log, never against the log of a real experiment.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path

import httpx
import pandas as pd

from readmit_ab.features import ALL_FEATURES

N_REQUESTS = 600
CONCURRENCY = (1, 4, 16)
TARGETS = {
    "variant-a": "http://variant-a:8000/predict",
    "variant-b": "http://variant-b:8000/predict",
    "router": "http://router:8000/predict",
}


async def bench(url: str, payloads: list[dict], concurrency: int) -> dict[str, float]:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    # Keep every connection alive: the default keep-alive pool (20) would make 32 clients reconnect constantly.
    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency * 2)
    async with httpx.AsyncClient(timeout=30, limits=limits) as client:

        async def one(payload: dict) -> None:
            async with semaphore:
                start = time.perf_counter()
                response = await client.post(url, json=payload)
                if response.status_code == 200:
                    latencies.append(time.perf_counter() - start)

        started = time.perf_counter()
        await asyncio.gather(*(one(p) for p in payloads))
        elapsed = time.perf_counter() - started
    latencies.sort()

    def pct(q: float) -> float:
        return 1000 * latencies[min(len(latencies) - 1, int(q * len(latencies)))]

    return {
        "concurrency": concurrency,
        "requests": len(payloads),
        "errors": len(payloads) - len(latencies),
        "rps": len(payloads) / elapsed,
        "p50_ms": pct(0.50),
        "p95_ms": pct(0.95),
        "p99_ms": pct(0.99),
    }


async def main() -> None:
    frame = pd.read_parquet("/data/processed/test.parquet")
    records = json.loads(frame[list(ALL_FEATURES)].head(N_REQUESTS).to_json(orient="records"))
    results: dict[str, list[dict[str, float]]] = {}
    for name, url in TARGETS.items():
        results[name] = []
        for concurrency in CONCURRENCY:
            tag = uuid.uuid4().hex[:8]
            if name == "router":
                payloads = [
                    {"sim_day": 0, "user_id": f"bench-{tag}:{i}", "features": r}
                    for i, r in enumerate(records)
                ]
            else:
                payloads = [{"features": r} for r in records]
            row = await bench(url, payloads, concurrency)
            results[name].append(row)
            print(
                f"{name:10s} concurrency={concurrency:3d} rps={row['rps']:7.1f} "
                f"p50={row['p50_ms']:6.1f} ms p95={row['p95_ms']:6.1f} ms p99={row['p99_ms']:6.1f} ms",
                flush=True,
            )
    out = Path("/reports/results/latency_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"n_requests": N_REQUESTS, "results": results}, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    asyncio.run(main())
