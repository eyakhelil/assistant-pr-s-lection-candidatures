"""Benchmark HTTP de latence (p50/p95) et de débit (req/s) sur l'API FastAPI."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np
import requests


PAYLOAD = {
    "text": "Senior Python and pandas engineer with 5 years of experience and master degree.",
    "structured": {
        "years_experience": 5,
        "degree_level": "master",
        "test_score": 82,
        "skill_match": 4,
    },
}


def one_call(session, url):
    t0 = time.perf_counter()
    r = session.post(f"{url}/predict", json=PAYLOAD, timeout=15)
    r.raise_for_status()
    return (time.perf_counter() - t0) * 1000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    with requests.Session() as session:
        for _ in range(args.warmup):
            one_call(session, args.url)

    def worker(n):
        latencies = []
        with requests.Session() as session:
            for _ in range(n):
                latencies.append(one_call(session, args.url))
        return latencies

    per_worker = [args.requests // args.concurrency] * args.concurrency
    per_worker[0] += args.requests % args.concurrency

    t_start = time.perf_counter()
    all_latencies = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for part in pool.map(worker, per_worker):
            all_latencies.extend(part)
    total_sec = time.perf_counter() - t_start

    arr = np.asarray(all_latencies, dtype=float)
    result = {
        "url": args.url,
        "requests": len(arr),
        "concurrency": args.concurrency,
        "total_seconds": round(total_sec, 4),
        "throughput_rps": round(len(arr) / total_sec, 2),
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "latency_mean_ms": round(float(arr.mean()), 3),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
