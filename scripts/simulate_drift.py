"""Send a progressive synthetic shift to a running local T6 API."""
import argparse
import json
import time

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=30)
    args = parser.parse_args()
    for i in range(args.count):
        # Increase years and skill match beyond the train reference gradually.
        fraction = (i + 1) / args.count
        payload = {"structured": {"years_experience": min(50, 15 + 30 * fraction),
                                   "degree_level": "phd", "test_score": 95,
                                   "skill_match": 7}}
        response = requests.post(f"{args.url}/predict", json=payload, timeout=15)
        response.raise_for_status()
        if (i + 1) % 5 == 0 or i + 1 == args.count:
            snapshot = requests.get(f"{args.url}/monitoring", timeout=5).json()
            print(json.dumps({"sent": i + 1, "status": snapshot["status"],
                              "alerts": snapshot["alerts"],
                              "samples": snapshot["samples"]}, ensure_ascii=False))
        time.sleep(0.05)


if __name__ == "__main__":
    main()
