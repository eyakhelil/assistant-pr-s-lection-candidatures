"""Send baseline (no-drift) then truly progressive drift requests to the API and log alert onset."""
import argparse
import json
import time

import pandas as pd
import requests


def send_and_check(session, url, payload, step, phase):
    r = session.post(f"{url}/predict", json=payload, timeout=15)
    r.raise_for_status()
    snap = session.get(f"{url}/monitoring", timeout=5).json()
    return {
        "phase": phase,
        "step": step,
        "samples": snap["samples"],
        "status": snap["status"],
        "alerts": snap["alerts"],
        "text_mmd": (snap.get("text_drift") or {}).get("mmd_rbf"),
        "missing_text_rate": snap.get("missing_text_rate"),
        "predicted_positive_rate": snap.get("predicted_positive_rate"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--baseline", type=int, default=25)
    parser.add_argument("--drift-steps", type=int, default=60)
    args = parser.parse_args()

    train_df = pd.read_csv("data/processed/train.csv")
    with requests.Session() as session:
        # Phase 1 : requêtes sans dérive tirées de la distribution d'entraînement
        baseline_last = None
        for i in range(args.baseline):
            row = train_df.iloc[i % len(train_df)]
            payload = {
                "text": str(row["text"]),
                "structured": {
                    "years_experience": float(row["years_experience"]),
                    "degree_level": str(row["degree_level"]),
                    "test_score": None if pd.isna(row["test_score"]) else float(row["test_score"]),
                    "skill_match": int(row["skill_match"]),
                },
            }
            baseline_last = send_and_check(session, args.url, payload, i + 1, "no_drift")
        print("BASELINE_END:", json.dumps(baseline_last, ensure_ascii=False))

        # Phase 2 : dérive réellement progressive (structuré + texte hors domaine + modalités manquantes)
        first_alerts = {}
        for i in range(args.drift_steps):
            frac = (i + 1) / args.drift_steps
            years = round(5.0 + 40.0 * frac, 2)
            score = round(65.0 + 34.0 * frac, 2)
            skills = min(8, int(round(3 + 5 * frac)))
            degree = "bachelor" if frac < 0.35 else ("master" if frac < 0.7 else "phd")
            drop_text = frac > 0.65 and (i % 2 == 0)

            payload = {
                "structured": {
                    "years_experience": min(50.0, years),
                    "degree_level": degree,
                    "test_score": min(100.0, score),
                    "skill_match": skills,
                }
            }
            if not drop_text:
                if frac < 0.4:
                    payload["text"] = "Candidate with python, sql and reporting experience."
                else:
                    payload["text"] = (
                        "Quantum astrophysics telescope spectroscopy cosmology plasma simulation "
                        "molecular biology genome sequencing robotics actuator."
                    )

            info = send_and_check(session, args.url, payload, i + 1, "progressive_drift")
            for a in info["alerts"]:
                if a not in first_alerts:
                    first_alerts[a] = info["step"]
                    print("ALERT_TRIGGERED:", json.dumps({"alert": a, "at_drift_step": info["step"],
                                                          "samples_in_window": info["samples"]}, ensure_ascii=False))
            if (i + 1) % 15 == 0 or i + 1 == args.drift_steps:
                print("PROGRESS:", json.dumps(info, ensure_ascii=False))
            time.sleep(0.02)


if __name__ == "__main__":
    main()
