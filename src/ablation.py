"""Ablations T5-C à un composant de la GMU optimisée à la fois."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np

from src.train import train_one
from src.utils import get_logger, load_params


def main():
    p = load_params()
    log = get_logger("ablation")
    result_path = Path("reports/task5_b/gmu.json")
    if not result_path.exists():
        raise FileNotFoundError("Lancer d'abord la phase B : reports/task5_b/gmu.json absent")
    best = json.loads(result_path.read_text(encoding="utf-8"))["best_params"]
    seeds = p["train"]["seeds"]
    common = {k: best[k] for k in ("d", "hidden", "dropout", "freeze_encoders",
                                    "modality_dropout", "aux_loss_weight")}
    train_cfg = {k: best[k] for k in ("lr_encoder", "lr_fusion", "batch_size")}
    base = {"modalities": ["text", "structured"], "fusion": "gmu", "disable_gate": False,
            **common}

    # Every setting below differs from the full model in one named component.
    variants = {
        "full_gmu": {},
        "text_only": {"modalities": ["text"], "fusion": "none"},
        "struct_only": {"modalities": ["structured"], "fusion": "none"},
        "fusion_concat": {"fusion": "concat"},
        "fusion_late": {"fusion": "late"},
        "no_modality_dropout": {"modality_dropout": 0.0},
        "no_aux_loss": {"aux_loss_weight": 0.0},
        "finetune_encoders": {"freeze_encoders": False},
        "no_gmu_gate": {"disable_gate": True},
    }
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    out = Path("reports/task5_c")
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    result = {"protocol": {"base_model": "best Optuna GMU", "seeds": seeds,
                           "metric": "best validation ROC-AUC", "test_used": False,
                           "one_component_at_a_time": True,
                           "no_gate_definition": "gate removed; fixed equal weighting of both transformed modalities",
                           "training_budget": {"epochs_max": p["train"]["epochs"],
                                               "early_stopping_patience": p["train"]["patience"],
                                               **train_cfg}}, "ablations": {}}
    rows = []
    for ablation, changes in variants.items():
        cfg = {**base, **changes}
        vals = []
        for seed in seeds:
            score = train_one("gmu", seed, p, log, cfg_override=cfg,
                              train_override=train_cfg, save_model=False,
                              run_tags={"phase": "ablation", "ablation_name": ablation,
                                        "base_model": "best_optuna_gmu"})
            vals.append(score)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        result["ablations"][ablation] = {"mean_val_auc": mean, "std_val_auc": std,
                                         "delta_vs_full": None, "per_seed_val_auc": vals,
                                         "cfg": cfg}
        rows.append({"ablation": ablation, "mean_val_auc": mean, "std_val_auc": std,
                     "delta_vs_full": None, "per_seed_val_auc": json.dumps(vals),
                     "config_changes": json.dumps(changes, sort_keys=True)})
        log.info("%s validation AUC=%.4f±%.4f", ablation, mean, std)

    full = result["ablations"]["full_gmu"]["mean_val_auc"]
    for ablation, entry in result["ablations"].items():
        entry["delta_vs_full"] = float(entry["mean_val_auc"] - full)
    for row in rows:
        row["delta_vs_full"] = result["ablations"][row["ablation"]]["delta_vs_full"]
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    labels = list(result["ablations"])
    means = [result["ablations"][k]["mean_val_auc"] for k in labels]
    stds = [result["ablations"][k]["std_val_auc"] for k in labels]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=stds, capsize=3, color=["#356a9a" if k == "full_gmu" else "#8fb4d8" for k in labels])
    ax.axhline(full, color="#a33", linestyle="--", linewidth=1, label="GMU complète")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("AUC validation (moyenne ± é.-t.)")
    ax.set_title("Ablations un composant à la fois")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots / "ablation_auc.png", dpi=160)
    plt.close(fig)

    lines = ["# Tâche 5 — Phase C : ablations", "",
             f"Point de départ : meilleure configuration GMU Optuna; {len(seeds)} graines, "
             "sélection/arrêt sur validation, test non chargé.", "",
             "| Ablation | AUC validation moyenne ± é.-t. | Δ vs GMU complète |", "|---|---:|---:|"]
    for name in labels:
        m = result["ablations"][name]
        lines.append(f"| {name} | {m['mean_val_auc']:.4f} ± {m['std_val_auc']:.4f} | {m['delta_vs_full']:+.4f} |")
    lines += ["", "La variante sans gate garde les deux transformations GMU et remplace le gate appris par "
              "une pondération fixe 50/50. Chaque autre ligne change uniquement le composant nommé. "
              "Ces écarts sont calculés sur validation et restent exploratoires sur trois graines.", "",
              "Voir `results.csv`, `metrics.json` et `plots/ablation_auc.png` pour le détail par graine et les configurations."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
