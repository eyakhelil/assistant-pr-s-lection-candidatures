"""Recreate the phase-C report from the completed MLflow runs (no model retraining)."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    params = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
    best = json.loads((ROOT / "reports/task5_b/gmu.json").read_text(encoding="utf-8"))["best_params"]
    common = {k: best[k] for k in ("d", "hidden", "dropout", "freeze_encoders", "modality_dropout", "aux_loss_weight")}
    train_cfg = {k: best[k] for k in ("lr_encoder", "lr_fusion", "batch_size")}
    base = {"modalities": ["text", "structured"], "fusion": "gmu", "disable_gate": False, **common}
    variants = {
        "full_gmu": {}, "text_only": {"modalities": ["text"], "fusion": "none"},
        "struct_only": {"modalities": ["structured"], "fusion": "none"},
        "fusion_concat": {"fusion": "concat"}, "fusion_late": {"fusion": "late"},
        "no_modality_dropout": {"modality_dropout": 0.0}, "no_aux_loss": {"aux_loss_weight": 0.0},
        "finetune_encoders": {"freeze_encoders": False}, "no_gmu_gate": {"disable_gate": True}}
    mlruns = ROOT / params["mlflow"]["tracking_uri"]
    experiment_dirs = [p for p in mlruns.iterdir() if p.is_dir() and (p / "meta.yaml").exists()]
    run_dirs = [run for exp in experiment_dirs for run in exp.iterdir() if run.is_dir() and (run / "meta.yaml").exists()]
    # The first completed run for each ablation/seed is from the original 27-fit phase-C execution.
    selected = {}
    for run in run_dirs:
        tags, params_dir, metrics = run / "tags", run / "params", run / "metrics"
        phase = tags / "phase"
        name_file, seed_file, metric_file = tags / "ablation_name", params_dir / "seed", metrics / "best_val_auc"
        if not phase.exists() or phase.read_text(encoding="utf-8").strip() != "ablation" or not name_file.exists() or not seed_file.exists() or not metric_file.exists():
            continue
        name, seed = name_file.read_text(encoding="utf-8").strip(), int(seed_file.read_text(encoding="utf-8").strip())
        if name not in variants:
            continue
        timestamp, value, step = metric_file.read_text(encoding="utf-8").split()[:3]
        if step != "0":
            continue
        prior = selected.get((name, seed))
        if prior is None or int(timestamp) < prior[0]:
            selected[(name, seed)] = (int(timestamp), float(value))
    seeds = params["train"]["seeds"]
    expected = {(name, seed) for name in variants for seed in seeds}
    missing = expected - selected.keys()
    if missing:
        raise RuntimeError(f"Completed MLflow runs missing: {sorted(missing)}")
    out = ROOT / "reports/task5_c"
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    result = {"protocol": {"base_model": "best Optuna GMU", "seeds": seeds,
        "metric": "best validation ROC-AUC", "test_used": False, "one_component_at_a_time": True,
        "no_gate_definition": "gate removed; fixed equal weighting of both transformed modalities",
        "recovered_from_mlflow": True, "training_budget": {"epochs_max": params["train"]["epochs"],
            "early_stopping_patience": params["train"]["patience"], **train_cfg}}, "ablations": {}}
    rows = []
    for name, changes in variants.items():
        vals = [float(selected[(name, seed)][1]) for seed in seeds]
        result["ablations"][name] = {"mean_val_auc": float(np.mean(vals)),
            "std_val_auc": float(np.std(vals, ddof=1)), "delta_vs_full": None,
            "per_seed_val_auc": vals, "cfg": {**base, **changes}}
        rows.append({"ablation": name, "mean_val_auc": float(np.mean(vals)),
            "std_val_auc": float(np.std(vals, ddof=1)), "delta_vs_full": None,
            "per_seed_val_auc": json.dumps(vals), "config_changes": json.dumps(changes, sort_keys=True)})
    full = result["ablations"]["full_gmu"]["mean_val_auc"]
    for name, item in result["ablations"].items():
        item["delta_vs_full"] = float(item["mean_val_auc"] - full)
    for row in rows:
        row["delta_vs_full"] = result["ablations"][row["ablation"]]["delta_vs_full"]
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = list(result["ablations"])
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    ax.bar(x, [result["ablations"][k]["mean_val_auc"] for k in labels],
           yerr=[result["ablations"][k]["std_val_auc"] for k in labels], capsize=3,
           color=["#356a9a" if k == "full_gmu" else "#8fb4d8" for k in labels])
    ax.axhline(full, color="#a33", linestyle="--", linewidth=1, label="GMU complète")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("AUC validation (moyenne ± é.-t.)")
    ax.set_title("Ablations un composant à la fois")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(plots / "ablation_auc.png", dpi=160)
    plt.close(fig)
    lines = ["# Tâche 5 — Phase C : ablations", "",
        f"Point de départ : meilleure configuration GMU Optuna; {len(seeds)} graines, sélection/arrêt sur validation, test non chargé.", "",
        "| Ablation | AUC validation moyenne ± é.-t. | Δ vs GMU complète |", "|---|---:|---:|"]
    for name in labels:
        item = result["ablations"][name]
        lines.append(f"| {name} | {item['mean_val_auc']:.4f} ± {item['std_val_auc']:.4f} | {item['delta_vs_full']:+.4f} |")
    lines += ["", "La variante sans gate garde les deux transformations GMU et remplace le gate appris par une pondération fixe 50/50. Chaque autre ligne change uniquement le composant nommé. Résultats validation sur trois graines, récupérés des runs MLflow FINISHED de la phase C.", "", "Voir `results.csv`, `metrics.json` et `plots/ablation_auc.png` pour le détail par graine et les configurations."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Recovered {len(expected)} completed runs; reports rebuilt in {out}")


if __name__ == "__main__":
    main()
