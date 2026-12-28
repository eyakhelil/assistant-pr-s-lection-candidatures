"""Évaluation finale sur le TEST (une seule fois par modèle final) + masquage de modalités."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from src.engine import auc, build_model, make_loader, predict  # noqa: E402
from src.utils import get_logger, load_params  # noqa: E402


def ms(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def main():
    p = load_params()
    log = get_logger("evaluate")
    tp = p["train"]
    te = make_loader("test", p, False)
    # le scaler est celui du train (recalculé dans le Dataset) : aucune statistique du test n'est utilisée
    has_test = te.dataset.has_test.numpy()
    res, curves, cm_gmu = {}, {}, None
    for name in tp["models"]:
        rows = []
        for seed in tp["seeds"]:
            ck = torch.load(f"models/{name}_seed{seed}.pt")
            model = build_model(ck["cfg"], te.dataset)
            model.load_state_dict(ck["state"])
            pr, y, gate = predict(model, te)
            r = {"auc": auc(y, pr), "f1": float(f1_score(y, pr >= 0.5)),
                 "auc_no_text": auc(y, predict(model, te, ("text",))[0]),
                 "auc_no_struct": auc(y, predict(model, te, ("structured",))[0]),
                 "n_params": sum(q.numel() for q in model.parameters())}
            hist = json.load(open(f"models/{name}_seed{seed}.json", encoding="utf-8"))
            r["sec_per_epoch"] = float(np.mean([h["sec"] for h in hist["history"]]))
            if gate is not None:
                r["gate_mean"] = float(gate.mean())
                r["gate_mean_no_test"] = float(gate[has_test == 0].mean()) if (has_test == 0).any() else None
            if seed == tp["seeds"][0]:
                curves[name] = hist["history"]
                if name == "gmu":
                    cm_gmu = confusion_matrix(y, pr >= 0.5)
            rows.append(r)
        agg = {"modalities": ck["cfg"]["modalities"], "n_seeds": len(rows), "n_params": rows[0]["n_params"]}
        for k in ("auc", "f1", "auc_no_text", "auc_no_struct", "sec_per_epoch"):
            agg[f"{k}_mean"], agg[f"{k}_std"] = ms([r[k] for r in rows])
        for k in ("gate_mean", "gate_mean_no_test"):
            vals = [r[k] for r in rows if r.get(k) is not None]
            if vals:
                agg[k] = float(np.mean(vals))
        res[name] = agg
        log.info("%s AUC=%.3f±%.3f", name, agg["auc_mean"], agg["auc_std"])
    Path("reports/plots").mkdir(parents=True, exist_ok=True)
    json.dump(res, open("reports/metrics.json", "w", encoding="utf-8"), indent=2)
    lines = ["| Modèle | Modalités | AUC (moy ± std) | F1 | Nb params | s/époque | AUC sans texte | AUC sans structuré |",
             "|---|---|---|---|---|---|---|---|"]
    for n, a in res.items():
        lines.append(f"| {n} | {'+'.join(a['modalities'])} | {a['auc_mean']:.3f} ± {a['auc_std']:.3f} | "
                     f"{a['f1_mean']:.3f} | {a['n_params']} | {a['sec_per_epoch_mean']:.2f} | "
                     f"{a['auc_no_text_mean']:.3f} | {a['auc_no_struct_mean']:.3f} |")
    Path("reports/results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plt.figure(figsize=(7, 4))
    for n, h in curves.items():
        plt.plot([r["val_auc"] for r in h], label=n)
    plt.xlabel("époque")
    plt.ylabel("AUC validation")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/plots/learning_curves.png", dpi=120)
    plt.close()
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(res))
    for i, (k, lab) in enumerate((("auc_mean", "complet"), ("auc_no_text_mean", "sans texte"),
                                  ("auc_no_struct_mean", "sans structuré"))):
        ax.bar(x + i * 0.27, [a[k] for a in res.values()], 0.27, label=lab)
    ax.set_xticks(x + 0.27)
    ax.set_xticklabels(list(res), rotation=20)
    ax.set_ylabel("AUC test")
    ax.legend()
    plt.tight_layout()
    plt.savefig("reports/plots/ablation_masking.png", dpi=120)
    plt.close()
    if cm_gmu is not None:
        plt.figure(figsize=(3.5, 3.5))
        plt.imshow(cm_gmu, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm_gmu):
            plt.text(j, i, int(v), ha="center", va="center")
        plt.xlabel("prédit")
        plt.ylabel("réel")
        plt.tight_layout()
        plt.savefig("reports/plots/confusion_gmu.png", dpi=120)
        plt.close()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])
    for n, a in res.items():
        with mlflow.start_run(run_name=f"test_{n}"):
            mlflow.set_tags({"phase": "test", "model_name": n})
            mlflow.log_metrics({k: v for k, v in a.items() if isinstance(v, float)})
            mlflow.log_artifact("reports/results.md")


if __name__ == "__main__":
    main()