"""Évaluation statistique T5-A sur les checkpoints existants et le test figé."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, rankdata, wilcoxon
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, precision_recall_curve)

from src.engine import build_model, make_loader, predict
from src.utils import get_logger, load_params

BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261221
MODELS = ("text_only", "struct_only", "concat", "late", "gmu", "gmu_noaux")


def ece(y, prob, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    total, n = 0.0, len(y)
    for i in range(bins):
        mask = (prob >= edges[i]) & (prob < edges[i + 1] if i < bins - 1 else prob <= edges[i + 1])
        if mask.any():
            total += mask.mean() * abs(float(y[mask].mean()) - float(prob[mask].mean()))
    return float(total)


def score_row(y, prob):
    pred = (prob >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {
        "auc": float(roc_auc_score(y, prob)),
        "average_precision": float(average_precision_score(y, prob)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision_macro": float(precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "brier": float(brier_score_loss(y, prob)),
        "ece_10_bins": ece(y, prob),
        "confusion_matrix_labels_0_1": cm.tolist(),
        "per_class": {
            str(c): {"precision": float(precision_score(y, pred, pos_label=c, zero_division=0)),
                     "recall": float(recall_score(y, pred, pos_label=c, zero_division=0)),
                     "f1": float(f1_score(y, pred, pos_label=c, zero_division=0)),
                     "support": int((y == c).sum())}
            for c in (0, 1)
        },
    }


def bootstrap_auc_ci(y, predictions):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    # Stratified bootstrap preserves both classes and permits vectorized rank AUC.
    draws = np.concatenate((rng.choice(pos, (BOOTSTRAP_REPS, len(pos)), replace=True),
                            rng.choice(neg, (BOOTSTRAP_REPS, len(neg)), replace=True)), axis=1)
    n_pos, n_neg = len(pos), len(neg)
    seed_aucs = []
    for prob in predictions:
        ranks = rankdata(prob[draws], axis=1, method="average")
        seed_aucs.append((ranks[:, :n_pos].sum(axis=1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    vals = np.mean(seed_aucs, axis=0)
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def mcnemar(y, p_a, p_b):
    a, b = p_a >= 0.5, p_b >= 0.5
    n01 = int(np.sum((a == y) & (b != y)))
    n10 = int(np.sum((a != y) & (b == y)))
    discordant = n01 + n10
    p = float(binomtest(min(n01, n10), discordant, 0.5, alternative="two-sided").pvalue) if discordant else 1.0
    return {"a_correct_b_wrong": n01, "a_wrong_b_correct": n10,
            "discordant": discordant, "exact_two_sided_p": p}


def wilcoxon_test(y, p_a, p_b, name_a="gmu", name_b="baseline"):
    err_a = np.abs(p_a - y)
    err_b = np.abs(p_b - y)
    diff = err_a - err_b
    mean_a, mean_b = float(err_a.mean()), float(err_b.mean())
    favors = name_a if mean_a < mean_b else (name_b if mean_b < mean_a else "tie")
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "two_sided_p": 1.0,
                "mean_abs_err_a": mean_a, "mean_abs_err_b": mean_b, "favors": "tie"}
    res = wilcoxon(err_a, err_b, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(res.statistic), "two_sided_p": float(res.pvalue),
            "mean_abs_err_a": mean_a, "mean_abs_err_b": mean_b, "favors": favors}


def wilcoxon_auc_across_seeds(aucs_a, aucs_b, name_a="gmu", name_b="baseline"):
    a, b = np.asarray(aucs_a, dtype=float), np.asarray(aucs_b, dtype=float)
    diff = a - b
    mean_diff = float(diff.mean())
    favors = name_a if mean_diff > 0 else (name_b if mean_diff < 0 else "tie")
    if np.allclose(diff, 0.0):
        return {"n_seeds": int(len(a)), "statistic": 0.0, "two_sided_p": 1.0,
                "mean_auc_a": float(a.mean()), "mean_auc_b": float(b.mean()),
                "mean_diff_a_minus_b": mean_diff, "favors": "tie"}
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"n_seeds": int(len(a)), "statistic": float(res.statistic), "two_sided_p": float(res.pvalue),
            "mean_auc_a": float(a.mean()), "mean_auc_b": float(b.mean()),
            "mean_diff_a_minus_b": mean_diff, "favors": favors}


def main():
    p = load_params()
    log = get_logger("eval_stats")
    seeds = p["train"]["seeds"]
    missing = [f"models/task5_d/robust_{m}_seed{s}.pt" for m in MODELS for s in seeds
               if not Path(f"models/task5_d/robust_{m}_seed{s}.pt").exists()]
    if missing:
        raise FileNotFoundError("Checkpoints optimisés manquants : " + ", ".join(missing))
    loader = make_loader("test", p, False)
    frame = pd.read_csv("data/processed/test.csv")
    y_ref = frame["label"].to_numpy(dtype=int)
    preds, per_seed, gates = {}, {}, {}
    for name in MODELS:
        preds[name], per_seed[name] = [], []
        for seed in seeds:
            ck = torch.load(f"models/task5_d/robust_{name}_seed{seed}.pt", map_location="cpu", weights_only=False)
            model = build_model(ck["cfg"], loader.dataset)
            model.load_state_dict(ck["state"])
            prob, y, gate = predict(model, loader)
            y = y.astype(int)
            if not np.array_equal(y, y_ref):
                raise ValueError("Ordre des exemples différent entre le dataset et data/processed/test.csv")
            preds[name].append(prob)
            per_seed[name].append(score_row(y, prob))
            if gate is not None:
                gates.setdefault(name, []).append(gate.tolist())
        log.info("Prédictions terminées : %s (%d graines)", name, len(seeds))

    summary = {"protocol": {"split": "test figé", "model_source": "checkpoints optimisés Optuna (models/task5_d)",
                            "seeds": seeds, "threshold": 0.5,
                            "bootstrap_replicates": BOOTSTRAP_REPS,
                            "bootstrap_unit": "échantillons test, rééchantillonnage stratifié implicite par rejet des réplications mono-classe",
                            "mcnemar": "exact binomial bilatéral, prédictions appariées par graine",
                            "wilcoxon_auc_across_seeds": "Wilcoxon signed-rank apparié sur les AUC de test par graine",
                            "wilcoxon": "Wilcoxon signed-rank bilatéral sur |p - y| apparié par graine (complément)",
                            "primary_metric": "ROC-AUC"}, "n_test": int(len(y_ref)), "models": {}, "mcnemar": {}, "wilcoxon_auc": {}, "wilcoxon": {}}
    for name in MODELS:
        metrics = [score_row(y_ref, pr) for pr in preds[name]]
        fields = ("auc", "average_precision", "accuracy", "precision_macro", "recall_macro",
                  "f1_macro", "brier", "ece_10_bins")
        agg = {f: {"mean": float(np.mean([x[f] for x in metrics])),
                   "std": float(np.std([x[f] for x in metrics], ddof=1)) if len(metrics) > 1 else 0.0}
               for f in fields}
        agg["auc"]["bootstrap_ci95"] = bootstrap_auc_ci(y_ref, preds[name])
        agg["per_class_mean"] = {
            c: {m: float(np.mean([x["per_class"][c][m] for x in metrics]))
                for m in ("precision", "recall", "f1")}
            for c in ("0", "1")}
        agg["confusion_matrix_mean_counts"] = np.mean(
            [np.asarray(x["confusion_matrix_labels_0_1"]) for x in metrics], axis=0).tolist()
        agg["per_seed"] = metrics
        summary["models"][name] = agg

    for baseline in ("struct_only", "concat"):
        summary["mcnemar"][f"gmu_vs_{baseline}"] = [
            mcnemar(y_ref, preds["gmu"][i], preds[baseline][i]) for i in range(len(seeds))]
        aucs_gmu = [m["auc"] for m in summary["models"]["gmu"]["per_seed"]]
        aucs_base = [m["auc"] for m in summary["models"][baseline]["per_seed"]]
        summary["wilcoxon_auc"][f"gmu_vs_{baseline}"] = wilcoxon_auc_across_seeds(
            aucs_gmu, aucs_base, name_a="gmu", name_b=baseline)
        summary["wilcoxon"][f"gmu_vs_{baseline}"] = [
            wilcoxon_test(y_ref, preds["gmu"][i], preds[baseline][i], name_a="gmu", name_b=baseline)
            for i in range(len(seeds))]

    out = Path("reports/task5_a")
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fpr_grid, rec_grid = np.linspace(0, 1, 201), np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name in MODELS:
        fprs, tprs, precs = [], [], []
        for prob in preds[name]:
            fpr, tpr, _ = roc_curve(y_ref, prob)
            fprs.append(np.interp(fpr_grid, fpr, tpr))
            rec, prec, _ = precision_recall_curve(y_ref, prob)
            rec, prec = rec[::-1], prec[::-1]
            precs.append(np.interp(rec_grid, rec, prec))
        axes[0].plot(fpr_grid, np.mean(fprs, axis=0), label=name)
        axes[1].plot(rec_grid, np.mean(precs, axis=0), label=name)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set(xlabel="Taux de faux positifs", ylabel="Sensibilité", title="ROC (moyenne sur graines)")
    axes[1].set(xlabel="Rappel", ylabel="Précision", title="PR (moyenne sur graines)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots / "roc_pr.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="calibration parfaite")
    edges = np.linspace(0, 1, 11)
    for name in MODELS:
        prob = np.mean(preds[name], axis=0)
        xs, ys = [], []
        for i in range(10):
            mask = (prob >= edges[i]) & (prob < edges[i + 1] if i < 9 else prob <= edges[i + 1])
            if mask.any():
                xs.append(float(prob[mask].mean()))
                ys.append(float(y_ref[mask].mean()))
        ax.plot(xs, ys, marker="o", label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Probabilité moyenne prédite", ylabel="Fréquence observée",
           title="Diagramme de fiabilité (10 intervalles)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(plots / "reliability.png", dpi=160)
    plt.close(fig)

    rows = []
    for name in MODELS:
        for i, seed in enumerate(seeds):
            prob = preds[name][i]
            pred = (prob >= 0.5).astype(int)
            for j in np.flatnonzero(pred != y_ref):
                rows.append({"model": name, "seed": seed, "candidate_id": frame.iloc[j]["candidate_id"],
                             "true_label": int(y_ref[j]), "predicted_label": int(pred[j]),
                             "probability": float(prob[j]), "has_test": int(frame.iloc[j]["has_test"]),
                             "category": frame.iloc[j]["category"], "text": frame.iloc[j]["text"]})
    with (out / "errors.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else
                                ["model", "seed", "candidate_id", "true_label", "predicted_label", "probability", "has_test", "category", "text"])
        writer.writeheader()
        writer.writerows(rows)

    # Grouped error rates help inspect whether failures cluster by class, source group,
    # or availability of the structured assessment. These are descriptive, not causal.
    error_analysis = {"gmu_by_category": {}, "gmu_by_true_class": {}, "gmu_by_has_test": {},
                      "gmu_struct_prediction_disagreement_rate_by_seed": []}
    gmu_pred = np.mean([pr >= 0.5 for pr in preds["gmu"]], axis=0) >= 0.5
    gmu_error = gmu_pred != y_ref
    for label, values in (("gmu_by_category", frame["category"].astype(str)),
                          ("gmu_by_true_class", pd.Series(y_ref.astype(str))),
                          ("gmu_by_has_test", frame["has_test"].astype(str))):
        for value in sorted(values.unique()):
            mask = values.to_numpy() == value
            error_analysis[label][str(value)] = {"n": int(mask.sum()),
                                                 "errors": int(gmu_error[mask].sum()),
                                                 "error_rate": float(gmu_error[mask].mean())}
    for i, seed in enumerate(seeds):
        error_analysis["gmu_struct_prediction_disagreement_rate_by_seed"].append({
            "seed": seed,
            "rate": float(np.mean((preds["gmu"][i] >= 0.5) != (preds["struct_only"][i] >= 0.5)))})
    summary["error_analysis"] = error_analysis
    (out / "error_analysis.json").write_text(json.dumps(error_analysis, indent=2), encoding="utf-8")

    lines = ["# Tâche 5 — Phase A : évaluation sur le test", "",
             f"Test figé : {len(y_ref)} exemples; graines : {', '.join(map(str, seeds))}. "
             f"Les IC AUC sont bootstrap stratifiés à {BOOTSTRAP_REPS} réplications sur les exemples; "
             "les valeurs sont moyennées sur les graines.", "",
             "| Modèle | AUC moyenne ± é.-t. | IC 95 % bootstrap | AP | F1 macro | ECE |",
             "|---|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        m = summary["models"][name]
        lines.append(f"| {name} | {m['auc']['mean']:.4f} ± {m['auc']['std']:.4f} | "
                     f"[{m['auc']['bootstrap_ci95'][0]:.4f}, {m['auc']['bootstrap_ci95'][1]:.4f}] | "
                     f"{m['average_precision']['mean']:.4f} | {m['f1_macro']['mean']:.4f} | "
                     f"{m['ece_10_bins']['mean']:.4f} |")
    lines += ["", "## McNemar exact bilatéral par graine", "",
              "| Comparaison | p par graine |", "|---|---|"]
    for comparison, tests in summary["mcnemar"].items():
        lines.append(f"| {comparison} | " + ", ".join(f"{x['exact_two_sided_p']:.4f}" for x in tests) + " |")
    lines += ["", "## Wilcoxon apparié sur les AUC de test par graine", "",
              "| Comparaison | n graines | Δ AUC (GMU - réf.) | p bilatéral | Modèle favorisé |", "|---|---:|---:|---:|---|"]
    for comparison, res in summary["wilcoxon_auc"].items():
        lines.append(f"| {comparison} | {res['n_seeds']} | {res['mean_diff_a_minus_b']:+.4f} | "
                     f"{res['two_sided_p']:.4f} | {res['favors']} |")
    lines += ["", "## Wilcoxon signed-rank par exemple (erreur absolue |p - y|, complément par graine)", "",
              "| Comparaison | p par graine (modèle favorisé) |", "|---|---|"]
    for comparison, tests in summary["wilcoxon"].items():
        lines.append(f"| {comparison} | " + ", ".join(
            f"{x['two_sided_p']:.4f} ({x['favors']})" for x in tests) + " |")
    lines += ["", "L’échantillon de test est petit; les tests sont rapportés graine par graine.", "",
              "La cible étant synthétique et calculée à partir des variables structurées, "
              "la performance de `struct_only` reflète en partie cette circularité et ne mesure pas "
              "la validité d’un recrutement réel.", "",
              "## Analyse descriptive des erreurs GMU", "",
              "Les taux par catégorie, classe réelle et disponibilité du score structuré sont dans "
              "`error_analysis.json`; les exemples erronés avec texte et prédictions sont dans `errors.csv`. "
              "Les écarts de taux sur ce petit test sont descriptifs.", "",
              "Graphiques : `plots/roc_pr.png` et `plots/reliability.png`."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Évaluation terminée : résultats écrits dans %s", out)


if __name__ == "__main__":
    main()
