"""Évaluation rigoureuse (Tâche 5A) : probabilités par graine, bootstrap, tests statistiques,
calibration, équité par sous-groupes, analyse d'erreurs et suivi MLflow.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.data.dataset import _build_struct_matrix, _compute_stats, get_dataloaders
from src.evaluate import _discover_checkpoints, _mean_std, _predict_test, _safe_auc
from src.models import build_model
from src.tracking import get_dvc_lock_hash, get_git_hash, log_model_params_and_tags, mlflow_run
from src.utils import get_logger, load_params, paths

DEFAULT_MODELS = [
    "unimodal_text",
    "unimodal_struct",
    "fusion_concat",
    "fusion_late",
    "fusion_gmu",
]
SUBGROUP_COLS = ["gender", "category", "degree_level", "has_test"]


def parse_args(argv=None):
    """Analyse les arguments CLI de l'évaluation rigoureuse."""
    parser = argparse.ArgumentParser(description="Évaluation rigoureuse multi-graines (projet6)")
    parser.add_argument("--models-dir", default=None, help="Répertoire racine des checkpoints")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Modèles neuronaux à évaluer (séparés par des virgules)",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
        help="Nombre de rééchantillonnages bootstrap pour les IC à 95 %%",
    )
    parser.add_argument("--out-dir", default=None, help="Répertoire de sortie (défaut: reports/task5/A)")
    parser.add_argument("--preds-dir", default=None, help="Répertoire des probabilités (défaut: reports/preds)")
    parser.add_argument(
        "--logreg-config",
        default="configs/best/logreg_struct.yaml",
        help="Config YAML optionnelle pour logreg_struct (paramètre C)",
    )
    return parser.parse_args(argv)


def _seed_from_path(ckpt_path):
    """Extrait l'entier de graine depuis seed_<k>.pt pour trier numériquement."""
    return int(ckpt_path.stem.split("_")[1])


def stratified_bootstrap_ci(y_true, seed_probs, threshold=0.5, n_bootstrap=2000, seed=42):
    """Calcule l'IC 95 % bootstrap stratifié (sur la moyenne des métriques par graine).

    Le bootstrap stratifié tire indépendamment parmi les classes 0 et 1 afin de garantir
    la présence des deux classes dans chaque rééchantillon pour le calcul de l'AUC.
    """
    rng = np.random.default_rng(int(seed))
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Bootstrap impossible : une seule classe présente dans y_true")

    probs_mat = np.asarray(seed_probs, dtype=np.float64)
    if probs_mat.ndim == 1:
        probs_mat = probs_mat[None, :]
    preds_mat = (probs_mat >= threshold).astype(int)

    aucs = np.empty(n_bootstrap, dtype=np.float64)
    f1s = np.empty(n_bootstrap, dtype=np.float64)
    accs = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        yb = y_true[idx]

        aucs[b] = np.mean([roc_auc_score(yb, p[idx]) for p in probs_mat])
        f1s[b] = np.mean([f1_score(yb, pr[idx], average="macro", zero_division=0) for pr in preds_mat])
        accs[b] = np.mean([accuracy_score(yb, pr[idx]) for pr in preds_mat])

    def _ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return float(lo), float(hi)

    return {"auc": _ci(aucs), "f1_macro": _ci(f1s), "accuracy": _ci(accs)}


def holm_correction(p_values):
    """Applique la correction de Holm-Bonferroni à une séquence de p-valeurs."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = float(running_max)
    return adjusted


def mcnemar_test(y_true, prob_a, prob_b, threshold=0.5):
    """Test exact de McNemar bilatéral entre deux modèles (probabilités moyennées, seuil 0.5)."""
    pred_a = (np.asarray(prob_a) >= threshold).astype(int)
    pred_b = (np.asarray(prob_b) >= threshold).astype(int)
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true

    n10 = int(np.sum(corr_a & (~corr_b)))
    n01 = int(np.sum((~corr_a) & corr_b))
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n10": n10, "n01": n01, "statistic": 0.0, "p_value": 1.0}

    chi2_corr = float((max(0.0, abs(n10 - n01) - 1.0) ** 2) / n_disc)
    p_exact = float(binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {"n10": n10, "n01": n01, "statistic": chi2_corr, "p_value": p_exact}


def wilcoxon_auc_test(auc_a, auc_b):
    """Test apparié de Wilcoxon sur les AUC par graine entre deux modèles."""
    a = np.asarray(auc_a, dtype=float)
    b = np.asarray(auc_b, dtype=float)
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "n_seeds": int(len(a))}
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "n_seeds": int(len(a))}


def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Calcule l'ECE (Expected Calibration Error) et les statistiques par intervalle."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_confs, bin_accs, bin_counts = [], [], []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        count = int(np.sum(in_bin))
        bin_counts.append(count)
        if count == 0:
            bin_confs.append(np.nan)
            bin_accs.append(np.nan)
            continue
        conf = float(np.mean(y_prob[in_bin]))
        acc = float(np.mean(y_true[in_bin]))
        ece += (count / len(y_true)) * abs(acc - conf)
        bin_confs.append(conf)
        bin_accs.append(acc)

    return float(ece), np.array(bin_confs), np.array(bin_accs), bin_counts


def fit_logreg_struct_baseline(params, c_reg=None, logreg_config_path="configs/best/logreg_struct.yaml"):
    """Entraîne la régression logistique sur les 5 variables structurées (train uniquement)."""
    if c_reg is None and logreg_config_path and Path(logreg_config_path).exists():
        with open(logreg_config_path, encoding="utf-8") as f:
            lr_cfg = yaml.safe_load(f) or {}
        if "C" in lr_cfg:
            c_reg = float(lr_cfg["C"])
    c_val = float(1.0 if c_reg is None else c_reg)

    processed_dir = paths(params)["processed"]
    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    x_train = _build_struct_matrix(train_df, params)
    x_test = _build_struct_matrix(test_df, params)
    mean, std = _compute_stats(x_train)
    x_train_std = (np.nan_to_num(x_train, nan=0.0) - mean) / std
    x_test_std = (np.nan_to_num(x_test, nan=0.0) - mean) / std

    clf = LogisticRegression(C=c_val, max_iter=1000, random_state=int(params["seed"]))
    clf.fit(x_train_std, train_df["label"].to_numpy(dtype=int))
    prob_test = clf.predict_proba(x_test_std)[:, 1].astype(np.float32)
    return prob_test, clf


def _select_reference_models(val_aucs_by_model):
    """Sélectionne meilleure fusion et meilleur unimodal sur l'AUC de validation (jamais sur test)."""
    unimodals = [m for m in ("unimodal_text", "unimodal_struct") if m in val_aucs_by_model]
    fusions = [m for m in ("fusion_concat", "fusion_late", "fusion_gmu") if m in val_aucs_by_model]
    best_unimodal = max(unimodals, key=lambda m: float(np.mean(val_aucs_by_model[m]))) if unimodals else None
    best_fusion = max(fusions, key=lambda m: float(np.mean(val_aucs_by_model[m]))) if fusions else None
    return best_fusion, best_unimodal


def _compute_subgroup_rows(test_df, y_true, probs_by_model, threshold):
    """Calcule AUC, taux de sélection et taux de vrais positifs pour chaque sous-groupe."""
    rows = []
    for model_name, prob in probs_by_model.items():
        pred = (prob >= threshold).astype(int)
        for attr in SUBGROUP_COLS:
            values = sorted(test_df[attr].dropna().unique(), key=lambda x: str(x))
            for val in values:
                mask = (test_df[attr] == val).to_numpy()
                n = int(np.sum(mask))
                yt = y_true[mask]
                yp = prob[mask]
                yd = pred[mask]
                n_pos = int(np.sum(yt == 1))
                n_neg = int(np.sum(yt == 0))
                auc = float(roc_auc_score(yt, yp)) if (n_pos > 0 and n_neg > 0) else float("nan")
                sel_rate = float(np.mean(yd == 1)) if n > 0 else float("nan")
                tpr = float(np.mean(yd[yt == 1] == 1)) if n_pos > 0 else float("nan")
                fpr = float(np.mean(yd[yt == 0] == 1)) if n_neg > 0 else float("nan")
                rows.append({
                    "Modèle": model_name,
                    "Attribut": attr,
                    "Sous-groupe": str(val),
                    "Effectif": n,
                    "Positifs": n_pos,
                    "AUC": round(auc, 4) if np.isfinite(auc) else np.nan,
                    "Taux sélection": round(sel_rate, 4) if np.isfinite(sel_rate) else np.nan,
                    "TPR": round(tpr, 4) if np.isfinite(tpr) else np.nan,
                    "FPR": round(fpr, 4) if np.isfinite(fpr) else np.nan,
                })
    return pd.DataFrame(rows)


def _plot_confusion_matrices(y_true, mean_probs, threshold, out_path):
    """Trace la grille des matrices de confusion sur les probabilités moyennées."""
    names = list(mean_probs.keys())
    n = len(names)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, name in zip(axes_flat, names):
        pred = (mean_probs[name] >= threshold).astype(int)
        cm = confusion_matrix(y_true.astype(int), pred, labels=[0, 1])
        ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["0", "1"],
            yticklabels=["0", "1"],
            xlabel="Prédit",
            ylabel="Réel",
            title=name,
        )
        thresh = cm.max() / 2.0 if cm.size else 0.0
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    str(int(cm[i, j])),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )

    for ax in axes_flat[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _plot_roc_and_pr(y_true, mean_probs, plots_dir):
    """Génère les courbes ROC et précision-rappel comparant tous les modèles."""
    fig_roc, ax_roc = plt.subplots(figsize=(6.4, 5.0))
    fig_pr, ax_pr = plt.subplots(figsize=(6.4, 5.0))

    for name, prob in mean_probs.items():
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc = _safe_auc(y_true, prob)
        ax_roc.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, prob)
        ap = float(average_precision_score(y_true, prob))
        ax_pr.plot(rec, prec, lw=1.8, label=f"{name} (AP={ap:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax_roc.set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="Courbes ROC (test)")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(alpha=0.25)
    fig_roc.tight_layout()
    fig_roc.savefig(plots_dir / "roc_curves.png", dpi=130)
    plt.close(fig_roc)

    baseline_pos = float(np.mean(y_true))
    ax_pr.axhline(baseline_pos, color="k", linestyle="--", lw=1.0, alpha=0.6)
    ax_pr.set(xlabel="Rappel", ylabel="Précision", title="Courbes Précision-Rappel (test)")
    ax_pr.legend(loc="lower left", fontsize=8)
    ax_pr.grid(alpha=0.25)
    fig_pr.tight_layout()
    fig_pr.savefig(plots_dir / "pr_curves.png", dpi=130)
    plt.close(fig_pr)


def _plot_reliability(y_true, mean_probs, out_path, n_bins=10):
    """Trace le diagramme de fiabilité (calibration) et retourne ECE / Brier par modèle."""
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Calibration parfaite")
    cal_stats = {}

    for name, prob in mean_probs.items():
        ece, confs, accs, _ = expected_calibration_error(y_true, prob, n_bins=n_bins)
        brier = float(brier_score_loss(y_true, prob))
        cal_stats[name] = {"ece": ece, "brier": brier}
        valid = np.isfinite(confs) & np.isfinite(accs)
        ax.plot(confs[valid], accs[valid], marker="o", lw=1.6, label=f"{name} (ECE={ece:.3f})")

    ax.set(
        xlabel="Probabilité prédite moyenne",
        ylabel="Fréquence observée des positifs",
        title="Diagramme de fiabilité (test)",
        xlim=(0.0, 1.0),
        ylim=(0.0, 1.0),
    )
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return cal_stats


def _build_error_analysis(test_df, y_true, mean_probs, best_fusion, threshold):
    """Construit le CSV détaillé d'analyse d'erreurs avec désaccord texte vs structuré."""
    ref_model = best_fusion if best_fusion in mean_probs else next(iter(mean_probs))
    p_ref = mean_probs[ref_model]
    pred_ref = (p_ref >= threshold).astype(int)

    p_text = mean_probs.get("unimodal_text", np.full_like(p_ref, np.nan))
    p_struct = mean_probs.get("unimodal_struct", np.full_like(p_ref, np.nan))
    pred_text = np.where(np.isfinite(p_text), (p_text >= threshold).astype(int), -1)
    pred_struct = np.where(np.isfinite(p_struct), (p_struct >= threshold).astype(int), -1)
    prob_diff = np.abs(p_text - p_struct)
    disagree = (pred_text != pred_struct) & (pred_text >= 0) & (pred_struct >= 0)

    err_mask = pred_ref != y_true
    err_df = test_df.loc[err_mask].copy()
    err_df["error_type"] = np.where(pred_ref[err_mask] == 1, "FP", "FN")
    err_df["best_fusion_model"] = ref_model
    err_df["prob_best_fusion"] = np.round(p_ref[err_mask], 4)
    err_df["pred_best_fusion"] = pred_ref[err_mask]
    err_df["prob_unimodal_text"] = np.round(p_text[err_mask], 4)
    err_df["pred_unimodal_text"] = pred_text[err_mask]
    err_df["prob_unimodal_struct"] = np.round(p_struct[err_mask], 4)
    err_df["pred_unimodal_struct"] = pred_struct[err_mask]
    err_df["text_struct_prob_diff"] = np.round(prob_diff[err_mask], 4)
    err_df["text_struct_disagree"] = disagree[err_mask].astype(int)

    for col in ("fusion_concat", "fusion_late", "fusion_gmu", "logreg_struct"):
        if col in mean_probs:
            err_df[f"prob_{col}"] = np.round(mean_probs[col][err_mask], 4)

    err_df["abs_error"] = np.abs(err_df["prob_best_fusion"] - err_df["label"])
    err_df = err_df.sort_values("abs_error", ascending=False).drop(columns=["abs_error"])

    ordered_cols = [
        "candidate_id",
        "label",
        "error_type",
        "best_fusion_model",
        "prob_best_fusion",
        "pred_best_fusion",
        "prob_unimodal_text",
        "pred_unimodal_text",
        "prob_unimodal_struct",
        "pred_unimodal_struct",
        "text_struct_prob_diff",
        "text_struct_disagree",
        "prob_fusion_concat",
        "prob_fusion_late",
        "prob_fusion_gmu",
        "prob_logreg_struct",
        "years_experience",
        "years_from_text",
        "degree_level",
        "test_score",
        "has_test",
        "skill_match",
        "category",
        "gender",
        "text",
    ]
    keep = [c for c in ordered_cols if c in err_df.columns]
    err_stats = {
        "reference_model": ref_model,
        "n_test": int(len(y_true)),
        "n_errors": int(np.sum(err_mask)),
        "n_fp": int(np.sum((pred_ref == 1) & (y_true == 0))),
        "n_fn": int(np.sum((pred_ref == 0) & (y_true == 1))),
        "disagreement_rate_overall": round(float(np.mean(disagree)), 4),
        "disagreement_rate_on_errors": round(
            float(np.mean(disagree[err_mask])) if np.any(err_mask) else 0.0, 4
        ),
    }
    return err_df[keep], err_stats


def _run_stat_tests(
    y_true, seed_aucs_by_model, seed_ids_by_model, mean_probs, val_aucs_by_model, threshold=0.5
):
    """Exécute McNemar (seuil 0.5) et Wilcoxon apparié avec correction de Holm."""
    best_fusion, best_unimodal = _select_reference_models(val_aucs_by_model)
    pairs = []
    if best_fusion and best_unimodal:
        pairs.append((best_fusion, best_unimodal, "meilleure_fusion_vs_meilleur_unimodal"))
    if best_fusion and "fusion_concat" in mean_probs:
        pairs.append((best_fusion, "fusion_concat", "meilleure_fusion_vs_fusion_concat"))

    raw_rows = []
    for model_a, model_b, label in pairs:
        mc = mcnemar_test(y_true, mean_probs[model_a], mean_probs[model_b], threshold=threshold)
        common_seeds = sorted(set(seed_ids_by_model[model_a]) & set(seed_ids_by_model[model_b]))
        map_a = dict(zip(seed_ids_by_model[model_a], seed_aucs_by_model[model_a]))
        map_b = dict(zip(seed_ids_by_model[model_b], seed_aucs_by_model[model_b]))
        wx = wilcoxon_auc_test([map_a[s] for s in common_seeds], [map_b[s] for s in common_seeds])

        raw_rows.append({
            "comparaison": label,
            "modele_A": model_a,
            "modele_B": model_b,
            "test": "McNemar",
            "n": int(len(y_true)),
            "n10": mc["n10"],
            "n01": mc["n01"],
            "statistique": mc["statistic"],
            "p_value": mc["p_value"],
        })
        raw_rows.append({
            "comparaison": label,
            "modele_A": model_a,
            "modele_B": model_b,
            "test": "Wilcoxon_AUC",
            "n": wx["n_seeds"],
            "n10": np.nan,
            "n01": np.nan,
            "statistique": wx["statistic"],
            "p_value": wx["p_value"],
        })

    # Correction de Holm séparée par famille de test (McNemar d'un côté, Wilcoxon de l'autre).
    for test_kind in ("McNemar", "Wilcoxon_AUC"):
        idxs = [i for i, r in enumerate(raw_rows) if r["test"] == test_kind]
        p_adj = holm_correction([raw_rows[i]["p_value"] for i in idxs])
        for idx, adj in zip(idxs, p_adj):
            raw_rows[idx]["p_holm"] = adj
            raw_rows[idx]["significatif_0.05"] = bool(adj < 0.05)

    return pd.DataFrame(raw_rows), best_fusion, best_unimodal


def run_rigorous_evaluation(
    params,
    models_root,
    model_names=None,
    n_bootstrap=2000,
    out_dir=None,
    preds_dir=None,
    logreg_config_path="configs/best/logreg_struct.yaml",
    log=None,
):
    """Exécute l'évaluation rigoureuse complète et sauvegarde artefacts + métriques MLflow."""
    reports_root = paths(params)["reports"]
    out_dir = Path(out_dir) if out_dir else reports_root / "task5" / "A"
    preds_dir = Path(preds_dir) if preds_dir else reports_root / "preds"
    plots_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    threshold = float(params["target"]["threshold"])
    seed_boot = int(params["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_df = pd.read_csv(paths(params)["processed"] / "test.csv")
    y_true = test_df["label"].to_numpy(dtype=int)
    np.save(preds_dir / "y_test.npy", y_true.astype(np.float32))

    filter_set = set(model_names) if model_names is not None else None
    grouped = _discover_checkpoints(models_root, filter_names=filter_set)

    seed_probs_by_model = {}
    seed_aucs_by_model = {}
    seed_f1s_by_model = {}
    seed_accs_by_model = {}
    seed_ids_by_model = {}
    val_aucs_by_model = {}
    n_params_by_model = {}
    cfg_by_model = {}

    for model_name, ckpt_paths in grouped.items():
        ckpt_paths = sorted(ckpt_paths, key=_seed_from_path)
        probs_list, aucs, f1s, accs, s_ids, val_aucs = [], [], [], [], [], []

        for ckpt_path in ckpt_paths:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            cfg = ckpt["model_cfg"]
            cfg_by_model[model_name] = cfg
            n_params_by_model[model_name] = int(ckpt["n_params"])
            seed = int(ckpt["seed"])

            test_loader = get_dataloaders(
                params,
                batch_size=int(cfg["train"]["batch_size"]),
                seed=seed,
                splits=("test",),
                stats=ckpt.get("stats"),
            )["test"]

            model = build_model(cfg, d_text=int(ckpt["d_text"]), d_struct=int(ckpt["d_struct"]))
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device)

            yt, y_prob = _predict_test(model, test_loader, device)
            if len(yt) != len(y_true):
                raise ValueError(f"Longueur incohérente sur test pour {model_name} seed={seed}")
            y_prob = y_prob.astype(np.float32)
            np.save(preds_dir / f"{model_name}_seed{seed}.npy", y_prob)

            y_pred = (y_prob >= threshold).astype(int)
            probs_list.append(y_prob)
            aucs.append(_safe_auc(y_true, y_prob))
            f1s.append(float(f1_score(y_true, y_pred, average="macro", zero_division=0)))
            accs.append(float(accuracy_score(y_true, y_pred)))
            s_ids.append(seed)
            val_aucs.append(float(ckpt.get("best_val_auc", 0.0)))

        seed_probs_by_model[model_name] = np.stack(probs_list, axis=0)
        seed_aucs_by_model[model_name] = aucs
        seed_f1s_by_model[model_name] = f1s
        seed_accs_by_model[model_name] = accs
        seed_ids_by_model[model_name] = s_ids
        val_aucs_by_model[model_name] = val_aucs

    # Baseline régression logistique sur les 5 variables structurées (fit sur train uniquement).
    logreg_prob, logreg_clf = fit_logreg_struct_baseline(
        params, logreg_config_path=logreg_config_path
    )
    np.save(preds_dir / "logreg_struct.npy", logreg_prob)
    logreg_pred = (logreg_prob >= threshold).astype(int)
    seed_probs_by_model["logreg_struct"] = logreg_prob[None, :]
    seed_aucs_by_model["logreg_struct"] = [_safe_auc(y_true, logreg_prob)]
    seed_f1s_by_model["logreg_struct"] = [float(f1_score(y_true, logreg_pred, average="macro", zero_division=0))]
    seed_accs_by_model["logreg_struct"] = [float(accuracy_score(y_true, logreg_pred))]
    seed_ids_by_model["logreg_struct"] = [int(params["seed"])]
    n_params_by_model["logreg_struct"] = int(logreg_clf.coef_.size + logreg_clf.intercept_.size)

    mean_probs = {m: np.mean(arr, axis=0) for m, arr in seed_probs_by_model.items()}

    # Figures et métriques de calibration.
    _plot_confusion_matrices(y_true, mean_probs, threshold, plots_dir / "confusion_matrices.png")
    _plot_roc_and_pr(y_true, mean_probs, plots_dir)
    cal_stats = _plot_reliability(y_true, mean_probs, plots_dir / "reliability_diagram.png")

    # Résumé global + IC 95 % bootstrap + résultats par classe.
    summary_models = {}
    summary_rows = []
    per_class_rows = []

    for name in list(seed_probs_by_model.keys()):
        auc_m, auc_s = _mean_std(seed_aucs_by_model[name])
        f1_m, f1_s = _mean_std(seed_f1s_by_model[name])
        acc_m, acc_s = _mean_std(seed_accs_by_model[name])
        ci = stratified_bootstrap_ci(
            y_true,
            seed_probs_by_model[name],
            threshold=threshold,
            n_bootstrap=n_bootstrap,
            seed=seed_boot,
        )
        p_ens = mean_probs[name]
        pred_ens = (p_ens >= threshold).astype(int)
        cm = confusion_matrix(y_true, pred_ens, labels=[0, 1]).tolist()
        cls_rep = classification_report(
            y_true, pred_ens, labels=[0, 1], output_dict=True, zero_division=0
        )

        for cls_id in ("0", "1"):
            c_info = cls_rep[cls_id]
            per_class_rows.append({
                "Modèle": name,
                "Classe": cls_id,
                "Précision": round(float(c_info["precision"]), 4),
                "Rappel": round(float(c_info["recall"]), 4),
                "F1": round(float(c_info["f1-score"]), 4),
                "Support": int(c_info["support"]),
            })

        summary_models[name] = {
            "n_seeds": int(len(seed_ids_by_model[name])),
            "n_params": n_params_by_model[name],
            "auc_mean": round(auc_m, 4),
            "auc_std": round(auc_s, 4),
            "auc_ci95": [round(ci["auc"][0], 4), round(ci["auc"][1], 4)],
            "f1_macro_mean": round(f1_m, 4),
            "f1_macro_std": round(f1_s, 4),
            "f1_macro_ci95": [round(ci["f1_macro"][0], 4), round(ci["f1_macro"][1], 4)],
            "accuracy_mean": round(acc_m, 4),
            "accuracy_std": round(acc_s, 4),
            "accuracy_ci95": [round(ci["accuracy"][0], 4), round(ci["accuracy"][1], 4)],
            "ensemble_auc": round(_safe_auc(y_true, p_ens), 4),
            "ensemble_f1_macro": round(float(f1_score(y_true, pred_ens, average="macro", zero_division=0)), 4),
            "ensemble_accuracy": round(float(accuracy_score(y_true, pred_ens)), 4),
            "ece": round(cal_stats[name]["ece"], 4),
            "brier_score": round(cal_stats[name]["brier"], 4),
            "confusion_matrix": cm,
            "per_class": {c: cls_rep[c] for c in ("0", "1")},
            "per_seed_auc": [round(float(x), 4) for x in seed_aucs_by_model[name]],
        }
        summary_rows.append({
            "Modèle": name,
            "Nb graines": len(seed_ids_by_model[name]),
            "Nb paramètres": n_params_by_model[name],
            "AUC": f"{auc_m:.3f} ± {auc_s:.3f}",
            "AUC IC95%": f"[{ci['auc'][0]:.3f}, {ci['auc'][1]:.3f}]",
            "F1 macro": f"{f1_m:.3f} ± {f1_s:.3f}",
            "F1 IC95%": f"[{ci['f1_macro'][0]:.3f}, {ci['f1_macro'][1]:.3f}]",
            "Accuracy": f"{acc_m:.3f} ± {acc_s:.3f}",
            "Acc IC95%": f"[{ci['accuracy'][0]:.3f}, {ci['accuracy'][1]:.3f}]",
            "ECE": round(cal_stats[name]["ece"], 4),
            "Brier": round(cal_stats[name]["brier"], 4),
        })

    # Tests statistiques (McNemar à seuil 0.5 + Wilcoxon sur AUC par graine + Holm).
    stat_df, best_fusion, best_unimodal = _run_stat_tests(
        y_true=y_true,
        seed_aucs_by_model=seed_aucs_by_model,
        seed_ids_by_model=seed_ids_by_model,
        mean_probs=mean_probs,
        val_aucs_by_model=val_aucs_by_model,
        threshold=0.5,
    )

    # Sous-groupes & analyse d'erreurs.
    subgroups_df = _compute_subgroup_rows(test_df, y_true, mean_probs, threshold)
    errors_df, err_stats = _build_error_analysis(test_df, y_true, mean_probs, best_fusion, threshold)

    # Export CSV (UTF-8 avec BOM) et JSON dans reports/task5/A/.
    pd.DataFrame(summary_rows).to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_class_rows).to_csv(out_dir / "per_class_metrics.csv", index=False, encoding="utf-8-sig")
    stat_df.to_csv(out_dir / "stat_tests.csv", index=False, encoding="utf-8-sig")
    subgroups_df.to_csv(out_dir / "subgroups.csv", index=False, encoding="utf-8-sig")
    errors_df.to_csv(out_dir / "error_analysis.csv", index=False, encoding="utf-8-sig")

    full_summary = {
        "n_bootstrap": int(n_bootstrap),
        "threshold": threshold,
        "logreg_C": float(logreg_clf.C),
        "best_fusion_val": best_fusion,
        "best_unimodal_val": best_unimodal,
        "models": summary_models,
        "stat_tests": stat_df.to_dict(orient="records"),
        "error_analysis": err_stats,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)

    # Suivi MLflow.
    with mlflow_run(params, run_name="eval_rigorous"):
        mlflow.log_params({
            "git_commit": get_git_hash(),
            "dvc_lock_hash": get_dvc_lock_hash(),
            "n_bootstrap": int(n_bootstrap),
            "logreg_C": float(logreg_clf.C),
            "best_fusion_val": best_fusion or "none",
            "best_unimodal_val": best_unimodal or "none",
        })
        for name, m in summary_models.items():
            prefix = name.replace("-", "_")
            mlflow.log_metrics({
                f"{prefix}_auc_mean": m["auc_mean"],
                f"{prefix}_auc_std": m["auc_std"],
                f"{prefix}_f1_macro_mean": m["f1_macro_mean"],
                f"{prefix}_accuracy_mean": m["accuracy_mean"],
                f"{prefix}_ece": m["ece"],
            })
            if name in cfg_by_model:
                with mlflow_run(params, run_name=f"rigorous_{name}", nested=True):
                    log_model_params_and_tags(cfg_by_model[name], extra_params={"model_name": name})
                    mlflow.log_metrics({
                        "test_auc_mean": m["auc_mean"],
                        "test_auc_std": m["auc_std"],
                        "test_auc_ci95_low": m["auc_ci95"][0],
                        "test_auc_ci95_high": m["auc_ci95"][1],
                        "test_f1_macro_mean": m["f1_macro_mean"],
                        "test_accuracy_mean": m["accuracy_mean"],
                        "test_ece": m["ece"],
                        "test_brier": m["brier_score"],
                    })

        for row in stat_df.to_dict(orient="records"):
            key = f"{row['test'].lower()}_{row['comparaison']}_p_holm"
            mlflow.log_metric(key, float(row["p_holm"]))

        mlflow.log_metrics({
            "error_count": err_stats["n_errors"],
            "error_disagreement_rate": err_stats["disagreement_rate_on_errors"],
        })
        mlflow.log_artifacts(str(out_dir), artifact_path="task5_A")
        mlflow.log_artifacts(str(preds_dir), artifact_path="preds")

    if log is not None:
        log.info(
            json.dumps({
                "best_fusion_val": best_fusion,
                "best_unimodal_val": best_unimodal,
                "n_errors": err_stats["n_errors"],
                "out_dir": str(out_dir),
            })
        )
    return full_summary


def main(argv=None):
    """Point d'entrée CLI pour l'évaluation rigoureuse."""
    args = parse_args(argv)
    params = load_params()
    log = get_logger("eval_rigorous")
    models_root = Path(args.models_dir) if args.models_dir else paths(params).get("models", Path("models"))
    model_names = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    return run_rigorous_evaluation(
        params=params,
        models_root=models_root,
        model_names=model_names,
        n_bootstrap=args.n_bootstrap,
        out_dir=args.out_dir,
        preds_dir=args.preds_dir,
        logreg_config_path=args.logreg_config,
        log=log,
    )


if __name__ == "__main__":
    main()
