"""Explicabilité multimodale (Tâche 5E) pour la meilleure fusion sélectionnée sur validation.

Analyses produites dans reports/task5/E/ :
- Shapley exact des 2 modalités (4 combinaisons de masques) : par exemple, global, par classe et catégorie.
- Projection EMAP (Hessel & Lee 2020) sur toutes les paires texte/structuré du test (AUC originale vs EMAP).
- Texte : occlusion de mots sur le CV brut via text_pipeline.joblib.
- Structuré : Integrated Gradients (captum) et importance par permutation.
- Fidélité : courbes de suppression et d'insertion comparées à un ordre aléatoire.
- Sanity check : randomisation des poids et corrélation de Spearman avec les explications d'origine.
- Galerie : 3 exemples bien classés et 3 mal classés, texte et structuré côte à côte (HTML + PNG).
"""
import argparse
import copy
import html
import json
import re
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients
from scipy.stats import spearmanr

from src.ablation import select_best_fusion_from_val
from src.data.dataset import STRUCT_COLS, _build_struct_matrix, _compute_stats
from src.evaluate import _safe_auc
from src.models import build_model
from src.tracking import get_dvc_lock_hash, get_git_hash, mlflow_run
from src.utils import get_logger, load_params, paths

TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def parse_args(argv=None):
    """Analyse les arguments CLI du script d'explicabilité."""
    parser = argparse.ArgumentParser(description="Explicabilité multimodale (projet6)")
    parser.add_argument("--models-dir", default=None, help="Répertoire racine des modèles")
    parser.add_argument(
        "--model",
        default=None,
        help="Nom explicite du modèle à expliquer (sinon meilleure fusion sur validation)",
    )
    parser.add_argument("--out-dir", default=None, help="Répertoire de sortie (défaut: reports/task5/E)")
    parser.add_argument("--seed", type=int, default=42, help="Graine fixe pour permutations/sanity check")
    parser.add_argument("--ig-steps", type=int, default=40, help="Nombre d'étapes Integrated Gradients")
    parser.add_argument(
        "--n-fidelity",
        type=int,
        default=40,
        help="Nombre d'exemples test utilisés pour les courbes de fidélité texte",
    )
    parser.add_argument("--n-perm", type=int, default=10, help="Répétitions pour l'importance par permutation")
    parser.add_argument("--smoke", action="store_true", help="Mode fumée rapide (peu d'exemples)")
    return parser.parse_args(argv)


def _load_ensemble(models_root, model_name, device):
    """Charge tous les checkpoints seed_*.pt d'un modèle donné."""
    sub = Path(models_root) / model_name
    ckpts = sorted(sub.glob("seed_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
    if not ckpts:
        raise FileNotFoundError(f"Aucun checkpoint trouvé dans {sub}")
    items = []
    for p in ckpts:
        ckpt = torch.load(p, map_location=device, weights_only=False)
        cfg = ckpt["model_cfg"]
        model = build_model(cfg, d_text=int(ckpt["d_text"]), d_struct=int(ckpt["d_struct"]))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        items.append((int(ckpt["seed"]), model, ckpt["stats"], cfg, int(ckpt["d_text"]), int(ckpt["d_struct"])))
    return items


@torch.no_grad()
def _predict_probs_and_logits(items, x_text, x_struct_raw, mask_text, mask_struct, device):
    """Retourne les probabilités et logits moyens sur l'ensemble des graines."""
    t_text = torch.from_numpy(x_text.astype(np.float32)).to(device)
    t_mt = torch.from_numpy(mask_text.astype(np.float32)).to(device)
    t_ms = torch.from_numpy(mask_struct.astype(np.float32)).to(device)
    clean_s = np.nan_to_num(x_struct_raw, nan=0.0).astype(np.float32)

    all_probs, all_logits = [], []
    for _, model, stats, _, _, _ in items:
        mean, std = np.asarray(stats[0], dtype=np.float32), np.asarray(stats[1], dtype=np.float32)
        s_std = (clean_s - mean) / std
        s_std = np.where(mask_struct[:, None] == 0.0, 0.0, s_std).astype(np.float32)
        out = model({"text": t_text, "struct": torch.from_numpy(s_std).to(device)}, {"text": t_mt, "struct": t_ms})
        logits = out["logit"].cpu().numpy()
        all_logits.append(logits)
        all_probs.append(1.0 / (1.0 + np.exp(-logits)))
    return np.mean(all_probs, axis=0), np.mean(all_logits, axis=0)


def compute_exact_shapley(items, x_text, x_struct_raw, test_df, device):
    """Calcule les valeurs de Shapley exactes des 2 modalités sur les 4 combinaisons de masques."""
    n = len(test_df)
    ones = np.ones(n, dtype=np.float32)
    zeros = np.zeros(n, dtype=np.float32)

    v00, _ = _predict_probs_and_logits(items, np.zeros_like(x_text), np.zeros_like(x_struct_raw), zeros, zeros, device)
    v10, _ = _predict_probs_and_logits(items, x_text, np.zeros_like(x_struct_raw), ones, zeros, device)
    v01, _ = _predict_probs_and_logits(items, np.zeros_like(x_text), x_struct_raw, zeros, ones, device)
    v11, _ = _predict_probs_and_logits(items, x_text, x_struct_raw, ones, ones, device)

    phi_text = 0.5 * (v10 - v00) + 0.5 * (v11 - v01)
    phi_struct = 0.5 * (v01 - v00) + 0.5 * (v11 - v10)

    df = pd.DataFrame({
        "candidate_id": test_df["candidate_id"].tolist(),
        "label": test_df["label"].to_numpy(dtype=int),
        "category": test_df["category"].tolist(),
        "v_00": np.round(v00, 5),
        "v_10_text": np.round(v10, 5),
        "v_01_struct": np.round(v01, 5),
        "v_11_both": np.round(v11, 5),
        "phi_text": np.round(phi_text, 5),
        "phi_struct": np.round(phi_struct, 5),
        "abs_phi_text": np.round(np.abs(phi_text), 5),
        "abs_phi_struct": np.round(np.abs(phi_struct), 5),
    })

    summary_rows = [
        {
            "niveau": "global",
            "groupe": "tous",
            "effectif": int(len(df)),
            "phi_text_mean": round(float(df["phi_text"].mean()), 4),
            "phi_struct_mean": round(float(df["phi_struct"].mean()), 4),
            "abs_phi_text_mean": round(float(df["abs_phi_text"].mean()), 4),
            "abs_phi_struct_mean": round(float(df["abs_phi_struct"].mean()), 4),
        }
    ]
    for cls_val, sub in df.groupby("label"):
        summary_rows.append({
            "niveau": "classe",
            "groupe": str(cls_val),
            "effectif": int(len(sub)),
            "phi_text_mean": round(float(sub["phi_text"].mean()), 4),
            "phi_struct_mean": round(float(sub["phi_struct"].mean()), 4),
            "abs_phi_text_mean": round(float(sub["abs_phi_text"].mean()), 4),
            "abs_phi_struct_mean": round(float(sub["abs_phi_struct"].mean()), 4),
        })
    for cat_val, sub in df.groupby("category"):
        summary_rows.append({
            "niveau": "category",
            "groupe": str(cat_val),
            "effectif": int(len(sub)),
            "phi_text_mean": round(float(sub["phi_text"].mean()), 4),
            "phi_struct_mean": round(float(sub["phi_struct"].mean()), 4),
            "abs_phi_text_mean": round(float(sub["abs_phi_text"].mean()), 4),
            "abs_phi_struct_mean": round(float(sub["abs_phi_struct"].mean()), 4),
        })

    return df, pd.DataFrame(summary_rows)


def _plot_shapley(summary_df, out_path):
    """Visualise les contributions |Shapley| moyennes globalement, par classe et par catégorie."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    sub_cls = summary_df[summary_df["niveau"].isin(["global", "classe"])].copy()
    labels_cls = [f"{r['niveau']}:{r['groupe']}" for _, r in sub_cls.iterrows()]
    x = np.arange(len(labels_cls))
    axes[0].bar(x - 0.18, sub_cls["abs_phi_text_mean"], width=0.36, label="|φ_text|")
    axes[0].bar(x + 0.18, sub_cls["abs_phi_struct_mean"], width=0.36, label="|φ_struct|")
    axes[0].set(xticks=x, xticklabels=labels_cls, ylabel="Importance moyenne |φ|", title="Shapley (global & classe)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    sub_cat = summary_df[summary_df["niveau"] == "category"].copy()
    x2 = np.arange(len(sub_cat))
    axes[1].bar(x2 - 0.18, sub_cat["abs_phi_text_mean"], width=0.36, label="|φ_text|")
    axes[1].bar(x2 + 0.18, sub_cat["abs_phi_struct_mean"], width=0.36, label="|φ_struct|")
    axes[1].set(xticks=x2, xticklabels=sub_cat["groupe"].tolist(), title="Shapley par category")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


@torch.no_grad()
def compute_emap(items, x_text, x_struct_raw, y_true, device):
    """Calcule la projection additive EMAP (Hessel & Lee 2020) sur toutes les paires N x N du test."""
    n = len(y_true)
    t_text = torch.from_numpy(x_text.astype(np.float32)).to(device)
    ones_pair = torch.ones(n * n, dtype=torch.float32, device=device)
    clean_s = np.nan_to_num(x_struct_raw, nan=0.0).astype(np.float32)

    # Construit toutes les paires (texte_i, struct_j) dans l'espace de logits.
    t_text_rep = t_text.repeat_interleave(n, dim=0)
    logit_mat_acc = np.zeros((n, n), dtype=np.float64)

    for _, model, stats, _, _, _ in items:
        mean, std = np.asarray(stats[0], dtype=np.float32), np.asarray(stats[1], dtype=np.float32)
        s_std = ((clean_s - mean) / std).astype(np.float32)
        t_s_rep = torch.from_numpy(s_std).to(device).repeat(n, 1)

        # Inférence par blocs pour limiter l'empreinte mémoire sur CPU.
        logits_flat = []
        chunk = 4096
        for start in range(0, n * n, chunk):
            end = min(n * n, start + chunk)
            out = model(
                {"text": t_text_rep[start:end], "struct": t_s_rep[start:end]},
                {"text": ones_pair[start:end], "struct": ones_pair[start:end]},
            )
            logits_flat.append(out["logit"].cpu().numpy())
        logit_mat_acc += np.concatenate(logits_flat).reshape(n, n)

    L = logit_mat_acc / len(items)
    row_mean = np.mean(L, axis=1, keepdims=True)
    col_mean = np.mean(L, axis=0, keepdims=True)
    mu = float(np.mean(L))
    L_emap = row_mean + col_mean - mu
    interaction = L - L_emap

    orig_diag = np.diag(L)
    emap_diag = np.diag(L_emap)
    orig_prob = 1.0 / (1.0 + np.exp(-orig_diag))
    emap_prob = 1.0 / (1.0 + np.exp(-emap_diag))

    auc_orig = _safe_auc(y_true, orig_prob)
    auc_emap = _safe_auc(y_true, emap_prob)
    inter_var = float(np.var(interaction) / max(np.var(L), 1e-12))

    return {
        "n_pairs": int(n * n),
        "auc_original": round(auc_orig, 4),
        "auc_emap": round(auc_emap, 4),
        "auc_delta": round(auc_emap - auc_orig, 4),
        "interaction_var_ratio": round(inter_var, 4),
        "mean_abs_logit_diff": round(float(np.mean(np.abs(orig_diag - emap_diag))), 4),
        "orig_prob": orig_prob,
        "emap_prob": emap_prob,
    }


def _plot_emap(emap_res, y_true, out_path):
    """Compare graphiquement les scores originaux et projetés EMAP."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    axes[0].scatter(emap_res["orig_prob"], emap_res["emap_prob"], c=y_true, cmap="coolwarm", alpha=0.7, s=22)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0)
    axes[0].set(
        xlabel="Probabilité originale",
        ylabel="Probabilité EMAP",
        title="Scores test : original vs EMAP",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    axes[0].grid(alpha=0.25)

    bars = axes[1].bar(
        ["Originale", "EMAP"],
        [emap_res["auc_original"], emap_res["auc_emap"]],
        color=["#2563eb", "#f97316"],
    )
    axes[1].set(ylabel="AUC test", ylim=(0.5, 1.02), title="Comparaison AUC (original vs EMAP)")
    for b, val in zip(bars, [emap_res["auc_original"], emap_res["auc_emap"]]):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.01, f"{val:.4f}", ha="center", fontsize=9)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def compute_word_occlusion(items, text, struct_raw, pipe, device):
    """Mesure l'importance de chaque mot du CV brut par occlusion via text_pipeline.joblib."""
    tokens = TOKEN_RE.findall(str(text))
    word_tokens = [t for t in tokens if re.match(r"\w+", t)]
    unique_words = sorted(set(w.lower() for w in word_tokens))

    x_orig = pipe.transform([str(text)]).astype(np.float32)
    s_orig = struct_raw[None, :].astype(np.float32)
    ones1 = np.ones(1, dtype=np.float32)
    p_orig, _ = _predict_probs_and_logits(items, x_orig, s_orig, ones1, ones1, device)
    p0 = float(p_orig[0])

    if not unique_words:
        return p0, [], {}

    occluded_texts = []
    for uw in unique_words:
        kept = [t for t in tokens if t.lower() != uw]
        occluded_texts.append(" ".join(kept) if kept else "")

    x_occ = pipe.transform(occluded_texts).astype(np.float32)
    s_rep = np.repeat(s_orig, len(unique_words), axis=0)
    ones = np.ones(len(unique_words), dtype=np.float32)
    p_occ, _ = _predict_probs_and_logits(items, x_occ, s_rep, ones, ones, device)

    scores = {uw: float(p0 - p_occ[i]) for i, uw in enumerate(unique_words)}
    tok_scores = [(t, scores.get(t.lower(), 0.0) if re.match(r"\w+", t) else 0.0) for t in tokens]
    return p0, tok_scores, scores


def compute_integrated_gradients(items, x_text, x_struct_raw, device, n_steps=40):
    """Calcule les attributions Integrated Gradients (captum) sur les variables structurées."""
    n, d_s = x_struct_raw.shape
    clean_s = np.nan_to_num(x_struct_raw, nan=0.0).astype(np.float32)
    t_text = torch.from_numpy(x_text.astype(np.float32)).to(device)

    attr_acc = np.zeros((n, d_s), dtype=np.float64)
    for _, model, stats, _, _, _ in items:
        mean, std = np.asarray(stats[0], dtype=np.float32), np.asarray(stats[1], dtype=np.float32)
        s_std = torch.from_numpy(((clean_s - mean) / std).astype(np.float32)).to(device)
        baseline = torch.zeros_like(s_std)

        def forward_struct(s_in, text_in):
            ones_in = torch.ones(s_in.size(0), dtype=s_in.dtype, device=s_in.device)
            out = model({"text": text_in, "struct": s_in}, {"text": ones_in, "struct": ones_in})
            return out["logit"]

        ig = IntegratedGradients(forward_struct)
        attr = ig.attribute(s_std, baselines=baseline, additional_forward_args=(t_text,), n_steps=n_steps)
        attr_acc += attr.detach().cpu().numpy()

    return (attr_acc / len(items)).astype(np.float32)


def compute_permutation_importance(items, x_text, x_struct_raw, y_true, device, n_repeats=10, seed=42):
    """Calcule la baisse moyenne d'AUC lorsque chaque variable structurée est permutée."""
    n, d_s = x_struct_raw.shape
    ones = np.ones(n, dtype=np.float32)
    p_base, _ = _predict_probs_and_logits(items, x_text, x_struct_raw, ones, ones, device)
    auc_base = _safe_auc(y_true, p_base)
    rng = np.random.default_rng(int(seed))

    means, stds = [], []
    for j in range(d_s):
        drops = []
        for _ in range(n_repeats):
            xs_p = x_struct_raw.copy()
            xs_p[:, j] = xs_p[rng.permutation(n), j]
            p_perm, _ = _predict_probs_and_logits(items, x_text, xs_p, ones, ones, device)
            drops.append(auc_base - _safe_auc(y_true, p_perm))
        means.append(float(np.mean(drops)))
        stds.append(float(np.std(drops, ddof=1 if len(drops) > 1 else 0)))
    return np.array(means), np.array(stds)


def _plot_struct_importance(ig_attrs, perm_mean, perm_std, out_path):
    """Compare |Integrated Gradients| moyen et importance par permutation des variables structurées."""
    ig_mean = np.mean(np.abs(ig_attrs), axis=0)
    y = np.arange(len(STRUCT_COLS))
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8))
    axes[0].barh(y, ig_mean, color="#0ea5e9")
    axes[0].set(yticks=y, yticklabels=STRUCT_COLS, xlabel="|IG| moyen", title="Integrated Gradients (captum)")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y, perm_mean, xerr=perm_std, capsize=3, color="#10b981")
    axes[1].set(yticks=y, yticklabels=STRUCT_COLS, xlabel="Baisse AUC", title="Importance par permutation")
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def compute_faithfulness_struct(items, x_text, x_struct_raw, ig_attrs, train_stats, device, seed=42):
    """Courbes de suppression et d'insertion sur les 5 variables structurées (IG vs aléatoire)."""
    n, d_s = x_struct_raw.shape
    mean, std = train_stats
    clean_s = np.nan_to_num(x_struct_raw, nan=0.0).astype(np.float32)
    x_std = ((clean_s - mean) / std).astype(np.float32)
    ones = np.ones(n, dtype=np.float32)
    p_orig, _ = _predict_probs_and_logits(items, x_text, x_struct_raw, ones, ones, device)
    target_cls = (p_orig >= 0.5).astype(int)

    def _target_prob(p):
        return float(np.mean(np.where(target_cls == 1, p, 1.0 - p)))

    rng = np.random.default_rng(int(seed))
    ig_order = np.argsort(-np.abs(ig_attrs), axis=1)
    rand_order = np.array([rng.permutation(d_s) for _ in range(n)])

    rows = []
    for k in range(d_s + 1):
        frac = k / d_s
        for mode in ("deletion", "insertion"):
            for order_name, orders in (("IG", ig_order), ("aleatoire", rand_order)):
                xs_mod = x_std.copy() if mode == "deletion" else np.zeros_like(x_std)
                for i in range(n):
                    cols = orders[i, :k]
                    if mode == "deletion":
                        xs_mod[i, cols] = 0.0
                    else:
                        xs_mod[i, cols] = x_std[i, cols]
                xs_raw_mod = xs_mod * std + mean
                p_mod, _ = _predict_probs_and_logits(items, x_text, xs_raw_mod, ones, ones, device)
                rows.append({
                    "mode": mode,
                    "order": order_name,
                    "step": k,
                    "fraction": round(frac, 3),
                    "target_prob": round(_target_prob(p_mod), 4),
                })
    return pd.DataFrame(rows)


def compute_faithfulness_text(items, texts, x_struct_raw, pipe, device, n_samples=40, seed=42):
    """Courbes de suppression et d'insertion sur les mots du CV (occlusion vs aléatoire)."""
    rng = np.random.default_rng(int(seed))
    n = min(n_samples, len(texts))
    idxs = rng.choice(len(texts), size=n, replace=False) if n < len(texts) else np.arange(len(texts))
    fractions = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    prepared = []
    for i in idxs:
        p0, _, scores = compute_word_occlusion(items, texts[i], x_struct_raw[i], pipe, device)
        target_cls = 1 if p0 >= 0.5 else 0
        words = list(scores.keys())
        if not words:
            continue
        # Oriente l'importance vers la classe prédite.
        signed = {w: (scores[w] if target_cls == 1 else -scores[w]) for w in words}
        ord_occ = sorted(words, key=lambda w: -signed[w])
        ord_rnd = list(words)
        rng.shuffle(ord_rnd)
        prepared.append((texts[i], x_struct_raw[i], target_cls, ord_occ, ord_rnd))

    rows = []
    for frac in fractions:
        for mode in ("deletion", "insertion"):
            for order_name in ("occlusion", "aleatoire"):
                mod_texts = []
                xs_list = []
                cls_list = []
                for text, xs, tc, ord_occ, ord_rnd in prepared:
                    order = ord_occ if order_name == "occlusion" else ord_rnd
                    k = int(round(len(order) * frac))
                    chosen = set(order[:k])
                    tokens = TOKEN_RE.findall(str(text))
                    if mode == "deletion":
                        kept = [t for t in tokens if t.lower() not in chosen]
                    else:
                        kept = [t for t in tokens if (not re.match(r"\w+", t)) or (t.lower() in chosen)]
                    mod_texts.append(" ".join(kept))
                    xs_list.append(xs)
                    cls_list.append(tc)

                xt = pipe.transform(mod_texts).astype(np.float32)
                xs_arr = np.stack(xs_list, axis=0).astype(np.float32)
                ones = np.ones(len(mod_texts), dtype=np.float32)
                probs, _ = _predict_probs_and_logits(items, xt, xs_arr, ones, ones, device)
                t_arr = np.array(cls_list)
                mean_tp = float(np.mean(np.where(t_arr == 1, probs, 1.0 - probs)))
                rows.append({
                    "mode": mode,
                    "order": order_name,
                    "fraction": frac,
                    "target_prob": round(mean_tp, 4),
                })
    return pd.DataFrame(rows)


def _plot_faithfulness(df, title_prefix, out_path):
    """Trace suppression et insertion côte à côte (explication vs ordre aléatoire)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    for ax, mode, subtitle in zip(axes, ("deletion", "insertion"), ("Suppression (↓ mieux)", "Insertion (↑ mieux)")):
        sub_m = df[df["mode"] == mode]
        for order_name, sub in sub_m.groupby("order"):
            sub = sub.sort_values("fraction")
            ax.plot(sub["fraction"], sub["target_prob"], marker="o", lw=1.8, label=order_name)
        ax.set(
            xlabel="Fraction de features modifiées",
            ylabel="Probabilité classe prédite",
            title=f"{title_prefix} — {subtitle}",
            ylim=(0.35, 1.02),
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _randomize_model_weights(model, seed):
    """Réinitialise aléatoirement tous les paramètres entraînables du modèle (sanity check)."""
    rand_model = copy.deepcopy(model)
    torch.manual_seed(int(seed))
    for m in rand_model.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
        elif isinstance(m, nn.Parameter):
            nn.init.normal_(m, std=0.02)
    rand_model.eval()
    return rand_model


def run_sanity_check(items, x_text, x_struct_raw, ig_orig, phi_text_orig, phi_struct_orig, device, seed=42):
    """Compare les explications du modèle entraîné à celles d'un modèle à poids randomisés (Spearman)."""
    rand_items = []
    for s_idx, (s, model, stats, cfg, d_t, d_s) in enumerate(items):
        rand_m = _randomize_model_weights(model, seed + 1000 + s_idx)
        rand_items.append((s, rand_m, stats, cfg, d_t, d_s))

    ig_rand = compute_integrated_gradients(rand_items, x_text, x_struct_raw, device, n_steps=25)
    n = len(x_text)
    ones, zeros = np.ones(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    v00, _ = _predict_probs_and_logits(
        rand_items, np.zeros_like(x_text), np.zeros_like(x_struct_raw), zeros, zeros, device
    )
    v10, _ = _predict_probs_and_logits(rand_items, x_text, np.zeros_like(x_struct_raw), ones, zeros, device)
    v01, _ = _predict_probs_and_logits(rand_items, np.zeros_like(x_text), x_struct_raw, zeros, ones, device)
    v11, _ = _predict_probs_and_logits(rand_items, x_text, x_struct_raw, ones, ones, device)
    phi_t_rand = 0.5 * (v10 - v00) + 0.5 * (v11 - v01)
    phi_s_rand = 0.5 * (v01 - v00) + 0.5 * (v11 - v10)

    def _rho(a, b):
        val = spearmanr(np.ravel(a), np.ravel(b)).statistic
        return float(val) if np.isfinite(val) else 0.0

    res = {
        "spearman_ig_global": round(_rho(ig_orig, ig_rand), 4),
        "spearman_ig_abs": round(_rho(np.abs(ig_orig), np.abs(ig_rand)), 4),
        "spearman_shapley_text": round(_rho(phi_text_orig, phi_t_rand), 4),
        "spearman_shapley_struct": round(_rho(phi_struct_orig, phi_s_rand), 4),
    }
    return res


def _select_gallery_indices(y_true, probs):
    """Sélectionne 3 exemples bien classés (TP, TN, proche seuil) et 3 mal classés (plus fortes erreurs)."""
    pred = (probs >= 0.5).astype(int)
    correct_idx = np.flatnonzero(pred == y_true)
    wrong_idx = np.flatnonzero(pred != y_true)

    tp = [i for i in correct_idx if y_true[i] == 1]
    tn = [i for i in correct_idx if y_true[i] == 0]
    chosen_ok = []
    if tp:
        chosen_ok.append(max(tp, key=lambda i: probs[i]))
    if tn:
        chosen_ok.append(min(tn, key=lambda i: probs[i]))
    rem_ok = [i for i in correct_idx if i not in chosen_ok]
    if rem_ok:
        chosen_ok.append(min(rem_ok, key=lambda i: abs(probs[i] - 0.5)))
    while len(chosen_ok) < 3 and rem_ok:
        cand = rem_ok.pop(0)
        if cand not in chosen_ok:
            chosen_ok.append(cand)

    wrong_sorted = sorted(wrong_idx, key=lambda i: -abs(probs[i] - y_true[i]))
    chosen_err = list(wrong_sorted[:3])
    return chosen_ok[:3], chosen_err


def _build_gallery(items, test_df, x_struct_raw, ig_attrs, probs, pipe, device, out_dir):
    """Construit la galerie (3 bien classés + 3 mal classés) en HTML et en PNG."""
    y_true = test_df["label"].to_numpy(dtype=int)
    ok_idx, err_idx = _select_gallery_indices(y_true, probs)
    entries = []
    for group_label, idxs in (("Bien classé", ok_idx), ("Mal classé", err_idx)):
        for idx in idxs:
            row = test_df.iloc[idx]
            p0, tok_scores, word_map = compute_word_occlusion(items, row["text"], x_struct_raw[idx], pipe, device)
            entries.append({
                "idx": int(idx),
                "group": group_label,
                "candidate_id": str(row["candidate_id"]),
                "category": str(row["category"]),
                "label": int(row["label"]),
                "pred": int(p0 >= 0.5),
                "prob": float(p0),
                "tok_scores": tok_scores,
                "top_words": sorted(word_map.items(), key=lambda x: -abs(x[1]))[:6],
                "ig": ig_attrs[idx],
                "struct_raw": x_struct_raw[idx],
            })

    # Export HTML (texte surligné + barres structuré côte à côte).
    html_parts = [
        "<!doctype html><html lang='fr'><head><meta charset='utf-8'>",
        "<title>Galerie d'explications — Projet 6</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:20px;background:#f8fafc;color:#0f172a}"
        ".card{background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:14px;margin-bottom:16px}"
        ".ok{border-left:5px solid #16a34a}.err{border-left:5px solid #dc2626}"
        ".grid{display:grid;grid-template-columns:1.5fr 1fr;gap:16px;align-items:start}"
        ".tok{padding:1px 3px;border-radius:3px;display:inline-block;margin:1px 0}"
        "table{width:100%;border-collapse:collapse;font-size:12px}"
        "td,th{padding:4px 6px;border-bottom:1px solid #e2e8f0;text-align:left}</style></head><body>",
        "<h1>Galerie d'explications locales (3 bien classés, 3 mal classés)</h1>",
    ]
    for e in entries:
        cls = "ok" if e["group"] == "Bien classé" else "err"
        max_abs = max((abs(s) for _, s in e["tok_scores"]), default=1e-6) or 1e-6
        spans = []
        for tok, sc in e["tok_scores"]:
            alpha = min(0.75, abs(sc) / max_abs * 0.75)
            bg = f"rgba(22,163,74,{alpha:.2f})" if sc >= 0 else f"rgba(220,38,38,{alpha:.2f})"
            spans.append(
                f"<span class='tok' title='{sc:+.4f}' style='background:{bg}'>{html.escape(tok)}</span>"
            )
        rows_html = "".join(
            f"<tr><td>{c}</td><td>{e['struct_raw'][j]:.2f}</td><td>{e['ig'][j]:+.4f}</td></tr>"
            for j, c in enumerate(STRUCT_COLS)
        )
        html_parts.append(
            f"<div class='card {cls}'><h3>{e['group']} — {e['candidate_id']} ({e['category']}) "
            f"| réel={e['label']} prédit={e['pred']} (p={e['prob']:.3f})</h3>"
            f"<div class='grid'><div><strong>Texte (occlusion de mots)</strong><p>{' '.join(spans)}</p></div>"
            f"<div><strong>Structuré (Integrated Gradients)</strong>"
            f"<table><tr><th>Variable</th><th>Valeur</th><th>IG</th></tr>{rows_html}</table></div></div></div>"
        )
    html_parts.append("</body></html>")
    (out_dir / "gallery.html").write_text("\n".join(html_parts), encoding="utf-8")

    # Export PNG (panneau texte top mots + panneau structuré IG côte à côte).
    n_ent = max(len(entries), 1)
    fig, axes = plt.subplots(n_ent, 2, figsize=(11.0, 2.5 * n_ent))
    if n_ent == 1:
        axes = np.array([axes])
    for i, e in enumerate(entries):
        top_w = e["top_words"][::-1]
        w_labels = [w for w, _ in top_w]
        w_vals = [v for _, v in top_w]
        w_colors = ["#16a34a" if v >= 0 else "#dc2626" for v in w_vals]
        axes[i, 0].barh(range(len(w_labels)), w_vals, color=w_colors)
        axes[i, 0].set_yticks(range(len(w_labels)))
        axes[i, 0].set_yticklabels(w_labels, fontsize=8)
        axes[i, 0].axvline(0, color="k", lw=0.7)
        axes[i, 0].set_title(
            f"{e['group']} : {e['candidate_id']} | y={e['label']}, p={e['prob']:.2f} (top mots)",
            fontsize=9,
        )
        axes[i, 0].grid(axis="x", alpha=0.2)

        s_vals = e["ig"]
        s_colors = ["#16a34a" if v >= 0 else "#dc2626" for v in s_vals]
        axes[i, 1].barh(range(len(STRUCT_COLS)), s_vals, color=s_colors)
        axes[i, 1].set_yticks(range(len(STRUCT_COLS)))
        axes[i, 1].set_yticklabels(STRUCT_COLS, fontsize=8)
        axes[i, 1].axvline(0, color="k", lw=0.7)
        axes[i, 1].set_title("Structuré — Integrated Gradients", fontsize=9)
        axes[i, 1].grid(axis="x", alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_dir / "gallery.png", dpi=130)
    plt.close(fig)
    return entries


def run_explain(
    params,
    models_root,
    model_name=None,
    out_dir=None,
    seed=42,
    ig_steps=40,
    n_fidelity=40,
    n_perm=10,
    smoke=False,
    log=None,
):
    """Exécute la suite complète d'explicabilité sur la meilleure fusion (ou --model)."""
    reports_root = paths(params)["reports"]
    out_dir = Path(out_dir) if out_dir else reports_root / "task5" / "E"
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = paths(params)["processed"]

    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda")
    best_fusion, val_scores = select_best_fusion_from_val(models_root)
    target_model = model_name or best_fusion
    items = _load_ensemble(models_root, target_model, device)

    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    x_text_test = np.load(processed_dir / "emb_test.npy").astype(np.float32)
    if smoke:
        test_df = test_df.head(12).reset_index(drop=True)
        x_text_test = x_text_test[:12]

    x_struct_test = _build_struct_matrix(test_df, params)
    train_stats = _compute_stats(_build_struct_matrix(train_df, params))
    y_test = test_df["label"].to_numpy(dtype=int)
    pipe = joblib.load(processed_dir / "text_pipeline.joblib")
    ones = np.ones(len(y_test), dtype=np.float32)
    probs_test, _ = _predict_probs_and_logits(items, x_text_test, x_struct_test, ones, ones, device)

    # 1. Shapley exact des 2 modalités.
    df_shap, df_shap_sum = compute_exact_shapley(items, x_text_test, x_struct_test, test_df, device)
    df_shap.to_csv(out_dir / "shapley_per_example.csv", index=False, encoding="utf-8-sig")
    df_shap_sum.to_csv(out_dir / "shapley_summary.csv", index=False, encoding="utf-8-sig")
    _plot_shapley(df_shap_sum, out_dir / "shapley_summary.png")

    # 2. EMAP (Hessel & Lee 2020).
    emap_res = compute_emap(items, x_text_test, x_struct_test, y_test, device)
    _plot_emap(emap_res, y_test, out_dir / "emap_comparison.png")
    emap_json = {k: v for k, v in emap_res.items() if not isinstance(v, np.ndarray)}
    with open(out_dir / "emap_summary.json", "w", encoding="utf-8") as f:
        json.dump(emap_json, f, indent=2)

    # 3. Structuré : Integrated Gradients (captum) + importance par permutation.
    ig_attrs = compute_integrated_gradients(
        items, x_text_test, x_struct_test, device, n_steps=10 if smoke else ig_steps
    )
    perm_mean, perm_std = compute_permutation_importance(
        items, x_text_test, x_struct_test, y_test, device, n_repeats=3 if smoke else n_perm, seed=seed
    )
    df_struct_imp = pd.DataFrame({
        "variable": STRUCT_COLS,
        "ig_abs_mean": np.round(np.mean(np.abs(ig_attrs), axis=0), 5),
        "perm_auc_drop_mean": np.round(perm_mean, 5),
        "perm_auc_drop_std": np.round(perm_std, 5),
    })
    df_struct_imp.to_csv(out_dir / "struct_importance.csv", index=False, encoding="utf-8-sig")
    _plot_struct_importance(ig_attrs, perm_mean, perm_std, out_dir / "struct_importance.png")

    # 4. Fidélité (suppression & insertion vs ordre aléatoire).
    df_faith_s = compute_faithfulness_struct(
        items, x_text_test, x_struct_test, ig_attrs, train_stats, device, seed=seed
    )
    df_faith_s.to_csv(out_dir / "faithfulness_struct.csv", index=False, encoding="utf-8-sig")
    _plot_faithfulness(df_faith_s, "Structuré (IG)", out_dir / "faithfulness_struct.png")

    df_faith_t = compute_faithfulness_text(
        items,
        test_df["text"].tolist(),
        x_struct_test,
        pipe,
        device,
        n_samples=6 if smoke else n_fidelity,
        seed=seed,
    )
    df_faith_t.to_csv(out_dir / "faithfulness_text.csv", index=False, encoding="utf-8-sig")
    _plot_faithfulness(df_faith_t, "Texte (occlusion)", out_dir / "faithfulness_text.png")

    # 5. Sanity check (randomisation des poids + corrélation de Spearman).
    sanity = run_sanity_check(
        items,
        x_text_test,
        x_struct_test,
        ig_attrs,
        df_shap["phi_text"].to_numpy(),
        df_shap["phi_struct"].to_numpy(),
        device,
        seed=seed,
    )
    with open(out_dir / "sanity_check.json", "w", encoding="utf-8") as f:
        json.dump(sanity, f, indent=2)

    # 6. Galerie (3 bien classés + 3 mal classés).
    _build_gallery(items, test_df, x_struct_test, ig_attrs, probs_test, pipe, device, out_dir)

    summary = {
        "explained_model": target_model,
        "best_fusion_val": best_fusion,
        "val_scores": val_scores,
        "n_seeds": len(items),
        "n_test": int(len(y_test)),
        "emap": emap_json,
        "sanity_check": sanity,
    }
    with open(out_dir / "explain_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with mlflow_run(params, run_name=f"explain_{target_model}"):
        mlflow.log_params({
            "explained_model": target_model,
            "best_fusion_val": best_fusion,
            "git_commit": get_git_hash(),
            "dvc_lock_hash": get_dvc_lock_hash(),
            "seed": int(seed),
        })
        mlflow.log_metrics({
            "emap_auc_original": emap_json["auc_original"],
            "emap_auc_projected": emap_json["auc_emap"],
            "emap_interaction_var_ratio": emap_json["interaction_var_ratio"],
            "sanity_spearman_ig": sanity["spearman_ig_global"],
            "sanity_spearman_shapley_text": sanity["spearman_shapley_text"],
            "sanity_spearman_shapley_struct": sanity["spearman_shapley_struct"],
        })
        mlflow.log_artifacts(str(out_dir), artifact_path=f"task5_E/{target_model}")

    if log is not None:
        log.info(json.dumps(summary, ensure_ascii=False))
    return summary


def main(argv=None):
    """Point d'entrée CLI pour l'explicabilité."""
    args = parse_args(argv)
    params = load_params()
    log = get_logger("explain")
    models_root = Path(args.models_dir) if args.models_dir else paths(params).get("models", Path("models"))
    return run_explain(
        params=params,
        models_root=models_root,
        model_name=args.model,
        out_dir=args.out_dir,
        seed=args.seed,
        ig_steps=args.ig_steps,
        n_fidelity=args.n_fidelity,
        n_perm=args.n_perm,
        smoke=args.smoke,
        log=log,
    )


if __name__ == "__main__":
    main()
