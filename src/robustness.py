"""Évaluation de robustesse (Tâche 5D) sur les modèles optimisés (moyenne sur les graines)."""
import argparse
import copy
import json
import random
import tempfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from src.data.dataset import _build_struct_matrix, _compute_stats
from src.evaluate import _discover_checkpoints, _mean_std, _safe_auc
from src.evaluation.rigorous import DEFAULT_MODELS
from src.models import build_model
from src.tracking import get_dvc_lock_hash, get_git_hash, mlflow_run
from src.train import train_seed
from src.utils import get_logger, load_params, paths

MISSING_RATES = [0.0, 0.25, 0.5, 1.0]
TYPO_RATES = [0.0, 0.05, 0.1, 0.2, 0.3]
TRUNC_RATES = [0.0, 0.25, 0.5, 0.75, 0.9]
NOISE_SIGMAS = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
OUTLIER_RATES = [0.0, 0.05, 0.1, 0.2, 0.3]


def parse_args(argv=None):
    """Analyse les arguments CLI de l'évaluation de robustesse."""
    parser = argparse.ArgumentParser(description="Tests de robustesse multimodaux (projet6)")
    parser.add_argument("--models-dir", default=None, help="Répertoire des modèles optimisés")
    parser.add_argument("--best-dir", default="configs/best", help="Répertoire des configs optimisées")
    parser.add_argument("--out-dir", default=None, help="Dossier de sortie (défaut: reports/task5/D)")
    parser.add_argument("--seed", type=int, default=42, help="Graine fixe pour les perturbations")
    parser.add_argument(
        "--loco-seeds",
        default="0,1,2",
        help="Graines utilisées pour le leave-one-category-out (défaut : 0,1,2)",
    )
    parser.add_argument("--skip-loco", action="store_true", help="Ignore la partie leave-one-category-out")
    parser.add_argument("--smoke", action="store_true", help="Mode fumée rapide (1 époque, 1 graine)")
    return parser.parse_args(argv)


def _load_model_ensemble(models_root, model_names, device):
    """Charge tous les checkpoints (par graine) pour chaque modèle demandé."""
    grouped = _discover_checkpoints(models_root, filter_names=set(model_names))
    ensembles = {}
    for name, ckpt_paths in grouped.items():
        items = []
        for p in sorted(ckpt_paths, key=lambda x: int(x.stem.split("_")[1])):
            ckpt = torch.load(p, map_location=device, weights_only=False)
            cfg = ckpt["model_cfg"]
            model = build_model(cfg, d_text=int(ckpt["d_text"]), d_struct=int(ckpt["d_struct"]))
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device)
            model.eval()
            items.append((int(ckpt["seed"]), model, ckpt.get("stats")))
        ensembles[name] = items
    return ensembles


@torch.no_grad()
def _predict_ensemble(items, x_text, x_struct_raw, mask_text, mask_struct, device):
    """Prédit les probabilités pour chaque graine et retourne la matrice (n_seeds, N)."""
    t_text = torch.from_numpy(x_text.astype(np.float32)).to(device)
    t_mt = torch.from_numpy(mask_text.astype(np.float32)).to(device)
    t_ms = torch.from_numpy(mask_struct.astype(np.float32)).to(device)
    clean_s = np.nan_to_num(x_struct_raw, nan=0.0).astype(np.float32)

    all_probs = []
    for _, model, stats in items:
        mean, std = np.asarray(stats[0], dtype=np.float32), np.asarray(stats[1], dtype=np.float32)
        s_std = (clean_s - mean) / std
        s_std = np.where(mask_struct[:, None] == 0.0, 0.0, s_std).astype(np.float32)
        t_s = torch.from_numpy(s_std).to(device)
        out = model({"text": t_text, "struct": t_s}, {"text": t_mt, "struct": t_ms})
        all_probs.append(torch.sigmoid(out["logit"]).cpu().numpy())
    return np.stack(all_probs, axis=0)


@torch.no_grad()
def _predict_ensemble_std_struct(items, x_text, x_struct_std, mask_text, mask_struct, device):
    """Prédit à partir de variables structurées déjà standardisées (utilisé pour bruit/outliers)."""
    t_text = torch.from_numpy(x_text.astype(np.float32)).to(device)
    t_mt = torch.from_numpy(mask_text.astype(np.float32)).to(device)
    t_ms = torch.from_numpy(mask_struct.astype(np.float32)).to(device)
    s_masked = np.where(mask_struct[:, None] == 0.0, 0.0, x_struct_std).astype(np.float32)
    t_s = torch.from_numpy(s_masked).to(device)

    all_probs = []
    for _, model, _ in items:
        out = model({"text": t_text, "struct": t_s}, {"text": t_mt, "struct": t_ms})
        all_probs.append(torch.sigmoid(out["logit"]).cpu().numpy())
    return np.stack(all_probs, axis=0)


def _apply_typos(texts, rate, seed):
    """Introduit des fautes de frappe sur une fraction `rate` des mots (swap, suppression, substitution)."""
    if rate <= 0.0:
        return list(texts)
    rng = random.Random(int(seed))
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    out = []
    for text in texts:
        words = str(text).split()
        new_words = []
        for w in words:
            if len(w) >= 2 and rng.random() < rate:
                op = rng.choice(("swap", "drop", "sub"))
                if op == "swap":
                    i = rng.randrange(len(w) - 1)
                    w = w[:i] + w[i + 1] + w[i] + w[i + 2 :]
                elif op == "drop":
                    i = rng.randrange(len(w))
                    w = w[:i] + w[i + 1 :]
                else:
                    i = rng.randrange(len(w))
                    w = w[:i] + rng.choice(alphabet) + w[i + 1 :]
            new_words.append(w)
        out.append(" ".join(new_words))
    return out


def _apply_truncation(texts, cut_rate):
    """Tronque une fraction `cut_rate` de la fin de chaque texte (conserve au moins 1 mot)."""
    if cut_rate <= 0.0:
        return list(texts)
    keep_ratio = max(0.0, 1.0 - cut_rate)
    out = []
    for text in texts:
        words = str(text).split()
        k = max(1, int(round(len(words) * keep_ratio)))
        out.append(" ".join(words[:k]))
    return out


def _make_derangement(n, seed):
    """Construit une permutation aléatoire sans point fixe (i != perm[i])."""
    rng = np.random.default_rng(int(seed))
    perm = np.arange(n)
    if n < 2:
        return perm
    for _ in range(100):
        cand = rng.permutation(n)
        if np.all(cand != np.arange(n)):
            return cand
    return np.roll(rng.permutation(n), 1)


def _score_matrix(y_true, probs_mat):
    """Calcule AUC moyenne ± é.-t. sur les graines et AUC de l'ensemble (probabilité moyenne)."""
    seed_aucs = [_safe_auc(y_true, p) for p in probs_mat]
    m, s = _mean_std(seed_aucs)
    ens_auc = _safe_auc(y_true, np.mean(probs_mat, axis=0))
    return m, s, ens_auc


def _plot_curves(df, x_col, title, xlabel, out_path):
    """Trace les courbes AUC moyenne (± écart-type) par modèle en fonction de l'intensité."""
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for model_name, sub in df.groupby("model"):
        sub = sub.sort_values(x_col)
        x = sub[x_col].to_numpy(dtype=float)
        y = sub["auc_mean"].to_numpy(dtype=float)
        sd = sub["auc_std"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", lw=1.8, label=model_name)
        ax.fill_between(x, y - sd, y + sd, alpha=0.15)
    ax.set(title=title, xlabel=xlabel, ylabel="AUC test (moy. graines)", ylim=(0.45, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def eval_missing_modality(ensembles, x_text, x_struct_raw, y_true, seed):
    """Évalue l'absence aléatoire de texte puis de structuré à 0, 25, 50 et 100 %."""
    n = len(y_true)
    rng = np.random.default_rng(int(seed))
    rows = []
    for mod in ("text", "struct"):
        order = rng.permutation(n)
        for rate in MISSING_RATES:
            k = int(round(n * rate))
            drop_idx = order[:k]
            mt = np.ones(n, dtype=np.float32)
            ms = np.ones(n, dtype=np.float32)
            xt = x_text.copy()
            xs = x_struct_raw.copy()
            if mod == "text":
                mt[drop_idx] = 0.0
                xt[drop_idx] = 0.0
            else:
                ms[drop_idx] = 0.0
                xs[drop_idx] = 0.0

            for name, items in ensembles.items():
                probs = _predict_ensemble(items, xt, xs, mt, ms, next(iter(items[0][1].parameters())).device)
                m, s, ens = _score_matrix(y_true, probs)
                rows.append({
                    "modality_dropped": mod,
                    "missing_rate": rate,
                    "model": name,
                    "auc_mean": round(m, 4),
                    "auc_std": round(s, 4),
                    "auc_ensemble": round(ens, 4),
                })
    return pd.DataFrame(rows)


def eval_text_perturbations(ensembles, texts, pipe, x_struct_raw, y_true, seed):
    """Évalue fautes de frappe (0..30 %) et troncature, ré-encodés avec text_pipeline.joblib."""
    n = len(y_true)
    ones = np.ones(n, dtype=np.float32)
    rows = []

    for pert, rates in (("typo", TYPO_RATES), ("truncation", TRUNC_RATES)):
        for rate in rates:
            mod_texts = _apply_typos(texts, rate, seed) if pert == "typo" else _apply_truncation(texts, rate)
            xt = pipe.transform(mod_texts).astype(np.float32)
            for name, items in ensembles.items():
                device = next(iter(items[0][1].parameters())).device
                probs = _predict_ensemble(items, xt, x_struct_raw, ones, ones, device)
                m, s, ens = _score_matrix(y_true, probs)
                rows.append({
                    "perturbation": pert,
                    "intensity": rate,
                    "model": name,
                    "auc_mean": round(m, 4),
                    "auc_std": round(s, 4),
                    "auc_ensemble": round(ens, 4),
                })
    return pd.DataFrame(rows)


def eval_struct_perturbations(ensembles, x_text, x_struct_raw, train_stats, y_true, seed):
    """Évalue bruit gaussien et valeurs aberrantes d'intensité croissante sur le structuré."""
    n, d_s = x_struct_raw.shape
    ones = np.ones(n, dtype=np.float32)
    mean, std = train_stats
    x_std_base = ((np.nan_to_num(x_struct_raw, nan=0.0) - mean) / std).astype(np.float32)
    rows = []

    # Bruit gaussien en multiples d'écart-type.
    rng_noise = np.random.default_rng(int(seed))
    noise_unit = rng_noise.standard_normal(x_std_base.shape).astype(np.float32)
    for sigma in NOISE_SIGMAS:
        xs = x_std_base + float(sigma) * noise_unit
        for name, items in ensembles.items():
            device = next(iter(items[0][1].parameters())).device
            probs = _predict_ensemble_std_struct(items, x_text, xs, ones, ones, device)
            m, s, ens = _score_matrix(y_true, probs)
            rows.append({
                "perturbation": "gaussian_noise",
                "intensity": sigma,
                "model": name,
                "auc_mean": round(m, 4),
                "auc_std": round(s, 4),
                "auc_ensemble": round(ens, 4),
            })

    # Valeurs aberrantes (±5 écarts-types sur une fraction croissante des candidats).
    rng_out = np.random.default_rng(int(seed) + 100)
    order = rng_out.permutation(n)
    signs = rng_out.choice([-1.0, 1.0], size=(n, d_s)).astype(np.float32)
    for rate in OUTLIER_RATES:
        xs = x_std_base.copy()
        k = int(round(n * rate))
        if k > 0:
            idx = order[:k]
            xs[idx] = xs[idx] + 5.0 * signs[idx]
        for name, items in ensembles.items():
            device = next(iter(items[0][1].parameters())).device
            probs = _predict_ensemble_std_struct(items, x_text, xs, ones, ones, device)
            m, s, ens = _score_matrix(y_true, probs)
            rows.append({
                "perturbation": "outliers",
                "intensity": rate,
                "model": name,
                "auc_mean": round(m, 4),
                "auc_std": round(s, 4),
                "auc_ensemble": round(ens, 4),
            })

    return pd.DataFrame(rows)


def eval_inconsistency(ensembles, x_text, x_struct_raw, y_true, seed):
    """Mélange le texte d'un candidat avec les données structurées d'un autre (dérangement)."""
    n = len(y_true)
    perm = _make_derangement(n, seed)
    ones = np.ones(n, dtype=np.float32)
    xs_perm = x_struct_raw[perm]
    y_text = y_true
    y_struct = y_true[perm]

    mean_clean = {}
    mean_incoh = {}
    for name, items in ensembles.items():
        device = next(iter(items[0][1].parameters())).device
        mean_clean[name] = np.mean(_predict_ensemble(items, x_text, x_struct_raw, ones, ones, device), axis=0)
        mean_incoh[name] = np.mean(_predict_ensemble(items, x_text, xs_perm, ones, ones, device), axis=0)

    pred_text = (mean_incoh["unimodal_text"] >= 0.5).astype(int)
    pred_struct = (mean_incoh["unimodal_struct"] >= 0.5).astype(int)
    disagree = pred_text != pred_struct

    rows = []
    for name in ("fusion_concat", "fusion_late", "fusion_gmu"):
        if name not in mean_incoh:
            continue
        pc = mean_clean[name]
        pi = mean_incoh[name]
        pred_i = (pi >= 0.5).astype(int)
        conf_clean = float(np.mean(np.maximum(pc, 1.0 - pc)))
        conf_incoh = float(np.mean(np.maximum(pi, 1.0 - pi)))
        follow_text = float(np.mean(pred_i[disagree] == pred_text[disagree])) if disagree.any() else float("nan")
        follow_struct = (
            float(np.mean(pred_i[disagree] == pred_struct[disagree])) if disagree.any() else float("nan")
        )
        rows.append({
            "model": name,
            "auc_clean": round(_safe_auc(y_true, pc), 4),
            "auc_vs_y_text": round(_safe_auc(y_text, pi), 4),
            "auc_vs_y_struct": round(_safe_auc(y_struct, pi), 4),
            "conf_clean": round(conf_clean, 4),
            "conf_inconsistent": round(conf_incoh, 4),
            "conf_delta": round(conf_incoh - conf_clean, 4),
            "n_disagree_text_struct": int(np.sum(disagree)),
            "follow_text_on_disagree": round(follow_text, 4),
            "follow_struct_on_disagree": round(follow_struct, 4),
            "mean_abs_diff_text": round(float(np.mean(np.abs(pi - mean_incoh["unimodal_text"]))), 4),
            "mean_abs_diff_struct": round(float(np.mean(np.abs(pi - mean_incoh["unimodal_struct"]))), 4),
        })
    return pd.DataFrame(rows)


def eval_loco(params, model_names, best_dir="configs/best", loco_seeds=(0, 1, 2), smoke=False):
    """Leave-one-category-out : réajuste TF-IDF+SVD et entraîne sur 3 catégories, teste sur la 4e."""
    processed_dir = paths(params)["processed"]
    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    categories = sorted(train_df["category"].unique().tolist())
    emb_dim = int(params["embed"]["dim"])
    base_seed = int(params["seed"])
    rows = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        for cat in categories:
            tr_c = train_df[train_df["category"] != cat].reset_index(drop=True)
            va_c = val_df[val_df["category"] != cat].reset_index(drop=True)
            te_c = test_df[test_df["category"] == cat].reset_index(drop=True)

            # Réajustement strict de TF-IDF+SVD sur les 3 catégories d'entraînement uniquement.
            tf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
            xtr = tf.fit_transform(tr_c["text"])
            svd = TruncatedSVD(min(emb_dim, xtr.shape[1] - 1), random_state=base_seed).fit(xtr)
            pipe = Pipeline([("tfidf", tf), ("svd", svd)])

            cat_proc = tmp_root / f"proc_{cat}"
            cat_proc.mkdir(parents=True, exist_ok=True)
            for split_name, df_s in (("train", tr_c), ("val", va_c), ("test", te_c)):
                df_s.to_csv(cat_proc / f"{split_name}.csv", index=False)
                np.save(
                    cat_proc / f"emb_{split_name}.npy",
                    pipe.transform(df_s["text"]).astype(np.float32),
                )

            p_cat = copy.deepcopy(params)
            p_cat["paths"]["processed"] = str(cat_proc)
            p_cat["paths"]["models"] = str(tmp_root / f"models_{cat}")

            x_te = np.load(cat_proc / "emb_test.npy").astype(np.float32)
            xs_te = _build_struct_matrix(te_c, p_cat)
            y_te = te_c["label"].to_numpy(dtype=int)
            ones = np.ones(len(y_te), dtype=np.float32)

            for name in model_names:
                cfg_path = Path(best_dir) / f"{name}.yaml"
                if not cfg_path.exists():
                    cfg_path = Path("configs/model.yaml")
                with open(cfg_path, encoding="utf-8") as f:
                    cfg = yaml.safe_load(f)

                seeds = [loco_seeds[0]] if smoke else list(loco_seeds)
                aucs = []
                for s in seeds:
                    res = train_seed(
                        cfg=cfg,
                        params=p_cat,
                        model_config_path=str(cfg_path),
                        model_name=name,
                        seed=int(s),
                        smoke=smoke,
                        log=None,
                        models_dir=tmp_root / f"models_{cat}",
                        log_mlflow=False,
                    )
                    ckpt = torch.load(res["ckpt_path"], map_location="cpu", weights_only=False)
                    model = build_model(cfg, d_text=int(ckpt["d_text"]), d_struct=int(ckpt["d_struct"]))
                    model.load_state_dict(ckpt["model_state_dict"])
                    model.eval()
                    probs = _predict_ensemble(
                        [(int(s), model, ckpt["stats"])],
                        x_te,
                        xs_te,
                        ones,
                        ones,
                        torch.device("cpu"),
                    )
                    aucs.append(_safe_auc(y_te, probs[0]))

                m, sd = _mean_std(aucs)
                rows.append({
                    "held_out_category": cat,
                    "n_test": int(len(y_te)),
                    "n_seeds": int(len(seeds)),
                    "model": name,
                    "auc_mean": round(m, 4),
                    "auc_std": round(sd, 4),
                })

    return pd.DataFrame(rows)


def _plot_loco(df, out_path):
    """Trace l'AUC leave-one-category-out par modèle et par catégorie tenue à l'écart."""
    cats = sorted(df["held_out_category"].unique().tolist())
    models = sorted(df["model"].unique().tolist())
    x = np.arange(len(cats))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for i, m in enumerate(models):
        sub = df[df["model"] == m].set_index("held_out_category").reindex(cats)
        ax.bar(
            x + i * width - 0.4 + width / 2,
            sub["auc_mean"].to_numpy(),
            width=width,
            yerr=sub["auc_std"].to_numpy(),
            capsize=2,
            label=m,
        )
    ax.set(
        xticks=x,
        xticklabels=cats,
        ylabel="AUC test (catégorie hors distribution)",
        title="Leave-one-category-out (TF-IDF+SVD réajusté sur 3 catégories)",
        ylim=(0.45, 1.02),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def run_robustness(
    params,
    models_root,
    best_dir="configs/best",
    out_dir=None,
    seed=42,
    loco_seeds=(0, 1, 2),
    skip_loco=False,
    smoke=False,
    log=None,
):
    """Exécute la suite complète de tests de robustesse et génère les courbes/CSVs."""
    reports_root = paths(params)["reports"]
    out_dir = Path(out_dir) if out_dir else reports_root / "task5" / "D"
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = paths(params)["processed"]

    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda")
    ensembles = _load_model_ensemble(models_root, DEFAULT_MODELS, device)

    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    x_text_test = np.load(processed_dir / "emb_test.npy").astype(np.float32)
    x_struct_test = _build_struct_matrix(test_df, params)
    train_stats = _compute_stats(_build_struct_matrix(train_df, params))
    y_test = test_df["label"].to_numpy(dtype=int)
    pipe = joblib.load(processed_dir / "text_pipeline.joblib")

    # 1. Modalité absente.
    df_miss = eval_missing_modality(ensembles, x_text_test, x_struct_test, y_test, seed)
    df_miss.to_csv(out_dir / "missing_modality.csv", index=False, encoding="utf-8-sig")
    for mod in ("text", "struct"):
        _plot_curves(
            df_miss[df_miss["modality_dropped"] == mod],
            "missing_rate",
            f"Modalité absente : {mod}",
            f"Fraction de '{mod}' masquée",
            out_dir / f"missing_{mod}.png",
        )

    # 2. Perturbations texte (fautes de frappe + troncature).
    df_txt = eval_text_perturbations(ensembles, test_df["text"].tolist(), pipe, x_struct_test, y_test, seed)
    df_txt.to_csv(out_dir / "text_perturbations.csv", index=False, encoding="utf-8-sig")
    _plot_curves(
        df_txt[df_txt["perturbation"] == "typo"],
        "intensity",
        "Robustesse aux fautes de frappe (ré-encodage TF-IDF+SVD)",
        "Fraction de mots altérés",
        out_dir / "text_typos.png",
    )
    _plot_curves(
        df_txt[df_txt["perturbation"] == "truncation"],
        "intensity",
        "Robustesse à la troncature du CV",
        "Fraction tronquée en fin de texte",
        out_dir / "text_truncation.png",
    )

    # 3. Perturbations structuré (bruit gaussien + valeurs aberrantes).
    df_str = eval_struct_perturbations(ensembles, x_text_test, x_struct_test, train_stats, y_test, seed)
    df_str.to_csv(out_dir / "struct_perturbations.csv", index=False, encoding="utf-8-sig")
    _plot_curves(
        df_str[df_str["perturbation"] == "gaussian_noise"],
        "intensity",
        "Robustesse au bruit gaussien (structuré)",
        "Intensité du bruit (écarts-types)",
        out_dir / "struct_noise.png",
    )
    _plot_curves(
        df_str[df_str["perturbation"] == "outliers"],
        "intensity",
        "Robustesse aux valeurs aberrantes (structuré)",
        "Fraction de candidats perturbés (±5σ)",
        out_dir / "struct_outliers.png",
    )

    # 4. Incohérence inter-modalités.
    df_inc = eval_inconsistency(ensembles, x_text_test, x_struct_test, y_test, seed)
    df_inc.to_csv(out_dir / "inconsistency.csv", index=False, encoding="utf-8-sig")

    # 5. Décalage de distribution (leave-one-category-out).
    loco_summary = []
    if not skip_loco:
        df_loco = eval_loco(params, list(ensembles.keys()), best_dir=best_dir, loco_seeds=loco_seeds, smoke=smoke)
        df_loco.to_csv(out_dir / "loco_results.csv", index=False, encoding="utf-8-sig")
        _plot_loco(df_loco, out_dir / "loco_auc.png")
        loco_summary = df_loco.to_dict(orient="records")

    summary = {
        "seed": int(seed),
        "models": list(ensembles.keys()),
        "inconsistency": df_inc.to_dict(orient="records"),
        "loco": loco_summary,
    }
    with open(out_dir / "robustness_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with mlflow_run(params, run_name="robustness_eval"):
        mlflow.log_params({
            "git_commit": get_git_hash(),
            "dvc_lock_hash": get_dvc_lock_hash(),
            "seed": int(seed),
            "skip_loco": bool(skip_loco),
        })
        mlflow.log_artifacts(str(out_dir), artifact_path="task5_D")

    if log is not None:
        log.info(json.dumps({"out_dir": str(out_dir), "models": list(ensembles.keys()), "loco": not skip_loco}))
    return summary


def main(argv=None):
    """Point d'entrée CLI pour les tests de robustesse."""
    args = parse_args(argv)
    params = load_params()
    log = get_logger("robustness")
    models_root = Path(args.models_dir) if args.models_dir else paths(params).get("models", Path("models"))
    loco_seeds = [int(s.strip()) for s in args.loco_seeds.split(",") if s.strip()]
    return run_robustness(
        params=params,
        models_root=models_root,
        best_dir=args.best_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        loco_seeds=loco_seeds,
        skip_loco=args.skip_loco,
        smoke=args.smoke,
        log=log,
    )


if __name__ == "__main__":
    main()
