"""Sélection multicritère du modèle final (Tâche 5F) et enregistrement dans le registre MLflow."""
import argparse
import json
import time
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.exceptions import MlflowException

from src.data.dataset import _build_struct_matrix, _compute_stats
from src.evaluate import _mean_std, _safe_auc
from src.evaluation.rigorous import DEFAULT_MODELS, expected_calibration_error
from src.models import build_model
from src.tracking import get_author, get_dvc_lock_hash, get_git_hash
from src.utils import get_logger, load_params, paths

# Critères et poids définis AVANT le calcul (sélection strictement sur validation + contraintes système).
# Le split test est affiché à titre informatif uniquement et n'entre jamais dans le score de sélection.
SELECTION_CRITERIA = {
    "val_auc_mean": {"weight": 0.45, "direction": "maximize", "desc": "AUC moyenne sur validation"},
    "val_robustness": {
        "weight": 0.25,
        "direction": "maximize",
        "desc": "AUC val moyenne sous absence texte/structuré 100 % et bruit structuré σ=1",
    },
    "val_ece": {"weight": 0.15, "direction": "minimize", "desc": "ECE sur validation"},
    "latency_p95_ms": {
        "weight": 0.10,
        "direction": "minimize",
        "desc": "Latence CPU p95 (batch=1, TF-IDF+SVD inclus si texte utilisé)",
    },
    "size_mb": {"weight": 0.05, "direction": "minimize", "desc": "Taille du checkpoint (.pt) en Mo"},
}


def parse_args(argv=None):
    """Analyse les arguments CLI de la sélection de modèle."""
    parser = argparse.ArgumentParser(description="Sélection du modèle et MLflow Model Registry (projet6)")
    parser.add_argument("--models-dir", default=None, help="Répertoire des checkpoints optimisés")
    parser.add_argument("--best-dir", default="configs/best", help="Répertoire des configs optimisées")
    parser.add_argument("--out-dir", default=None, help="Dossier de sortie (défaut: reports/task5/F)")
    parser.add_argument("--n-repeats", type=int, default=500, help="Nombre de répétitions pour la latence CPU")
    parser.add_argument("--seed", type=int, default=42, help="Graine fixe pour la robustesse validation")
    parser.add_argument(
        "--registry-name",
        default="projet6-preselection",
        help="Nom du modèle dans le registre MLflow",
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="N'enregistre pas dans le registre MLflow (utile pour les tests)",
    )
    return parser.parse_args(argv)


def _load_ensemble(models_root, model_name):
    """Charge tous les checkpoints CPU d'un modèle donné."""
    sub = Path(models_root) / model_name
    ckpts = sorted(sub.glob("seed_*.pt"), key=lambda x: int(x.stem.split("_")[1]))
    if not ckpts:
        raise FileNotFoundError(f"Aucun checkpoint trouvé dans {sub}")
    items = []
    for p in ckpts:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ckpt["model_cfg"]
        model = build_model(cfg, d_text=int(ckpt["d_text"]), d_struct=int(ckpt["d_struct"]))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        items.append((p, ckpt, model))
    return items


@torch.no_grad()
def _predict_probs(items, x_text, x_struct_raw, mask_text, mask_struct):
    """Retourne les probabilités (n_seeds, N) sur CPU."""
    t_text = torch.from_numpy(x_text.astype(np.float32))
    t_mt = torch.from_numpy(mask_text.astype(np.float32))
    t_ms = torch.from_numpy(mask_struct.astype(np.float32))
    clean_s = np.nan_to_num(x_struct_raw, nan=0.0).astype(np.float32)

    probs = []
    for _, ckpt, model in items:
        mean, std = np.asarray(ckpt["stats"][0], dtype=np.float32), np.asarray(ckpt["stats"][1], dtype=np.float32)
        s_std = (clean_s - mean) / std
        s_std = np.where(mask_struct[:, None] == 0.0, 0.0, s_std).astype(np.float32)
        out = model({"text": t_text, "struct": torch.from_numpy(s_std)}, {"text": t_mt, "struct": t_ms})
        probs.append(torch.sigmoid(out["logit"]).numpy())
    return np.stack(probs, axis=0)


def _eval_split_robustness(items, x_text, x_struct_raw, train_stats, y_true, seed):
    """Calcule la robustesse synthétique moyenne (absence texte 100%, absence struct 100%, bruit σ=1)."""
    n = len(y_true)
    ones = np.ones(n, dtype=np.float32)
    zeros = np.zeros(n, dtype=np.float32)

    p_no_text = _predict_probs(items, np.zeros_like(x_text), x_struct_raw, zeros, ones)
    p_no_struct = _predict_probs(items, x_text, np.zeros_like(x_struct_raw), ones, zeros)

    rng = np.random.default_rng(int(seed))
    mean, std = train_stats
    noise = rng.standard_normal(x_struct_raw.shape).astype(np.float32) * std
    p_noise = _predict_probs(items, x_text, np.nan_to_num(x_struct_raw, nan=0.0) + noise, ones, ones)

    aucs_nt = [_safe_auc(y_true, p) for p in p_no_text]
    aucs_ns = [_safe_auc(y_true, p) for p in p_no_struct]
    aucs_bn = [_safe_auc(y_true, p) for p in p_noise]
    return float(np.mean([np.mean(aucs_nt), np.mean(aucs_ns), np.mean(aucs_bn)]))


@torch.no_grad()
def _measure_cpu_latency(model, ckpt, sample_text, sample_struct_raw, pipe, n_repeats=500):
    """Mesure la latence CPU p50/p95 (batch=1, n_repeats répétitions, TF-IDF+SVD inclus si texte)."""
    uses_text = "text" in ckpt["model_cfg"].get("modalities", [])
    mean = np.asarray(ckpt["stats"][0], dtype=np.float32)
    std = np.asarray(ckpt["stats"][1], dtype=np.float32)
    clean_s = np.nan_to_num(sample_struct_raw, nan=0.0).astype(np.float32)
    one_mask = torch.ones(1, dtype=torch.float32)
    dummy_text = torch.zeros(1, int(ckpt["d_text"]), dtype=torch.float32)

    def _step():
        if uses_text:
            xt = torch.from_numpy(pipe.transform([sample_text]).astype(np.float32))
        else:
            xt = dummy_text
        s_std = torch.from_numpy(((clean_s - mean) / std).astype(np.float32))
        model({"text": xt, "struct": s_std}, {"text": one_mask, "struct": one_mask})

    # Échauffement avant la mesure.
    for _ in range(20):
        _step()

    times_ms = np.empty(n_repeats, dtype=np.float64)
    for i in range(n_repeats):
        t0 = time.perf_counter()
        _step()
        times_ms[i] = (time.perf_counter() - t0) * 1000.0
    return float(np.percentile(times_ms, 50)), float(np.percentile(times_ms, 95))


def _normalize_column(values, direction):
    """Normalise une colonne en [0, 1] (1 = meilleur)."""
    arr = np.asarray(values, dtype=np.float64)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if abs(hi - lo) < 1e-12:
        return np.ones_like(arr)
    norm = (arr - lo) / (hi - lo)
    return norm if direction == "maximize" else (1.0 - norm)


def _register_in_mlflow(params, model_name, best_ckpt_path, best_cfg_path, row_metrics, registry_name):
    """Enregistre le modèle retenu dans le registre MLflow (repli vers sqlite:///mlflow.db si refusé)."""
    exp_name = params["mlflow"]["experiment"]
    candidate_uris = [params["mlflow"]["tracking_uri"], "sqlite:///mlflow.db"]
    ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_cfg"], d_text=int(ckpt["d_text"]), d_struct=int(ckpt["d_struct"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    last_err = None
    for uri in candidate_uris:
        try:
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(exp_name)
            with mlflow.start_run(run_name=f"register_{model_name}") as run:
                mlflow.log_params({
                    "selected_model": model_name,
                    "git_commit": get_git_hash(),
                    "dvc_lock_hash": get_dvc_lock_hash(),
                    "best_checkpoint": str(best_ckpt_path),
                    "criteria_weights": json.dumps(
                        {k: v["weight"] for k, v in SELECTION_CRITERIA.items()}
                    ),
                })
                mlflow.set_tags({"stage": "production_candidate", "author": get_author()})
                mlflow.log_metrics({
                    "val_auc": float(row_metrics["val_auc_mean"]),
                    "test_auc": float(row_metrics["test_auc_mean"]),
                    "val_robustness": float(row_metrics["val_robustness"]),
                    "val_ece": float(row_metrics["val_ece"]),
                    "latency_p50_ms": float(row_metrics["latency_p50_ms"]),
                    "latency_p95_ms": float(row_metrics["latency_p95_ms"]),
                    "size_mb": float(row_metrics["size_mb"]),
                    "n_params": int(row_metrics["n_params"]),
                })
                if best_cfg_path and Path(best_cfg_path).exists():
                    mlflow.log_artifact(str(best_cfg_path))
                mlflow.log_artifact(str(best_ckpt_path))
                mlflow.pytorch.log_model(model, artifact_path="model")
                model_uri = f"runs:/{run.info.run_id}/model"
                mv = mlflow.register_model(model_uri=model_uri, name=registry_name)
                return {
                    "registered": True,
                    "tracking_uri": uri,
                    "run_id": run.info.run_id,
                    "registry_name": registry_name,
                    "version": str(mv.version),
                }
        except (MlflowException, Exception) as exc:
            last_err = str(exc)
            continue

    return {"registered": False, "error": last_err}


def run_selection(
    params,
    models_root,
    best_dir="configs/best",
    out_dir=None,
    n_repeats=500,
    seed=42,
    registry_name="projet6-preselection",
    register=True,
    log=None,
):
    """Évalue les 5 modèles selon les critères prédéfinis, sélectionne sur val et enregistre."""
    reports_root = paths(params)["reports"]
    out_dir = Path(out_dir) if out_dir else reports_root / "task5" / "F"
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = paths(params)["processed"]

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    x_text_val = np.load(processed_dir / "emb_val.npy").astype(np.float32)
    x_text_test = np.load(processed_dir / "emb_test.npy").astype(np.float32)
    x_struct_val = _build_struct_matrix(val_df, params)
    x_struct_test = _build_struct_matrix(test_df, params)
    train_stats = _compute_stats(_build_struct_matrix(train_df, params))
    y_val = val_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)
    pipe = joblib.load(processed_dir / "text_pipeline.joblib")
    sample_text = str(val_df["text"].iloc[0])
    sample_struct = x_struct_val[0:1]

    rows = []
    best_ckpts = {}
    for name in DEFAULT_MODELS:
        items = _load_ensemble(models_root, name)
        ones_v = np.ones(len(y_val), dtype=np.float32)
        ones_t = np.ones(len(y_test), dtype=np.float32)

        p_val = _predict_probs(items, x_text_val, x_struct_val, ones_v, ones_v)
        p_test = _predict_probs(items, x_text_test, x_struct_test, ones_t, ones_t)

        val_aucs = [_safe_auc(y_val, p) for p in p_val]
        test_aucs = [_safe_auc(y_test, p) for p in p_test]
        va_m, va_s = _mean_std(val_aucs)
        te_m, te_s = _mean_std(test_aucs)
        val_ece, _, _, _ = expected_calibration_error(y_val, np.mean(p_val, axis=0), n_bins=10)
        val_rob = _eval_split_robustness(items, x_text_val, x_struct_val, train_stats, y_val, seed)

        # Meilleur checkpoint (sur validation) pour la latence et le registre MLflow.
        best_path, best_ckpt, best_model = max(items, key=lambda x: float(x[1].get("best_val_auc", 0.0)))
        best_ckpts[name] = best_path
        p50, p95 = _measure_cpu_latency(best_model, best_ckpt, sample_text, sample_struct, pipe, n_repeats)
        size_mb = float(best_path.stat().st_size / (1024**2))
        n_params = int(best_ckpt["n_params"])

        rows.append({
            "model": name,
            "val_auc_mean": va_m,
            "val_auc_std": va_s,
            "test_auc_mean": te_m,
            "test_auc_std": te_s,
            "val_robustness": val_rob,
            "val_ece": val_ece,
            "latency_p50_ms": p50,
            "latency_p95_ms": p95,
            "size_mb": size_mb,
            "n_params": n_params,
        })

    df = pd.DataFrame(rows)
    total_score = np.zeros(len(df), dtype=np.float64)
    for col, spec in SELECTION_CRITERIA.items():
        norm = _normalize_column(df[col].to_numpy(), spec["direction"])
        total_score += float(spec["weight"]) * norm
    df["selection_score_val"] = total_score
    df = df.sort_values("selection_score_val", ascending=False).reset_index(drop=True)

    selected_row = df.iloc[0].to_dict()
    selected_name = str(selected_row["model"])
    selected_cfg_path = Path(best_dir) / f"{selected_name}.yaml"

    reg_info = {"registered": False, "skipped": True}
    if register:
        reg_info = _register_in_mlflow(
            params=params,
            model_name=selected_name,
            best_ckpt_path=best_ckpts[selected_name],
            best_cfg_path=selected_cfg_path,
            row_metrics=selected_row,
            registry_name=registry_name,
        )

    # Export CSV, Markdown et JSON.
    display_rows = []
    for _, r in df.iterrows():
        display_rows.append({
            "Modèle": r["model"],
            "AUC val": f"{r['val_auc_mean']:.4f} ± {r['val_auc_std']:.4f}",
            "AUC test": f"{r['test_auc_mean']:.4f} ± {r['test_auc_std']:.4f}",
            "Robustesse val": f"{r['val_robustness']:.4f}",
            "ECE val": f"{r['val_ece']:.4f}",
            "Latence p50 (ms)": f"{r['latency_p50_ms']:.3f}",
            "Latence p95 (ms)": f"{r['latency_p95_ms']:.3f}",
            "Taille (Mo)": f"{r['size_mb']:.3f}",
            "Nb paramètres": int(r["n_params"]),
            "Score sélection (val)": f"{r['selection_score_val']:.4f}",
        })
    pd.DataFrame(display_rows).to_csv(out_dir / "model_selection.csv", index=False, encoding="utf-8-sig")

    md_lines = [
        "# Sélection finale du modèle (critères fixés avant calcul)",
        "",
        "| Critère | Poids | Sens |",
        "|---|---:|---|",
    ]
    for k, v in SELECTION_CRITERIA.items():
        md_lines.append(f"| `{k}` | {v['weight']:.2f} | {v['direction']} |")
    md_lines.extend([
        "",
        "| Modèle | AUC val | AUC test | Robustesse val | ECE val | p50 (ms) | p95 (ms) | Taille (Mo) | Paramètres | Score |",
        "|---|---|---|---|---|---|---|---|---:|---:|",
    ])
    for d_r in display_rows:
        md_lines.append(
            f"| {d_r['Modèle']} | {d_r['AUC val']} | {d_r['AUC test']} | {d_r['Robustesse val']} | "
            f"{d_r['ECE val']} | {d_r['Latence p50 (ms)']} | {d_r['Latence p95 (ms)']} | "
            f"{d_r['Taille (Mo)']} | {d_r['Nb paramètres']} | {d_r['Score sélection (val)']} |"
        )
    md_lines.extend(["", f"**Modèle retenu (sur validation)** : `{selected_name}`", ""])
    (out_dir / "model_selection.md").write_text("\n".join(md_lines), encoding="utf-8")

    summary = {
        "criteria": SELECTION_CRITERIA,
        "selected_model": selected_name,
        "selected_config": str(selected_cfg_path),
        "selected_checkpoint": str(best_ckpts[selected_name]),
        "n_latency_repeats": int(n_repeats),
        "registry": reg_info,
        "models": df.to_dict(orient="records"),
    }
    with open(out_dir / "selection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if log is not None:
        log.info(json.dumps({"selected_model": selected_name, "registry": reg_info}, ensure_ascii=False))
    return summary


def main(argv=None):
    """Point d'entrée CLI pour la sélection finale du modèle."""
    args = parse_args(argv)
    params = load_params()
    log = get_logger("select_model")
    models_root = Path(args.models_dir) if args.models_dir else paths(params).get("models", Path("models"))
    return run_selection(
        params=params,
        models_root=models_root,
        best_dir=args.best_dir,
        out_dir=args.out_dir,
        n_repeats=args.n_repeats,
        seed=args.seed,
        registry_name=args.registry_name,
        register=not args.no_register,
        log=log,
    )


if __name__ == "__main__":
    main()
