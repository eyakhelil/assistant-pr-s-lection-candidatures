"""Robustesse T5-D sur les checkpoints retenus par validation, sans sélection sur test."""
import copy
import json
import re
from pathlib import Path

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
from sklearn.metrics import roc_auc_score

from src.engine import build_model, make_loader, set_determinism
from src.train import train_one
from src.utils import get_logger, load_params

SEED = 20261221
RATES = (0.0, 0.25, 0.5, 1.0)


def fit_text_encoder(p, train_text):
    """Rebuild the same train-only text transform used by src.fusion.embed."""
    if p["embed"]["method"] == "minilm":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(p["embed"]["minilm_model"])
        return lambda texts: model.encode(texts, show_progress_bar=False).astype("float32")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    x_train = vectorizer.fit_transform(train_text)
    svd = TruncatedSVD(min(p["embed"]["dim"], x_train.shape[1] - 1), random_state=p["seed"])
    svd.fit(x_train)
    return lambda texts: svd.transform(vectorizer.transform(texts)).astype("float32")


def typo_texts(texts, fraction, seed):
    rng = np.random.default_rng(seed)
    out = []
    for text in texts:
        words = text.split()
        eligible = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 4]
        count = int(round(fraction * len(eligible)))
        if count:
            for idx in rng.choice(eligible, size=min(count, len(eligible)), replace=False):
                word = words[int(idx)]
                pos = int(rng.integers(1, len(word) - 1))
                chars = list(word)
                chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
                words[int(idx)] = "".join(chars)
        out.append(" ".join(words))
    return out


def truncate_texts(texts, fraction_removed):
    keep = 1.0 - fraction_removed
    out = []
    for text in texts:
        words = text.split()
        n = max(1, int(round(len(words) * keep)))
        out.append(" ".join(words[:n]))
    return out


def predict_arrays(model, text, structured, mask_text, mask_struct, y, batch_size):
    model.eval()
    probs, gates = [], []
    with torch.no_grad():
        for start in range(0, len(y), batch_size):
            end = start + batch_size
            inputs = {"text": torch.as_tensor(text[start:end], dtype=torch.float32),
                      "structured": torch.as_tensor(structured[start:end], dtype=torch.float32)}
            mask = {"text": torch.as_tensor(mask_text[start:end], dtype=torch.float32),
                    "structured": torch.as_tensor(mask_struct[start:end], dtype=torch.float32)}
            result = model(inputs, mask)
            probs.extend(torch.sigmoid(result["logit"]).cpu().numpy().tolist())
            if result["gate"] is not None:
                gates.extend(result["gate"].mean(1).cpu().numpy().tolist())
    return float(roc_auc_score(y, probs)), (float(np.mean(gates)) if gates else None)


def main():
    p = load_params()
    log = get_logger("robustness")
    search_dir = Path("reports/task5_b")
    all_models = tuple(p["train"]["models"])
    required = [search_dir / f"{name}.json" for name in all_models]
    if not all(path.exists() for path in required):
        raise FileNotFoundError("Résultats Optuna absents; terminer la phase B avant la phase D")
    model_yaml = yaml.safe_load(Path("configs/model.yaml").read_text(encoding="utf-8"))
    model_names = ("text_only", "struct_only", "gmu")
    seeds = p["train"]["seeds"]
    out = Path("reports/task5_d")
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    Path("models/task5_d").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(p["mlflow"]["experiment"])

    # Retrain all validation-optimized models so eval_stats & robustness share the same checkpoints.
    fit_summary, checkpoints = {}, {}
    for name in all_models:
        best = json.loads((search_dir / f"{name}.json").read_text(encoding="utf-8"))["best_params"]
        model_spec = model_yaml["models"][name]
        cfg = {k: best[k] for k in ("d", "hidden", "dropout", "freeze_encoders")}
        cfg.update({"modalities": model_spec["modalities"], "fusion": model_spec["fusion"],
                    "modality_dropout": best.get("modality_dropout", model_spec.get("modality_dropout", 0.0)),
                    "aux_loss_weight": best.get("aux_loss_weight", model_spec.get("aux_loss_weight", 0.0))})
        train_cfg = {k: best[k] for k in ("lr_encoder", "lr_fusion", "batch_size")}
        scores, paths = [], []
        for seed in seeds:
            prefix = f"task5_d/robust_{name}"
            scores.append(train_one(name, seed, p, log, cfg_override=cfg, train_override=train_cfg,
                                    save_model=True, checkpoint_prefix=prefix,
                                    run_tags={"phase": "robustness_fit", "robust_candidate": name,
                                              "selection_source": "validation_optuna"}))
            paths.append(f"models/{prefix}_seed{seed}.pt")
        fit_summary[name] = {"mean_best_val_auc": float(np.mean(scores)),
                             "std_best_val_auc": float(np.std(scores, ddof=1)),
                             "per_seed_best_val_auc": scores, "best_params": best}
        checkpoints[name] = paths

    # Use the same train-fitted scaler and the test embeddings already made by the pipeline.
    loader = make_loader("test", p, False)
    ds = loader.dataset
    frame = pd.read_csv("data/processed/test.csv")
    y = frame["label"].to_numpy(dtype=int)
    text_base, struct_base = ds.t.numpy(), ds.s.numpy()
    mask_one = np.ones(len(y), dtype=np.float32)
    mask_zero = np.zeros(len(y), dtype=np.float32)
    train_frame = pd.read_csv("data/processed/train.csv")
    text_encoder = fit_text_encoder(p, train_frame["text"].astype(str).tolist())
    clean_reencoded = text_encoder(frame["text"].astype(str).tolist())
    cached_raw = np.load("data/processed/emb_test.npy")
    embed_consistency = {"max_abs_difference_cached_vs_refit": float(np.max(np.abs(clean_reencoded - cached_raw))),
                         "mean_abs_difference_cached_vs_refit": float(np.mean(np.abs(clean_reencoded - cached_raw))),
                         "fit_split": "train only"}
    sc = ds.t.numpy()
    # Recover the train-only embedding normalization from the dataset's transformed train fit.
    from src.data.dataset import fit_scaler
    scaler = fit_scaler(p)

    def encode_corrupt(texts):
        raw = text_encoder(texts)
        return ((raw - scaler["emb_mean"]) / scaler["emb_std"]).astype(np.float32)

    base_predictions = {}
    fitted_models = {}
    for name in model_names:
        fitted_models[name] = []
        base_predictions[name] = []
        for seed, path in zip(seeds, checkpoints[name]):
            ck = torch.load(path, map_location="cpu", weights_only=False)
            model = build_model(ck["cfg"], ds)
            model.load_state_dict(ck["state"])
            fitted_models[name].append(model)
            base_predictions[name].append(predict_arrays(model, text_base, struct_base, mask_one, mask_one,
                                                         y, p["train"]["batch_size"])[0])

    conditions = {"missing_text": [], "missing_structured": [], "text_typos": [],
                  "text_truncation": [], "structured_outliers": [], "incoherent_pairs": [],
                  "structured_shift": []}
    n = len(y)
    for level_i, rate in enumerate(RATES):
        rng = np.random.default_rng(SEED + level_i)
        count = int(round(rate * n))
        chosen = rng.choice(n, size=count, replace=False) if count else np.array([], dtype=int)
        mt, ms = mask_one.copy(), mask_one.copy()
        mt[chosen] = 0
        conditions["missing_text"].append((rate, text_base, struct_base, mt, ms, None))
        mt, ms = mask_one.copy(), mask_one.copy()
        ms[chosen] = 0
        conditions["missing_structured"].append((rate, text_base, struct_base, mt, ms, None))

        typo_rate = rate * 0.5
        typo = typo_texts(frame["text"].astype(str).tolist(), typo_rate, SEED + 100 + level_i)
        conditions["text_typos"].append((typo_rate, encode_corrupt(typo), struct_base, mask_one, mask_one, None))
        trunc = truncate_texts(frame["text"].astype(str).tolist(), rate * 0.75)
        conditions["text_truncation"].append((rate * 0.75, encode_corrupt(trunc), struct_base, mask_one, mask_one, None))

        changed = struct_base.copy()
        if count:
            sign = np.random.default_rng(SEED + 200 + level_i).choice([-1.0, 1.0], size=(count, 4))
            changed[np.ix_(chosen, [0, 1, 2, 4])] = sign * 6.0
        conditions["structured_outliers"].append((rate, text_base, changed, mask_one, mask_one,
                                                   {"magnitude_standardized": 6.0}))

        changed = struct_base.copy()
        if count:
            donor = np.roll(np.arange(n), max(1, n // 2))
            changed[chosen] = struct_base[donor[chosen]]
        conditions["incoherent_pairs"].append((rate, text_base, changed, mask_one, mask_one,
                                                {"permuted_modality": "structured"}))

        shifted = struct_base.copy()
        shifted[:, [0, 1, 2, 4]] += rate * 2.0
        conditions["structured_shift"].append((rate * 2.0, text_base, shifted, mask_one, mask_one,
                                                {"shift_standard_deviations": rate * 2.0}))

    metrics = {"protocol": {"test_rows": n, "models": model_names, "seeds": seeds,
                            "test_used_for_selection": False,
                            "model_source": "Optuna best validation configurations, refit on train with early stopping on validation",
                            "text_embedding": p["embed"]["method"],
                            "structured_outlier_definition": "replace years, degree, score and skill match with signed 6 train standard deviations",
                            "incoherent_pair_definition": "replace structured vector with a different test row while retaining the original label and text",
                            "distribution_shift_definition": "synthetic positive shift of standardized numeric structured features",
                            "text_embedding_consistency": embed_consistency},
              "refit_validation": fit_summary, "curves": {}}
    for condition, levels in conditions.items():
        metrics["curves"][condition] = {}
        for name in model_names:
            summaries = []
            for intensity, text, structured, mt, ms, extra in levels:
                aucs, gate_vals = [], []
                for model in fitted_models[name]:
                    auc_value, gate_mean = predict_arrays(model, text, structured, mt, ms, y,
                                                          p["train"]["batch_size"])
                    aucs.append(auc_value)
                    if gate_mean is not None:
                        gate_vals.append(gate_mean)
                row = {"intensity": float(intensity), "mean_auc": float(np.mean(aucs)),
                       "std_auc": float(np.std(aucs, ddof=1)), "per_seed_auc": aucs}
                if gate_vals:
                    row["mean_gmu_gate"] = float(np.mean(gate_vals))
                if extra:
                    row.update(extra)
                summaries.append(row)
            metrics["curves"][condition][name] = summaries
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    panels = (("missing_text", "missing_structured"), ("text_typos", "text_truncation"),
              ("structured_outliers", "structured_shift"), ("incoherent_pairs",))
    for panel_i, keys in enumerate(panels):
        fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4.5), squeeze=False)
        for ax, key in zip(axes[0], keys):
            for name in model_names:
                data = metrics["curves"][key][name]
                ax.errorbar([x["intensity"] for x in data], [x["mean_auc"] for x in data],
                            yerr=[x["std_auc"] for x in data], marker="o", capsize=3, label=name)
            ax.set(title=key.replace("_", " "), xlabel="Intensité", ylabel="ROC-AUC test", ylim=(0.45, 1.0))
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plots / f"robustness_{panel_i + 1}.png", dpi=160)
        plt.close(fig)

    lines = ["# Tâche 5 — Phase D : robustesse", "",
             f"Modèles retenus sur validation : {', '.join(model_names)}; test de {n} exemples, "
             f"graines {', '.join(map(str, seeds))}. Aucune sélection sur les résultats du test.", "",
             "Les familles de perturbations couvrent les modalités manquantes, les fautes et troncatures du texte, "
             "les aberrations tabulaires, les paires incohérentes et un décalage synthétique des variables structurées.", "",
             "| Condition | GMU AUC à intensité faible | GMU AUC à intensité forte | Gate moyen aux paires incohérentes |",
             "|---|---:|---:|---:|"]
    for condition, levels in metrics["curves"].items():
        data = levels["gmu"]
        gate = data[-1].get("mean_gmu_gate")
        lines.append(f"| {condition} | {data[0]['mean_auc']:.4f} | {data[-1]['mean_auc']:.4f} | "
                     f"{gate:.4f}" if gate is not None and condition == "incoherent_pairs" else
                     f"| {condition} | {data[0]['mean_auc']:.4f} | {data[-1]['mean_auc']:.4f} | — |")
    lines += ["", "Les corruptions de texte sont appliquées au texte brut puis ré-encodées avec le TF-IDF/SVD ajusté uniquement sur train. "
              "Le shift de distribution est synthétique (décalage numérique standardisé), faute de seconde source réelle.", "",
              "Les valeurs détaillées par intensité et graine sont dans `metrics.json`; les courbes sont dans `plots/`."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Évaluation de robustesse terminée; rapports dans %s", out)


if __name__ == "__main__":
    main()
