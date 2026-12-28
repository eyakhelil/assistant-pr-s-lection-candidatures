"""T5-E: explanations and multimodal interaction diagnostics for the selected GMU."""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.engine import build_model, make_loader
from src.utils import load_params


def forward_logits(model, t, s):
    model.eval()
    outs = []
    with torch.no_grad():
        for start in range(0, len(t), 128):
            end = start + 128
            inputs = {"text": torch.as_tensor(t[start:end], dtype=torch.float32),
                      "structured": torch.as_tensor(s[start:end], dtype=torch.float32)}
            mask = {k: torch.ones(len(inputs[k]), dtype=torch.float32) for k in inputs}
            outs.append(model(inputs, mask)["logit"].cpu().numpy())
    return np.concatenate(outs)


def exact_shap_struct(model, t, s, background=None):
    """Exact five-feature Shapley values, conditional on each row's text embedding."""
    n, d = s.shape
    baseline = np.zeros(d, dtype=np.float32) if background is None else background.astype(np.float32)
    subsets = [tuple(i for i in range(d) if mask & (1 << i)) for mask in range(1 << d)]
    values = np.empty((n, 1 << d), dtype=np.float32)
    for i in range(n):
        batch = np.repeat(baseline[None, :], len(subsets), axis=0)
        for j, selected in enumerate(subsets):
            if selected:
                batch[j, list(selected)] = s[i, list(selected)]
        values[i] = forward_logits(model, np.repeat(t[i:i+1], len(subsets), axis=0), batch)
    phi = np.zeros((n, d), dtype=np.float32)
    import math
    for feature in range(d):
        for mask, selected in enumerate(subsets):
            if feature in selected:
                continue
            k = len(selected)
            weight = math.factorial(k) * math.factorial(d-k-1) / math.factorial(d)
            expanded = mask | (1 << feature)
            phi[:, feature] += weight * (values[:, expanded] - values[:, mask])
    return phi


def integrated_gradients(model, t, s, steps=32):
    """IG on the text embedding (64-dimensional TF-IDF/SVD), using zero (train mean) baseline."""
    model.eval()
    attrs = []
    for start in range(0, len(t), 24):
        tt = torch.as_tensor(t[start:start+24], dtype=torch.float32)
        ss = torch.as_tensor(s[start:start+24], dtype=torch.float32)
        baseline = torch.zeros_like(tt)
        grad_sum = torch.zeros_like(tt)
        for alpha in torch.linspace(0, 1, steps):
            x = (baseline + alpha * (tt-baseline)).detach().requires_grad_(True)
            out = model({"text": x, "structured": ss},
                        {"text": torch.ones(len(x)), "structured": torch.ones(len(x))})["logit"]
            grad_sum += torch.autograd.grad(out.sum(), x)[0]
        attrs.append(((tt-baseline) * grad_sum / steps).detach().numpy())
    return np.concatenate(attrs)


def main():
    p = load_params()
    out = Path("reports/task5_e")
    out.mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(exist_ok=True)
    loader = make_loader("test", p, False)
    ds = loader.dataset
    frame = pd.read_csv("data/processed/test.csv")
    t, s, y = ds.t.numpy(), ds.s.numpy(), ds.y.numpy().astype(int)
    ckpt = torch.load("models/task5_d/robust_gmu_seed0.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt["cfg"], ds)
    model.load_state_dict(ckpt["state"])
    model.eval()
    base_logit = forward_logits(model, t, s)
    base_auc = float(roc_auc_score(y, base_logit))

    # Two-player Shapley over text and structured modalities; empty coalition is learned absence.
    def coalition(mt, ms):
        with torch.no_grad():
            ti, si = torch.as_tensor(t, dtype=torch.float32), torch.as_tensor(s, dtype=torch.float32)
            mask = {"text": torch.full((len(y),), mt), "structured": torch.full((len(y),), ms)}
            return model({"text": ti, "structured": si}, mask)["logit"].numpy()
    v00, v10, v01, v11 = coalition(0, 0), coalition(1, 0), coalition(0, 1), coalition(1, 1)
    shap_text = 0.5 * ((v10-v00) + (v11-v01))
    shap_struct_mod = 0.5 * ((v01-v00) + (v11-v10))

    # EMAP: row/column/grand means of the sampled cross-pair logit matrix.
    rng = np.random.default_rng(20261221)
    emap_idx = np.sort(rng.choice(len(y), size=min(60, len(y)), replace=False))
    cross = np.empty((len(emap_idx), len(emap_idx)), dtype=np.float32)
    for i, ti in enumerate(emap_idx):
        cross[i] = forward_logits(model, np.repeat(t[ti:ti+1], len(emap_idx), axis=0), s[emap_idx])
    additive = cross.mean(1)[:, None] + cross.mean(0)[None, :] - cross.mean()
    full_auc = float(roc_auc_score(y[emap_idx], np.diag(cross)))
    emap_auc = float(roc_auc_score(y[emap_idx], np.diag(additive)))

    ig = integrated_gradients(model, t, s)
    phi = exact_shap_struct(model, t, s)
    struct_cols = ["years_experience", "degree_idx", "test_score", "has_test", "skill_match"]
    np.savez_compressed(out / "attributions.npz", modality_text=shap_text,
                        modality_structured=shap_struct_mod, ig_text_components=ig,
                        shap_structured=phi, structured_feature_names=np.asarray(struct_cols),
                        text_ig_component_mean_abs=np.mean(np.abs(ig), axis=0))

    # Deletion, random deletion (baseline), and insertion curves over ranked representation coordinates.
    perturbation_curves = {}
    rng_del = np.random.default_rng(20261221)
    for label, data, attribution in (("text", t, ig), ("structured", s, phi)):
        order = np.argsort(-np.mean(np.abs(attribution), axis=0))
        rand_orders = [rng_del.permutation(data.shape[1]) for _ in range(5)]
        deletion_curve, random_deletion_curve, insertion_curve = [], [], []
        for fraction in (0, .25, .5, .75, 1):
            k = int(round(fraction * data.shape[1]))
            changed = data.copy()
            inserted = np.zeros_like(data)
            if k:
                changed[:, order[:k]] = 0
                inserted[:, order[:k]] = data[:, order[:k]]
            del_logits = forward_logits(model, changed, s) if label == "text" else forward_logits(model, t, changed)
            ins_logits = forward_logits(model, inserted, s) if label == "text" else forward_logits(model, t, inserted)
            rand_aucs = []
            for r_order in rand_orders:
                r_changed = data.copy()
                if k:
                    r_changed[:, r_order[:k]] = 0
                r_logits = forward_logits(model, r_changed, s) if label == "text" else forward_logits(model, t, r_changed)
                rand_aucs.append(float(roc_auc_score(y, r_logits)))
            deletion_curve.append({"fraction_features_perturbed": fraction,
                                   "auc": float(roc_auc_score(y, del_logits))})
            random_deletion_curve.append({"fraction_features_perturbed": fraction,
                                          "auc": float(np.mean(rand_aucs)),
                                          "std_auc": float(np.std(rand_aucs, ddof=1))})
            insertion_curve.append({"fraction_features_restored": fraction,
                                    "auc": float(roc_auc_score(y, ins_logits))})
        perturbation_curves[label] = {"deletion": deletion_curve,
                                      "random_deletion": random_deletion_curve,
                                      "insertion": insertion_curve}

    # Weight randomization sanity check: reset classifier head, recompute text IG correlation.
    original_ig = ig[:min(64, len(ig))].reshape(-1)
    randomized = build_model(ckpt["cfg"], ds)
    randomized.load_state_dict(ckpt["state"])
    torch.manual_seed(8102)
    for module in randomized.head.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    rand_ig = integrated_gradients(randomized, t[:min(64, len(t))], s[:min(64, len(s))]).reshape(-1)
    rank_corr = float(pd.Series(original_ig).corr(pd.Series(rand_ig), method="spearman"))

    probs = 1 / (1 + np.exp(-base_logit))
    pred = probs >= .5
    correct = np.flatnonzero(pred == y)
    incorrect = np.flatnonzero(pred != y)
    gallery = []
    for label, indices in (("correct", correct[:5]), ("incorrect", incorrect[:10])):
        for i in indices:
            gallery.append({"index": int(i), "status": label, "label": int(y[i]),
                            "probability": float(probs[i]), "text": str(frame.iloc[i]["text"])[:500],
                            "modality_shap_text": float(shap_text[i]),
                            "modality_shap_structured": float(shap_struct_mod[i]),
                            "top_structured_feature": struct_cols[int(np.argmax(np.abs(phi[i])))],
                            "top_text_component": int(np.argmax(np.abs(ig[i])))})
    (out / "gallery.json").write_text(json.dumps(gallery, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {"protocol": {"model": "gmu", "seed": 0, "test_rows": len(y),
                 "test_used_for_selection": False,
                 "text_representation": f"{int(p['embed']['dim'])}-dimensional TF-IDF/SVD embedding; IG is component-level, not token-level",
                 "structured_shap": "exact Shapley over five standardized features, zero/train-mean baseline",
                 "emap_sample_size": len(emap_idx)},
               "test_auc_seed0": base_auc,
               "modality_shapley_mean_abs_logit": {"text": float(np.mean(np.abs(shap_text))),
                    "structured": float(np.mean(np.abs(shap_struct_mod)))},
               "emap": {"full_auc_sample": full_auc, "additive_projection_auc": emap_auc,
                        "additive_logit_rmse": float(np.sqrt(np.mean((np.diag(cross)-np.diag(additive))**2)))},
               "mean_abs_integrated_gradients_per_component": np.mean(np.abs(ig), axis=0).tolist(),
               "mean_abs_shap_per_structured_feature": dict(zip(struct_cols, np.mean(np.abs(phi), axis=0).tolist())),
               "deletion_insertion_curves": perturbation_curves,
               "randomization_sanity": {"head_reset_ig_spearman": rank_corr},
               "gallery_counts": {"correct": int(len(correct)), "incorrect": int(len(incorrect))}}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(["texte", "structuré"], [summary["modality_shapley_mean_abs_logit"]["text"],
                 summary["modality_shapley_mean_abs_logit"]["structured"]])
    axes[0].set_title("Attribution moyenne par modalité (|logit|)")
    axes[1].barh(struct_cols, [summary["mean_abs_shap_per_structured_feature"][c] for c in struct_cols])
    axes[1].set_title("SHAP tabulaire moyen absolu")
    fig.tight_layout()
    fig.savefig(out / "plots" / "attributions.png", dpi=160)
    plt.close(fig)
    print(f"Explications terminées; rapports dans {out}")


if __name__ == "__main__":
    main()
