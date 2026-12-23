"""Étude d'ablation (Tâche 5C) autour de la meilleure fusion sélectionnée sur la validation."""
import argparse
import copy
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml

from src.data.dataset import get_dataloaders
from src.evaluate import _mean_std, _predict_test, _safe_auc
from src.evaluation.rigorous import holm_correction, wilcoxon_auc_test
from src.models import build_model
from src.tracking import get_dvc_lock_hash, get_git_hash, mlflow_run
from src.train import train_seed
from src.utils import get_logger, load_params, paths

FUSION_CANDIDATES = ("fusion_concat", "fusion_late", "fusion_gmu")
FROZEN_NOTE = "encodeurs figés vs affinés : non applicable (TF-IDF+SVD)"


def parse_args(argv=None):
    """Analyse les arguments CLI de l'étude d'ablation."""
    parser = argparse.ArgumentParser(description="Étude d'ablation multi-graines (projet6)")
    parser.add_argument("--models-dir", default=None, help="Répertoire des modèles entraînés")
    parser.add_argument("--best-dir", default="configs/best", help="Répertoire des configs optimisées")
    parser.add_argument("--ablation-dir", default="ablation_ckpts", help="Checkpoints d'ablation")
    parser.add_argument("--out-dir", default=None, help="Dossier de sortie (défaut: reports/task5/C)")
    parser.add_argument("--smoke", action="store_true", help="Mode fumée (1 époque, 1 graine)")
    return parser.parse_args(argv)


def select_best_fusion_from_val(models_root, candidates=FUSION_CANDIDATES):
    """Sélectionne la meilleure fusion uniquement sur l'AUC de validation (jamais sur test)."""
    scores = {}
    for name in candidates:
        sub = Path(models_root) / name
        if not sub.exists():
            continue
        ckpts = sorted(sub.glob("seed_*.pt"))
        if not ckpts:
            continue
        val_aucs = [
            float(torch.load(p, map_location="cpu", weights_only=False)["best_val_auc"])
            for p in ckpts
        ]
        scores[name] = float(np.mean(val_aucs))
    if not scores:
        raise FileNotFoundError(f"Aucune fusion trouvée dans {models_root}")
    return max(scores, key=scores.get), scores


def build_ablation_specs(base_name, base_cfg, base_params):
    """Construit la liste ordonnée des configurations d'ablation (un seul changement à la fois)."""
    alt_fusion_name = "gmu" if base_cfg["fusion"]["name"] == "late" else "late"
    alt_fusion_label = "fusion -> GMU" if alt_fusion_name == "gmu" else "fusion -> tardive"

    specs = [
        ("complet", f"complet ({base_name})", copy.deepcopy(base_cfg), copy.deepcopy(base_params)),
    ]

    def _add(slug, label, cfg_mod=None, param_mod=None):
        c = copy.deepcopy(base_cfg)
        p = copy.deepcopy(base_params)
        if cfg_mod is not None:
            cfg_mod(c)
        if param_mod is not None:
            param_mod(p)
        specs.append((slug, label, c, p))

    _add("no_text", "sans texte", cfg_mod=lambda c: c.__setitem__("modalities", ["struct"]))
    _add("no_struct", "sans structuré", cfg_mod=lambda c: c.__setitem__("modalities", ["text"]))

    if base_cfg["fusion"]["name"] != "concat":
        _add(
            "fusion_concat",
            "fusion -> concat",
            cfg_mod=lambda c: c["fusion"].__setitem__("name", "concat"),
        )
    _add(
        f"fusion_{alt_fusion_name}",
        alt_fusion_label,
        cfg_mod=lambda c: c["fusion"].__setitem__("name", alt_fusion_name),
    )
    _add(
        "modality_dropout_0",
        "modality_dropout=0",
        cfg_mod=lambda c: c.__setitem__("modality_dropout", 0.0),
    )
    _add(
        "aux_loss_weight_0",
        "aux_loss_weight=0",
        cfg_mod=lambda c: c.__setitem__("aux_loss_weight", 0.0),
    )
    _add(
        "no_augment",
        "sans augmentation",
        param_mod=lambda p: p.__setitem__(
            "augment", {"years_noise_std": 0.0, "test_noise_std": 0.0, "text_dropout": 0.0}
        ),
    )
    _add(
        "no_skill_match",
        "sans skill_match",
        param_mod=lambda p: p["structured"].__setitem__("drop_cols", ["skill_match"]),
    )
    return specs


def _eval_ckpt_on_test(ckpt_path, eval_params, device):
    """Évalue un checkpoint sur le split test une seule fois et retourne l'AUC."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["model_cfg"]
    seed = int(ckpt["seed"])
    test_loader = get_dataloaders(
        eval_params,
        batch_size=int(cfg["train"]["batch_size"]),
        seed=seed,
        splits=("test",),
        stats=ckpt.get("stats"),
    )["test"]
    model = build_model(cfg, d_text=int(ckpt["d_text"]), d_struct=int(ckpt["d_struct"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    y_true, y_prob = _predict_test(model, test_loader, device)
    return _safe_auc(y_true, y_prob)


def run_ablation_study(
    params,
    models_root,
    best_dir="configs/best",
    ablation_dir="ablation_ckpts",
    out_dir=None,
    smoke=False,
    log=None,
):
    """Exécute toutes les ablations sur 10 graines, produit CSV/Markdown et logge MLflow."""
    reports_root = paths(params)["reports"]
    out_dir = Path(out_dir) if out_dir else reports_root / "task5" / "C"
    out_dir.mkdir(parents=True, exist_ok=True)
    ablation_root = Path(ablation_dir)
    ablation_root.mkdir(parents=True, exist_ok=True)

    base_name, val_scores = select_best_fusion_from_val(models_root)
    base_cfg_path = Path(best_dir) / f"{base_name}.yaml"
    with open(base_cfg_path, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    specs = build_ablation_specs(base_name, base_cfg, params)
    device = torch.device("cpu" if smoke or not torch.cuda.is_available() else "cuda")

    rows = []
    details = {}
    base_aucs = None
    base_mean = None

    with mlflow_run(params, run_name="ablation_study"):
        mlflow.log_params({
            "base_fusion_val": base_name,
            "git_commit": get_git_hash(),
            "dvc_lock_hash": get_dvc_lock_hash(),
            "frozen_vs_finetuned": FROZEN_NOTE,
            "smoke": smoke,
        })

        for slug, label, cfg, p_variant in specs:
            seeds = [int(s) for s in cfg["train"]["seeds"]]
            if smoke:
                seeds = seeds[:1]

            aucs = []
            for seed in seeds:
                # Réutilise le checkpoint de la base déjà entraîné si disponible hors mode smoke.
                existing_ckpt = Path(models_root) / base_name / f"seed_{seed}.pt"
                if slug == "complet" and not smoke and existing_ckpt.exists():
                    ckpt_path = existing_ckpt
                else:
                    res = train_seed(
                        cfg=cfg,
                        params=p_variant,
                        model_config_path=str(base_cfg_path),
                        model_name=f"ablation_{slug}",
                        seed=seed,
                        smoke=smoke,
                        log=None,
                        models_dir=ablation_root,
                        log_mlflow=False,
                    )
                    ckpt_path = Path(res["ckpt_path"])
                aucs.append(_eval_ckpt_on_test(ckpt_path, p_variant, device))

            auc_m, auc_s = _mean_std(aucs)
            if base_aucs is None:
                base_aucs = aucs
                base_mean = auc_m
                delta_str = "0.0000"
                p_val = None
                p_str = "-"
            else:
                delta = auc_m - base_mean
                delta_str = f"{delta:+.4f}"
                wx = wilcoxon_auc_test(aucs, base_aucs)
                p_val = float(wx["p_value"])
                p_str = f"{p_val:.5f}"

            rows.append({
                "configuration": label,
                "AUC moy ± é.-t.": f"{auc_m:.3f} ± {auc_s:.3f}",
                "écart vs complet": delta_str,
                "p-value Wilcoxon": p_str,
                "p-value Holm": "-",
            })
            details[slug] = {
                "label": label,
                "auc_mean": round(auc_m, 4),
                "auc_std": round(auc_s, 4),
                "delta_vs_base": round(float(auc_m - base_mean), 4),
                "wilcoxon_p": p_val,
                "wilcoxon_p_holm": None,
                "per_seed_auc": [round(float(x), 4) for x in aucs],
            }

            with mlflow_run(params, run_name=f"ablation_{slug}", nested=True):
                mlflow.log_params({"ablation_config": label, "base_fusion": base_name})
                mlflow.log_metrics({
                    "test_auc_mean": auc_m,
                    "test_auc_std": auc_s,
                    "delta_vs_complet": auc_m - base_mean,
                })
                if p_val is not None:
                    mlflow.log_metric("wilcoxon_p", p_val)

            if log is not None:
                log.info(
                    json.dumps({
                        "ablation": label,
                        "auc": f"{auc_m:.3f} ± {auc_s:.3f}",
                        "delta": delta_str,
                        "wilcoxon_p": p_str,
                    })
                )

        # Correction de Holm sur toutes les comparaisons vs la configuration complète.
        comp_slugs = [slug for slug in details if details[slug]["wilcoxon_p"] is not None]
        raw_ps = [details[slug]["wilcoxon_p"] for slug in comp_slugs]
        adj_ps = holm_correction(raw_ps)
        for slug, adj_p in zip(comp_slugs, adj_ps):
            details[slug]["wilcoxon_p_holm"] = adj_p
        for row_idx, slug in enumerate(details.keys()):
            hp = details[slug]["wilcoxon_p_holm"]
            if hp is not None:
                rows[row_idx]["p-value Holm"] = f"{hp:.5f}"

        df = pd.DataFrame(rows)
        csv_path = out_dir / "ablation_table.csv"
        md_path = out_dir / "ablation_table.md"
        json_path = out_dir / "ablation_summary.json"

        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        md_lines = [
            f"# Étude d'ablation — Base : `{base_name}` (sélectionnée sur validation)",
            "",
            "| configuration | AUC moy ± é.-t. | écart vs complet | p-value Wilcoxon | p-value Holm |",
            "|---|---|---|---|---|",
        ]
        for r in rows:
            md_lines.append(
                f"| {r['configuration']} | {r['AUC moy ± é.-t.']} | "
                f"{r['écart vs complet']} | {r['p-value Wilcoxon']} | {r['p-value Holm']} |"
            )
        md_lines.extend(["", f"> Note — {FROZEN_NOTE}.", ""])
        md_path.write_text("\n".join(md_lines), encoding="utf-8")

        summary = {
            "base_fusion_val": base_name,
            "val_scores": val_scores,
            "note": FROZEN_NOTE,
            "ablations": details,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        mlflow.log_artifacts(str(out_dir), artifact_path="task5_C")

    return summary


def main(argv=None):
    """Point d'entrée CLI pour l'étude d'ablation."""
    args = parse_args(argv)
    params = load_params()
    log = get_logger("ablation")
    models_root = Path(args.models_dir) if args.models_dir else paths(params).get("models", Path("models"))
    return run_ablation_study(
        params=params,
        models_root=models_root,
        best_dir=args.best_dir,
        ablation_dir=args.ablation_dir,
        out_dir=args.out_dir,
        smoke=args.smoke,
        log=log,
    )


if __name__ == "__main__":
    main()
