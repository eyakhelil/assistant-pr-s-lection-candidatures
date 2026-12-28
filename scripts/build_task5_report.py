"""Build the French Task 5 report dynamically from experiment artifacts."""
import json
import shutil
from pathlib import Path

import yaml
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "task5_report.pdf"


def load(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def fmt(x, digits=4):
    return f"{x:.{digits}f}".replace(".", ",")


def main():
    params = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
    a, b, c, d = (load(f"reports/task5_{k}/{f}") for k, f in
                  (("a", "metrics.json"), ("b", "gmu.json"), ("c", "metrics.json"), ("d", "metrics.json")))
    e, f = load("reports/task5_e/metrics.json"), load("reports/task5_f/final_metrics.json")

    n_seeds = len(a["protocol"]["seeds"])
    n_opt_seeds = len(b["seeds_per_trial"])
    n_trials = b["budget_trials_per_model"]
    embed_dim = int(params["embed"]["dim"])
    n_candidates = int(params["synthetic"]["n_candidates"])
    n_test = int(a["n_test"])

    font_regular, font_bold = Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")
    if font_regular.exists() and font_bold.exists():
        pdfmetrics.registerFont(TTFont("Arial", str(font_regular)))
        pdfmetrics.registerFont(TTFont("Arial-Bold", str(font_bold)))
        body_font, bold_font = "Arial", "Arial-Bold"
    else:
        body_font, bold_font = "Helvetica", "Helvetica-Bold"
    navy, blue, pale, ink = colors.HexColor("#18324B"), colors.HexColor("#21618C"), colors.HexColor("#EAF2F8"), colors.HexColor("#263238")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Cover", fontName=bold_font, fontSize=28, leading=34, textColor=navy, alignment=TA_CENTER, spaceAfter=15*mm))
    styles.add(ParagraphStyle(name="SubCover", fontName=body_font, fontSize=14, leading=20, textColor=blue, alignment=TA_CENTER, spaceAfter=8*mm))
    styles.add(ParagraphStyle(name="H", fontName=bold_font, fontSize=19, leading=23, textColor=navy, spaceAfter=6*mm))
    styles.add(ParagraphStyle(name="H2x", fontName=bold_font, fontSize=12, leading=15, textColor=blue, spaceBefore=3*mm, spaceAfter=2*mm))
    styles.add(ParagraphStyle(name="Bodyx", fontName=body_font, fontSize=9.1, leading=13, textColor=ink, spaceAfter=2.5*mm))
    styles.add(ParagraphStyle(name="Smallx", fontName=body_font, fontSize=7.5, leading=10, textColor=ink, spaceAfter=1.5*mm))
    styles.add(ParagraphStyle(name="Cellx", fontName=body_font, fontSize=7.3, leading=9, textColor=ink))
    styles.add(ParagraphStyle(name="CellHeadx", fontName=bold_font, fontSize=7.3, leading=9, textColor=colors.white))
    styles.add(ParagraphStyle(name="Callout", fontName=bold_font, fontSize=11, leading=15, textColor=navy, backColor=pale, borderColor=blue, borderWidth=.5, borderPadding=8, spaceBefore=3*mm, spaceAfter=4*mm))

    def P(txt, sty="Bodyx"):
        return Paragraph(txt, styles[sty])

    def table(rows, widths, header=True):
        cooked = [[P(str(cell), "CellHeadx" if header and r == 0 else "Cellx") for cell in row] for r, row in enumerate(rows)]
        t = Table(cooked, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
        cmds = [("VALIGN", (0,0), (-1,-1), "TOP"), ("GRID", (0,0), (-1,-1), .35, colors.HexColor("#B8C7D1")),
                ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5),
                ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5)]
        if header:
            cmds.append(("BACKGROUND", (0,0), (-1,0), navy))
            if len(rows) > 1:
                cmds.append(("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, pale]))
        t.setStyle(TableStyle(cmds))
        return t

    def img(rel, width=165*mm, height=100*mm):
        return Image(str(ROOT / rel), width=width, height=height, kind="proportional")

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(body_font, 8)
        canvas.setFillColor(colors.HexColor("#607D8B"))
        canvas.drawString(20*mm, 11*mm, "Projet multimodal — Tâche 5 | Résultats issus des artefacts d'expériences")
        canvas.drawRightString(A4[0]-20*mm, 11*mm, f"{doc.page}")
        canvas.restoreState()

    selected = f["selected_model"]
    best_val_model = f.get("best_val_model", selected)
    mcnemar_summary = "; ".join(
        f"{comp} : p = {', '.join(fmt(x['exact_two_sided_p']) for x in tests)}"
        for comp, tests in a.get("mcnemar", {}).items()
    )
    wilcoxon_auc_summary = "; ".join(
        f"{comp} : Δ={res['mean_diff_a_minus_b']:+.4f}, p={fmt(res['two_sided_p'])} (favorise {res['favors']})"
        for comp, res in a.get("wilcoxon_auc", {}).items()
    )
    wilcoxon_summary = "; ".join(
        f"{comp} : " + ", ".join(f"{fmt(x['two_sided_p'])} ({x.get('favors', '?')})" for x in tests)
        for comp, tests in a.get("wilcoxon", {}).items()
    )

    story = []
    # 1 Cover
    story += [Spacer(1, 27*mm), P("PROJET DEEP LEARNING<br/>MULTIMODAL", "Cover"),
              P("TÂCHE 5", "SubCover"), P("Évaluation, optimisation,<br/>robustesse et explicabilité", "SubCover"),
              Spacer(1, 10*mm), P("Rapport expérimental", "SubCover"), Spacer(1, 16*mm),
              P("Texte et variables structurées<br/>Université SESAME · Année universitaire 2026–2027", "SubCover"),
              Spacer(1, 12*mm), P("Périmètre : phases A à F, dépôt projet6", "SubCover"),
              P(f"Modèle retenu sur validation : {selected} (AUC validation {fmt(f['validation_auc_selected'])}). "
                "La cible synthétique étant construite à partir des variables structurées, les scores ne constituent pas une preuve de validité pour le recrutement réel.", "Callout"), PageBreak()]

    # 2 Executive summary and protocol
    story += [P("Résumé et protocole", "H"),
              P("La tâche évalue six familles de modèles sur un jeu synthétique : texte seul, variables structurées seules, concaténation, fusion tardive, GMU et GMU sans pertes auxiliaires. Une recherche Optuna sélectionne les configurations sur validation; les modèles optimisés sont ensuite évalués et comparés."),
              P("Jeu et séparation", "H2x"),
              P(f"Le jeu contient {n_candidates} candidats synthétiques, séparés en train, validation et test selon 70/15/15. Le test comporte {n_test} cas. L'encodage du texte est TF-IDF/SVD ({embed_dim} composantes); les variables continues sont standardisées avec des statistiques calculées sur train. Les expériences reportées utilisent {n_seeds} graines ({', '.join(map(str, a['protocol']['seeds']))})."),
              P("Cible et limite de validité", "H2x"),
              P("La cible synthétique est générée à partir des années d'expérience, du diplôme, du score de test et de la correspondance de compétences. Cette circularité explique la performance élevée des variables structurées. Les résultats valident le pipeline technique, sans mesurer la qualité d'une décision réelle d'embauche."),
              table([["Élément", "Protocole"], ["Métrique principale", "ROC-AUC"],
                     ["Incertitude", f"{a['protocol']['bootstrap_replicates']} réplications bootstrap sur le test"],
                     ["Tests", "McNemar exact bilatéral et Wilcoxon par graine"],
                     ["Sélection", "AUC validation + robustesse validation sans structuré; test exclu"],
                     ["Matériel", "CPU local pour les mesures d'inférence"]], [42*mm, 125*mm]), PageBreak()]

    # 3 A
    story += [P("A — Évaluation statistique", "H"),
              P(f"Les modèles optimisés ont été évalués sur {n_test} cas de test pour {n_seeds} graines. Le bootstrap stratifié fournit l'intervalle de confiance à 95 % de l'AUC; moyenne et écart-type résument la variabilité entre graines."),
              table([["Modèle", "AUC moy. ± é.-t.", "IC 95 %", "AP", "F1 macro", "ECE"]] +
                    [[n, f"{fmt(v['auc']['mean'])} ± {fmt(v['auc']['std'])}", f"[{fmt(v['auc']['bootstrap_ci95'][0])}, {fmt(v['auc']['bootstrap_ci95'][1])}]", fmt(v['average_precision']['mean']), fmt(v['f1_macro']['mean']), fmt(v['ece_10_bins']['mean'])] for n, v in a["models"].items()],
                    [23*mm, 31*mm, 38*mm, 22*mm, 24*mm, 19*mm]),
              Spacer(1, 3*mm), img("reports/task5_a/plots/roc_pr.png", width=155*mm, height=75*mm),
              P(f"McNemar : {mcnemar_summary}.", "Smallx"),
              P(f"Wilcoxon apparié sur les AUC ({n_seeds} graines) : {wilcoxon_auc_summary}.", "Smallx"),
              P(f"Wilcoxon par exemple sur |p - y| (complément) : {wilcoxon_summary}.", "Smallx"),
              P(f"Interprétation honnête : sur le test propre, struct_only ({fmt(a['models']['struct_only']['auc']['mean'])}) "
                f"et concat ({fmt(a['models']['concat']['auc']['mean'])}) devancent GMU ({fmt(a['models']['gmu']['auc']['mean'])}). "
                "McNemar ne montre pas de différence significative sur les décisions binaires (p >= 0,25), tandis que Wilcoxon "
                "sur |p - y| montre un écart significatif en faveur de struct_only sur la majorité des graines. "
                "La GMU n'est donc pas meilleure sur données complètes propres; elle est retenue uniquement pour sa "
                "résistance en cas d'absence de la modalité structurée.", "Smallx"), PageBreak()]

    # 4 B
    bp = b["best_params"]
    story += [P("B — Optimisation Optuna", "H"),
              P(f"Optuna TPE avec MedianPruner a appliqué {n_trials} essais au maximum à chaque modèle, sur validation uniquement ({n_opt_seeds} graines fixes {', '.join(map(str, b['seeds_per_trial']))} par essai afin de maîtriser le coût CPU; les meilleures configurations sont ensuite réentraînées et évaluées sur {n_seeds} graines). Chaque essai et ses entraînements sont tracés dans MLflow."),
              table([["Modèle", "AUC val. max", "Terminés", "Élagués"]] + [[n, fmt(load(f"reports/task5_b/{n}.json")["best_value"]), str(load(f"reports/task5_b/{n}.json")["n_trials_complete"]), str(load(f"reports/task5_b/{n}.json")["n_trials_pruned"])] for n in params["train"]["models"]], [42*mm, 42*mm, 37*mm, 37*mm]),
              Spacer(1, 4*mm), img("reports/task5_b/plots/gmu.png", width=150*mm, height=79*mm),
              P(f"La meilleure configuration GMU utilise d={bp['d']}, hidden={bp['hidden']}, dropout={fmt(bp['dropout'], 3)}, freeze_encoders={bp['freeze_encoders']}, modality_dropout={fmt(bp.get('modality_dropout', 0.0), 3)} et aux_loss_weight={fmt(bp.get('aux_loss_weight', 0.0), 3)}.", "Smallx"), PageBreak()]

    # 5 C
    abl = c["ablations"]
    story += [P("C — Ablations", "H"),
              P(f"Chaque variante retire ou remplace un seul composant autour de la GMU retenue par validation. Les résultats sont des moyennes validation sur {n_seeds} graines; aucun test n'est utilisé dans cette phase."),
              table([["Configuration", "AUC val. moy. ± é.-t.", "Δ vs complet"]] + [[name, f"{fmt(x['mean_val_auc'])} ± {fmt(x['std_val_auc'])}", f"{x['delta_vs_full']:+.4f}".replace(".", ",")] for name, x in abl.items()], [57*mm, 66*mm, 35*mm]),
              Spacer(1, 3*mm), img("reports/task5_c/plots/ablation_auc.png", width=145*mm, height=65*mm),
              P(f"Écart struct_only vs GMU complète en validation : {abl['struct_only']['delta_vs_full']:+.4f}; retrait du gate : {abl['no_gmu_gate']['delta_vs_full']:+.4f}; finetune_encoders : {abl['finetune_encoders']['delta_vs_full']:+.4f}.", "Smallx"), PageBreak()]

    # 6 D missing and text
    curves = d["curves"]
    story += [P("D — Robustesse : modalités et texte", "H"),
              P(f"Les candidats retenus (text_only, struct_only, GMU) sont réentraînés avec les hyperparamètres validation sur {n_seeds} graines. Les taux testés sont 0/25/50/100 %."),
              img("reports/task5_d/plots/robustness_1.png", width=160*mm, height=78*mm),
              img("reports/task5_d/plots/robustness_2.png", width=160*mm, height=76*mm),
              P(f"AUC GMU moyenne : texte absent à 100 % {fmt(curves['missing_text']['gmu'][-1]['mean_auc'])}; variables structurées absentes à 100 % {fmt(curves['missing_structured']['gmu'][-1]['mean_auc'])}.", "Smallx"), PageBreak()]

    # 7 D structured
    gmu_incoh_gate = curves["incoherent_pairs"]["gmu"][-1].get("mean_gmu_gate")
    gate_txt = f"{fmt(gmu_incoh_gate)}" if gmu_incoh_gate is not None else "n/d"
    story += [P("D — Robustesse : perturbations structurées", "H"),
              img("reports/task5_d/plots/robustness_3.png", width=160*mm, height=86*mm),
              img("reports/task5_d/plots/robustness_4.png", width=160*mm, height=78*mm),
              P(f"Avec aberrations tabulaires à 100 %, AUC GMU = {fmt(curves['structured_outliers']['gmu'][-1]['mean_auc'])}; avec toutes les paires incohérentes, {fmt(curves['incoherent_pairs']['gmu'][-1]['mean_auc'])} (gate moyen = {gate_txt}).", "Smallx"), PageBreak()]

    # 8 E methods and results
    shap_struct_dict = e["mean_abs_shap_per_structured_feature"]
    top_struct_feat = max(shap_struct_dict, key=shap_struct_dict.get)
    story += [P("E — Explicabilité des modalités", "H"),
              P("Le checkpoint GMU graine 0 est expliqué sur le test. Les valeurs de Shapley entre deux modalités sont exactes à partir des quatre coalitions présence/absence. EMAP projette les logits croisés sur une fonction additive empirique."),
              img("reports/task5_e/plots/attributions.png", width=158*mm, height=83*mm),
              table([["Diagnostic", "Valeur mesurée"],
                     ["AUC checkpoint test seed 0", fmt(e["test_auc_seed0"])],
                     ["Attribution moyenne |logit| texte", fmt(e["modality_shapley_mean_abs_logit"]["text"], 3)],
                     ["Attribution moyenne |logit| structuré", fmt(e["modality_shapley_mean_abs_logit"]["structured"], 3)],
                     ["EMAP AUC pleine / additive", f"{fmt(e['emap']['full_auc_sample'])} / {fmt(e['emap']['additive_projection_auc'])}"],
                     ["RMSE logits EMAP", fmt(e["emap"]["additive_logit_rmse"], 3)]], [75*mm, 95*mm]),
              P(f"Le texte est représenté par {embed_dim} composantes TF-IDF/SVD; les Integrated Gradients portent sur ces composantes et ne peuvent pas être interprétés comme des mots. SHAP tabulaire exact classe {top_struct_feat} en tête ({fmt(shap_struct_dict[top_struct_feat], 3)}).", "Smallx"), PageBreak()]

    # 9 E fidelity, sanity, examples
    gallery = load("reports/task5_e/gallery.json")
    correct_examples = [g for g in gallery if g["status"] == "correct"][:2]
    error_examples = [g for g in gallery if g["status"] == "incorrect"][:2]
    gallery_rows = [["Statut", "y / p", "|SHAP| struct.", "Variable", "Extrait"]]
    for item in correct_examples + error_examples:
        txt = (item["text"][:85] + "…") if len(item["text"]) > 85 else item["text"]
        gallery_rows.append([item["status"], f"{item['label']} / {item['probability']:.2f}",
                             f"{abs(item['modality_shap_structured']):.2f}",
                             item["top_structured_feature"], txt])
    s_del = e["deletion_insertion_curves"]["structured"]["deletion"]
    s_rand = e["deletion_insertion_curves"]["structured"].get("random_deletion", [])
    s_ins = e["deletion_insertion_curves"]["structured"]["insertion"]
    t_del = e["deletion_insertion_curves"]["text"]["deletion"]
    t_rand = e["deletion_insertion_curves"]["text"].get("random_deletion", [])
    rand_txt = f" (suppression aléatoire 25 % : {fmt(s_rand[1]['auc'])}, 50 % : {fmt(s_rand[2]['auc'])})" if len(s_rand) > 2 else ""
    t_rand_txt = f" vs aléatoire 25 % : {fmt(t_rand[1]['auc'])}" if len(t_rand) > 1 else ""
    story += [P("E — Fidélité, cohérence et exemples", "H"),
              P(f"La remise à zéro des composantes les plus attribuées est comparée à une suppression aléatoire et à l'insertion. "
                f"Pour les variables structurées, retirer 25 % puis 50 % des composantes fait chuter l'AUC de {fmt(s_del[0]['auc'])} à {fmt(s_del[1]['auc'])} puis {fmt(s_del[2]['auc'])}{rand_txt}, "
                f"ce qui confirme la fidélité des attributions SHAP par rapport au hasard; les réintroduire fait passer l'AUC de {fmt(s_ins[0]['auc'])} à {fmt(s_ins[1]['auc'])}. "
                f"Pour le texte, l'AUC passe de {fmt(t_del[0]['auc'])} à {fmt(t_del[1]['auc'])} à 25 %{t_rand_txt} : la suppression ordonnée par IG ne dégrade pas le score et ne dépasse pas la référence aléatoire."),
              P(f"Le test de randomisation de la tête donne une corrélation de Spearman IG originale/randomisée de {fmt(e['randomization_sanity']['head_reset_ig_spearman'], 3)}. La galerie contient {e['gallery_counts']['correct']} exemples corrects et {e['gallery_counts']['incorrect']} erreurs au seuil 0,5."),
              table(gallery_rows, [18*mm, 23*mm, 25*mm, 30*mm, 74*mm]),
              P("Artefacts inspectables : reports/task5_e/metrics.json, attributions.npz et gallery.json.", "Smallx"), PageBreak()]

    # 10 F
    val_miss = f.get("validation_missing_structured_auc", {})
    story += [P("F — Sélection du modèle final", "H"),
              P(f"Règle préétablie : retenir `gmu` si son AUC validation est à moins de 0,005 du meilleur modèle ({best_val_model}) et si elle résiste mieux sur validation aux données structurées manquantes. "
                f"Résultat : `{selected}` retenu (AUC val = {fmt(f['validation_auc_selected'])}, écart = {fmt(f.get('validation_auc_gap_to_best', 0.0))}, "
                f"AUC val sans structuré = {fmt(val_miss.get('gmu', 0.0))} vs {fmt(val_miss.get(best_val_model, 0.0))})."),
              table([["Critère", "Mesure du candidat retenu"],
                     ["Modèle retenu", selected],
                     ["AUC validation", fmt(f["validation_auc_selected"])],
                     [f"AUC test phase D ({n_seeds} graines)", fmt(f["test_auc_phase_d_mean"])],
                     ["CPU, p50/p95, lot 1", f"{f['latency']['1']['p50_ms_per_batch']:.3f} / {f['latency']['1']['p95_ms_per_batch']:.3f} ms"],
                     ["CPU, p50/p95, par exemple lot 32", f"{f['latency']['32']['p50_ms_per_example']:.3f} / {f['latency']['32']['p95_ms_per_example']:.3f} ms"],
                     ["Taille checkpoint", f"{f['checkpoint_size_kib']:.1f} Kio"],
                     ["AUC sans structuré / aberrations / incohérence", f"{fmt(f['robustness_auc']['structured_missing_100pct'])} / {fmt(f['robustness_auc']['structured_outliers_100pct'])} / {fmt(f['robustness_auc']['incoherent_pairs_100pct'])}"]], [69*mm, 101*mm]),
              P(f"Le modèle est enregistré dans MLflow sous {f.get('mlflow_registered_model')} (version {f.get('mlflow_model_version', '?')}, alias {f.get('mlflow_alias', 'champion')}).", "Bodyx"),
              P("Décision : prototype de recherche sur cible synthétique, non admissible à un usage de recrutement réel.", "Callout"), PageBreak()]

    # 11 Model card
    story += [P("Annexe — Model card", "H"), P("Identification", "H2x"),
              P(f"Nom : {selected}, checkpoint phase D graine 0. Registre : {f.get('mlflow_registered_model')}, version {f.get('mlflow_model_version', '?')}, alias {f.get('mlflow_alias', 'champion')}."),
              P("Usage prévu", "H2x"), P("Prototype éducatif pour tester la prédiction multimodale sur un jeu synthétique. Le modèle ne doit pas classer ou filtrer des candidats à un emploi."),
              P("Données et population", "H2x"), P(f"{n_candidates} CV synthétiques; test de {n_test} cas. Le texte est transformé en TF-IDF/SVD ({embed_dim} composantes)."),
              P("Performances et robustesse", "H2x"), P(f"AUC validation {fmt(f['validation_auc_selected'])}; AUC test phase D {fmt(f['test_auc_phase_d_mean'])} en moyenne sur {n_seeds} graines."),
              P("Risques et limites", "H2x"), P("La cible synthétique est une fonction des variables structurées d'entrée. L'absence de jeu réel et d'audit d'équité empêche toute utilisation en production."), PageBreak()]

    # 12 Reproducibility and references
    story += [P("Reproductibilité et conclusion", "H"),
              P("Commandes du pipeline", "H2x"),
              table([["Étape", "Commande", "Sorties principales"],
                     ["Train / Eval", "python -m src.train ; python -m src.evaluate", "models/, reports/metrics.json"],
                     ["B (Optuna)", "python -m src.optimize", "reports/task5_b/, MLflow"],
                     ["C (Ablations)", "python -m src.ablation", "reports/task5_c/"],
                     ["D (Robustesse)", "python -m src.robustness", "reports/task5_d/, models/task5_d/"],
                     ["A (Stats)", "python -m src.eval_stats", "reports/task5_a/"],
                     ["E (XAI)", "python -m src.explain", "reports/task5_e/"],
                     ["F (Final)", "python -m src.finalize", "reports/task5_f/, registre MLflow"]], [28*mm, 67*mm, 75*mm]),
              P("Le pipeline complet est orchestré dans dvc.yaml et reproductible via `dvc repro`."),
              P("Références méthodologiques", "H2x"),
              P("[1] Projet Tâche 5, Université SESAME, A.U. 2026–2027. [2] T. Akiba et al., Optuna, KDD 2019. [3] C. Guo et al., On Calibration of Modern Neural Networks, ICML 2017. [4] J. Hessel et L. Lee, Does my multimodal model learn cross-modal interactions?, EMNLP 2020. [5] M. Sundararajan et al., Integrated Gradients, ICML 2017. [6] S. M. Lundberg et S.-I. Lee, SHAP, NeurIPS 2017. [7] J. Adebayo et al., Sanity Checks for Saliency Maps, NeurIPS 2018. [8] M. Mitchell et al., Model Cards for Model Reporting, FAT* 2019.", "Smallx")]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=20*mm, leftMargin=20*mm,
                            topMargin=16*mm, bottomMargin=18*mm, title="Tâche 5 — Évaluation multimodale",
                            author="Projet Deep Learning multimodal", subject="Rapport phases A à F")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    dvc_copy = ROOT / "reports" / "generated" / "task5_report.pdf"
    dvc_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT, dvc_copy)
    print(OUT)


if __name__ == "__main__":
    main()
