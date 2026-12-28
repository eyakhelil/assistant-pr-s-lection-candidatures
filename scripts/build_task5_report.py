"""Build the 12-page French Task 5 report from checked-in experiment artifacts."""
import json
import shutil
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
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


def pct(x, digits=3):
    return f"{x:.{digits}f}".replace(".", ",")


def main():
    a, b, c, d = (load(f"reports/task5_{k}/{f}") for k, f in
                  (("a", "metrics.json"), ("b", "gmu.json"), ("c", "metrics.json"), ("d", "metrics.json")))
    e, f = load("reports/task5_e/metrics.json"), load("reports/task5_f/final_metrics.json")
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
        path = ROOT / rel
        im = Image(str(path), width=width, height=height, kind="proportional")
        return im

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(body_font, 8)
        canvas.setFillColor(colors.HexColor("#607D8B"))
        canvas.drawString(20*mm, 11*mm, "Projet multimodal — Tâche 5 | Résultats issus des artefacts d'expériences")
        canvas.drawRightString(A4[0]-20*mm, 11*mm, f"{doc.page}")
        canvas.restoreState()

    story = []
    # 1 Cover
    story += [Spacer(1, 27*mm), P("PROJET DEEP LEARNING<br/>MULTIMODAL", "Cover"),
              P("TÂCHE 5", "SubCover"), P("Évaluation, optimisation,<br/>robustesse et explicabilité", "SubCover"),
              Spacer(1, 10*mm), P("Rapport expérimental", "SubCover"), Spacer(1, 16*mm),
              P("Texte et variables structurées<br/>Université SESAME · Année universitaire 2026–2027", "SubCover"),
              Spacer(1, 12*mm), P("Périmètre : phases A à F, dépôt projet6", "SubCover"),
              P("Résultat central : le modèle struct_only domine sur la cible synthétique, mais cette cible est construite à partir des variables structurées. Le score élevé ne constitue pas une preuve de validité pour le recrutement réel.", "Callout"), PageBreak()]

    # 2 Executive summary and protocol
    story += [P("Résumé et protocole", "H"),
              P("La tâche évalue six familles de modèles sur un jeu synthétique : texte seul, variables structurées seules, concaténation, fusion tardive, GMU et GMU sans pertes auxiliaires. Les résultats historiques T4 sont d'abord évalués, puis une recherche Optuna à budget pilote sélectionne des configurations par validation. Les phases C à F utilisent ces sorties sans choisir sur test."),
              P("Jeu et séparation", "H2x"),
              P("Le jeu contient 1 500 candidats synthétiques, séparés en train, validation et test selon 70/15/15. Le test comporte 225 cas. L'encodage du texte est TF-IDF/SVD; les variables continues sont standardisées avec des statistiques calculées sur train. Les expériences reportées utilisent trois graines (0, 1, 2), minimum demandé; cinq graines étaient recommandées mais non réalisées."),
              P("Cible et limite de validité", "H2x"),
              P("La cible synthétique est générée à partir des années d'expérience, du diplôme, du score de test et de la correspondance de compétences. Le modèle struct_only dispose donc des variables qui participent à la construction de la cible. Cette circularité explique une part essentielle de sa performance. Les résultats sont méthodologiquement utiles pour le pipeline, mais ne mesurent pas la qualité d'une décision réelle d'embauche."),
              table([["Élément", "Protocole"], ["Métrique principale", "ROC-AUC"], ["Incertitude", "2 000 réplications bootstrap sur le test"], ["Tests", "McNemar exact bilatéral, prédictions appariées, par graine"], ["Sélection", "AUC validation; test réservé à l'évaluation finale"], ["Matériel", "CPU local pour les mesures d'inférence"]], [42*mm, 125*mm]), PageBreak()]

    # 3 A
    story += [P("A — Évaluation statistique", "H"),
              P("Les configurations T4 ont été évaluées sur 225 cas de test pour trois graines. Le bootstrap stratifié fournit l'intervalle de confiance à 95 % de l'AUC; moyenne et écart-type résument la variabilité entre graines."),
              table([["Modèle", "AUC moy. ± é.-t.", "IC 95 %", "AP", "F1 macro", "ECE"]] +
                    [[n, f"{v['auc']['mean']:.4f} ± {v['auc']['std']:.4f}", f"[{v['auc']['bootstrap_ci95'][0]:.4f}, {v['auc']['bootstrap_ci95'][1]:.4f}]", f"{v['average_precision']['mean']:.4f}", f"{v['f1_macro']['mean']:.4f}", f"{v['ece_10_bins']['mean']:.4f}"] for n,v in a["models"].items()],
                    [23*mm, 31*mm, 38*mm, 22*mm, 24*mm, 19*mm]),
              Spacer(1, 3*mm), img("reports/task5_a/plots/roc_pr.png", width=155*mm, height=75*mm),
              P("McNemar GMU vs struct_only : p = 0,3593; 1,0000; 0,0703 selon la graine. GMU vs concat : p = 1,0000; 0,6875; 1,0000. Aucune comparaison n'est significative à 0,05. L'effectif de test limité appelle à la prudence.", "Smallx"), PageBreak()]

    # 4 B
    story += [P("B — Optimisation Optuna", "H"),
              P("Optuna TPE avec MedianPruner a appliqué trois essais au maximum à chaque modèle, sur validation uniquement. Chaque essai et ses entraînements sont tracés dans MLflow. Ce budget uniforme est un pilote réduit; l'élagage a arrêté plusieurs essais avant les trois graines."),
              table([["Modèle", "AUC val. max", "Terminés", "Élagués"]] + [[n, f"{load(f'reports/task5_b/{n}.json')['best_value']:.4f}", str(load(f'reports/task5_b/{n}.json')['n_trials_complete']), str(load(f'reports/task5_b/{n}.json')['n_trials_pruned'])] for n in ("text_only","struct_only","concat","late","gmu","gmu_noaux")], [42*mm, 42*mm, 37*mm, 37*mm]),
              Spacer(1,4*mm), img("reports/task5_b/plots/gmu.png", width=150*mm, height=79*mm),
              P("La meilleure configuration GMU utilise une représentation de dimension 128, une couche cachée de taille 128, dropout 0,185, encodeurs gelés, modality dropout 0,387 et poids auxiliaire 0,302. Les importances Optuna pour GMU mettent en avant dropout, modality dropout et learning rate fusion; elles restent exploratoires avec si peu d'essais.", "Smallx"), PageBreak()]

    # 5 C
    abl = c["ablations"]
    story += [P("C — Ablations", "H"),
              P("Chaque variante retire ou remplace un seul composant autour de la GMU retenue par validation. Les résultats sont des moyennes validation sur trois graines; aucun test n'est utilisé dans cette phase."),
              table([["Configuration", "AUC val. moy. ± é.-t.", "Δ vs complet"]] + [[name, f"{x['mean_val_auc']:.4f} ± {x['std_val_auc']:.4f}", f"{x['delta_vs_full']:+.4f}"] for name,x in abl.items()], [57*mm, 66*mm, 35*mm]),
              Spacer(1,3*mm), img("reports/task5_c/plots/ablation_auc.png", width=145*mm, height=65*mm),
              P("Le modèle struct_only est légèrement au-dessus de GMU complète en validation (+0,0003), tandis que le retrait du gate coûte environ 0,0021. Finetuner les encodeurs n'apporte ici que +0,0007. Les différences sont petites et incertaines sur trois graines; le gain de complexité ne paraît pas établi.", "Smallx"), PageBreak()]

    # 6 D missing and text
    curves=d["curves"]
    story += [P("D — Robustesse : modalités et texte", "H"),
              P("Les trois candidats retenus (text_only, struct_only, GMU) sont réentraînés avec les hyperparamètres validation; neuf checkpoints sont évalués. Les taux testés sont 0/25/50/100 %. Pour les fautes, le pourcentage de mots admissibles perturbés atteint 50 %; pour la troncature, jusqu'à 75 % des tokens sont supprimés."),
              img("reports/task5_d/plots/robustness_1.png", width=160*mm, height=78*mm),
              img("reports/task5_d/plots/robustness_2.png", width=160*mm, height=76*mm),
              P(f"AUC GMU moyenne : texte absent à 100 % {curves['missing_text']['gmu'][-1]['mean_auc']:.4f}; variables structurées absentes à 100 % {curves['missing_structured']['gmu'][-1]['mean_auc']:.4f}. Les fautes et la troncature textuelle ont un effet faible sur cette configuration, car l'information structurée domine.", "Smallx"), PageBreak()]

    # 7 D structured
    story += [P("D — Robustesse : perturbations structurées", "H"),
              img("reports/task5_d/plots/robustness_3.png", width=160*mm, height=86*mm),
              img("reports/task5_d/plots/robustness_4.png", width=160*mm, height=78*mm),
              P(f"Avec aberrations tabulaires à 100 %, AUC GMU = {curves['structured_outliers']['gmu'][-1]['mean_auc']:.4f}; avec toutes les paires incohérentes, {curves['incoherent_pairs']['gmu'][-1]['mean_auc']:.4f}. Le gate moyen ne baisse pas face aux paires permutées (0,2768); le modèle ne détecte donc pas cette incohérence. Le shift de +2 écarts-types est synthétique et non une évaluation inter-source.", "Smallx"), PageBreak()]

    # 8 E methods and results
    story += [P("E — Explicabilité des modalités", "H"),
              P("Le checkpoint GMU graine 0 est expliqué sur le test. Les valeurs de Shapley entre deux modalités sont exactes à partir des quatre coalitions présence/absence. EMAP projette les logits croisés sur une fonction additive empirique; ici, 60 paires de lignes sont échantillonnées."),
              img("reports/task5_e/plots/attributions.png", width=158*mm, height=83*mm),
              table([["Diagnostic", "Valeur mesurée"], ["AUC checkpoint test seed 0", f"{e['test_auc_seed0']:.4f}"], ["Attribution moyenne |logit| texte", f"{e['modality_shapley_mean_abs_logit']['text']:.3f}"], ["Attribution moyenne |logit| structuré", f"{e['modality_shapley_mean_abs_logit']['structured']:.3f}"], ["EMAP AUC pleine / additive", f"{e['emap']['full_auc_sample']:.4f} / {e['emap']['additive_projection_auc']:.4f}"], ["RMSE logits EMAP", f"{e['emap']['additive_logit_rmse']:.3f}"]], [75*mm, 95*mm]),
              P("Le texte est représenté par 128 composantes TF-IDF/SVD; les Integrated Gradients portent sur ces composantes et ne peuvent pas être interprétés comme des mots. SHAP tabulaire exact sur les cinq variables classe skill_match comme attribution absolue moyenne la plus forte (3,464).", "Smallx"), PageBreak()]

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
    story += [P("E — Fidélité, cohérence et exemples", "H"),
              P("La remise à zéro des composantes les plus attribuées constitue une analyse de suppression; l'insertion commence au point de référence zéro puis réintroduit ces composantes dans l'ordre attribué. Pour les variables structurées, retirer 25 % des composantes les plus importantes réduit l'AUC de 0,9798 à 0,8050; les réintroduire la fait remonter de 0,7579 à 0,8969. Pour le texte, la suppression ne fait pas baisser l'AUC : elle monte même légèrement, ce qui indique que le classement IG textuel ne satisfait pas ce test de fidélité."),
              P(f"Le test de randomisation de la tête donne une corrélation de Spearman IG originale/randomisée de {e['randomization_sanity']['head_reset_ig_spearman']:.3f}, proche de zéro. La galerie contient {e['gallery_counts']['correct']} exemples corrects et {e['gallery_counts']['incorrect']} erreurs au seuil 0,5; ci-dessous deux exemples de chaque catégorie."),
              table(gallery_rows, [18*mm, 23*mm, 25*mm, 30*mm, 74*mm]),
              P("Exemple d'interprétation", "H2x"),
              P("Les attributions de modalité montrent que, globalement, la GMU s'appuie beaucoup plus sur le vecteur structuré que sur l'embedding textuel. Ce constat s'accorde avec la construction de la cible. Les explications sont descriptives du modèle et dépendent du point de référence choisi; elles ne sont pas causales."),
              P("Artefacts inspectables : reports/task5_e/metrics.json, attributions.npz et gallery.json. La galerie présente les exemples sans conclure sur des sous-groupes démographiques; aucun audit d'équité n'a été effectué."), PageBreak()]

    # 10 F
    story += [P("F — Sélection du modèle final", "H"),
              P("Règle préétablie : sélectionner l'AUC moyenne validation Optuna la plus élevée, puis documenter le compromis de robustesse, de latence et de taille. struct_only est retenu à 0,9703 en validation, devant GMU à 0,9675 et gmu_noaux à 0,9679. Le test reste une évaluation finale et ne modifie pas le choix."),
              table([["Critère", "Mesure du candidat retenu"], ["AUC validation", "0,9703"], ["AUC test phase D (3 graines)", "0,9845"], ["CPU, p50/p95, lot 1", f"{f['latency']['1']['p50_ms_per_batch']:.3f} / {f['latency']['1']['p95_ms_per_batch']:.3f} ms"], ["CPU, p50/p95, par exemple lot 32", f"{f['latency']['32']['p50_ms_per_example']:.3f} / {f['latency']['32']['p95_ms_per_example']:.3f} ms"], ["Taille checkpoint", f"{f['checkpoint_size_kib']:.1f} Kio"], ["AUC sans structuré / aberrations / incohérence", "0,5000 / 0,4967 / 0,4784"]], [69*mm, 101*mm]),
              P("Le modèle est enregistré dans MLflow sous projet6-task5-final-struct-only, version 1. Mesure locale CPU en évaluation, 30 échauffements puis 250 répétitions; GPU indisponible/non mesuré. Les temps sont indicatifs du matériel et du processus local.", "Bodyx"),
              P("Décision : prototype de recherche sur cible synthétique, non admissible à un usage de recrutement réel.", "Callout"), PageBreak()]

    # 11 Model card
    story += [P("Annexe — Model card", "H"), P("Identification", "H2x"),
              P("Nom : struct_only, checkpoint phase D graine 0. Registre : projet6-task5-final-struct-only, version 1. Sélection : meilleure AUC moyenne de validation parmi les candidats Optuna; trois essais maximum par modèle."),
              P("Usage prévu", "H2x"), P("Prototype éducatif pour tester la prédiction multimodale sur un jeu synthétique. Le modèle ne doit pas classer ou filtrer des candidats à un emploi."),
              P("Données et population", "H2x"), P("1 500 CV synthétiques; test de 225 cas. Les résultats par groupe démographique et l'équité ne sont pas documentés. Le texte est transformé en TF-IDF/SVD et le modèle final n'utilise que la modalité structurée."),
              P("Performances et robustesse", "H2x"), P("AUC validation 0,9703; AUC test phase D 0,9845 en moyenne sur trois graines. Le test de T4 donnait 0,9847 ± 0,0015 pour struct_only. L'AUC tombe proche du hasard quand les variables structurées sont entièrement absentes, aberrantes ou associées à une autre ligne."),
              P("Risques et limites", "H2x"), P("La cible synthétique est une fonction des variables structurées d'entrée. La performance est circulaire; l'absence d'un jeu réel, les 225 exemples test, le petit budget Optuna et l'absence d'audit d'équité empêchent toute conclusion de validité externe. Une phase T6 nécessiterait une cible indépendante, des données représentatives, une évaluation des biais, des protections humaines et une validation de robustesse en conditions réelles."),
              P("Transparence", "H2x"), P("La fiche et les métriques détaillées sont fournies avec le dépôt. La version enregistrée est une version de prototype, pas un modèle prêt au déploiement.") , PageBreak()]

    # 12 Reproducibility and references
    story += [P("Reproductibilité et conclusion", "H"),
              P("Commandes phase Tâche 5", "H2x"),
              table([["Étape", "Commande", "Sorties principales"], ["A", "python -m src.eval_stats", "reports/task5_a/"], ["B", "python -m src.optimize", "reports/task5_b/, MLflow"], ["C", "python -m src.ablation", "reports/task5_c/"], ["D", "python -m src.robustness", "reports/task5_d/, models/task5_d/"], ["E", "python -m src.explain", "reports/task5_e/"], ["F", "python -m src.finalize", "reports/task5_f/, registre MLflow"]], [18*mm, 62*mm, 90*mm]),
              P("Les étapes ont été ajoutées à dvc.yaml. L'ordre complet se vérifie avec dvc dag. Lors du contrôle final, l'exécution globale dvc repro a été interrompue pendant C, car la réexécution des ablations dépassait le budget de temps disponible. Les rapports C ont été reconstruits à partir des 27 runs MLflow terminés de l'expérience d'origine. XAI, finalisation et rapport ont été exécutés individuellement; dvc status indique maintenant que données et pipelines sont à jour. La reproduction globale depuis le début n'a donc pas été menée jusqu'au bout dans ce contrôle."),
              P("Le tag Git task5 pointe vers le dépôt complet incluant rapports, model card, script de démonstration et PDF."),
              P("Conclusion", "H2x"), P("Le pipeline couvre les six volets et rend leurs résultats visibles. Il ne démontre pas qu'une fusion améliore le meilleur unimodal : struct_only reste supérieur ou comparable dans les mesures, et la cible synthétique est directement liée à ses variables. La GMU n'est pas fiable face à des anomalies structurées extrêmes. Le choix final est donc traçable, mais explicitement limité au prototype pédagogique."),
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
