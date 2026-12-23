# Script de démonstration — Projet 6 (7 minutes)

**Objectif** : présenter de manière claire, reproductible et honnête le pipeline multimodal, les résultats de la tâche 5, les limites et la traçabilité MLOps.

---

## 0:00 – 0:45 | Contexte et architecture DataOps (45 s)
- **Dire** : « Projet 6 est un prototype d'aide à la présélection de candidatures combinant texte (CV TF-IDF+SVD) et données structurées (`years_experience`, `degree_level`, `test_score`, `has_test`, `skill_match`). »
- **Montrer** :
  ```powershell
  dvc stage list
  dvc status
  ```
- **Insister** : 17 étapes reproductibles, `test_pipeline.joblib` sauvegardé sans fuite, **aucune décision de recrutement automatique** (cible synthétique, prototype à haut risque).

## 0:45 – 1:45 | Bug de masquage corrigé & évaluation rigoureuse (1 min)
- **Dire** : « Un bug critique masquait tout le vecteur structuré quand `test_score` manquait. Après correction, l'AUC de `unimodal_struct` est passée de **0.955** à **0.985**. »
- **Montrer** : `reports/task5/A/metrics_summary.csv`, `reports/task5/A/stat_tests.csv`, `reports/task5/A/plots/roc_curves.png`.
- **Insister** : sur données propres, `unimodal_struct` (`0.985 ± 0.001`) est **meilleur** que les fusions (`0.981–0.983`), car la cible synthétique est construite à partir des variables structurées (Wilcoxon `p_holm = 0.00781`).

## 1:45 – 2:45 | Optimisation Optuna & ablations (1 min)
- **Montrer** : `reports/task5/B/optimization_summary.csv` et `reports/task5/C/ablation_table.md`.
- **Dire** :
  - « Optuna (`TPE + MedianPruner`) a optimisé sur la validation uniquement (graines `0` et `1`) ; deux processus en parallèle ont porté le total à **52–58 essais** pour les modèles neuronaux et **30 essais** pour `logreg_struct`. »
  - « En ablation (base `fusion_late`), après correction de Holm, **seuls `sans structuré` (`-0.1031`, `p_holm = 0.0156`) et `sans skill_match` (`-0.0527`, `p_holm = 0.0156`) restent significatifs**. `sans texte` et `modality_dropout=0` ne le sont plus. »

## 2:45 – 4:00 | Robustesse et hors distribution (1 min 15 s)
- **Montrer** : `reports/task5/D/missing_struct.png`, `reports/task5/D/struct_noise.png`, `reports/task5/D/loco_auc.png`.
- **Dire** :
  - « Si le texte disparaît, les fusions restent à `0.983–0.985`. Si le structuré manque à **100 %**, les fusions (`0.75–0.85`) restent **sous le texte seul (`0.88`)**. »
  - « En incohérence texte/structuré (109 désaccords), les fusions suivent le structuré à `93,6–95,4 %`. »
  - « En leave-one-category-out (3 graines, TF-IDF+SVD réajusté sur 3 catégories), `unimodal_text` s'effondre (`0.50–0.76`) alors que les fusions restent à `0.94–0.996`. »

## 4:00 – 5:15 | Explicabilité et sanity check (1 min 15 s)
- **Montrer** : `reports/task5/E/fusion_concat/shapley_summary.png`, `reports/task5/E/fusion_concat/gallery.html` (ou `gallery.png`).
- **Dire** :
  - « Shapley exact confirme la dominance structurée (`|φ_struct| = 0.377` vs `|φ_text| = 0.070` sur `fusion_concat`) et `skill_match` domine IG et permutation. »
  - « L'EMAP nul sur `fusion_late` est dû à son architecture additive, ce n'est pas une découverte. »
  - « **Limite assumée** : au sanity check de `fusion_concat`, la corrélation de Spearman sur `IG` vaut `0.46`, ce qui rappelle de traiter les explications locales comme des aides à l'analyse, non comme des preuves causales. »

## 5:15 – 6:15 | Sélection finale & registre MLflow (1 min)
- **Montrer** : `reports/task5/F/model_selection.md` et `mlflow ui --backend-store-uri mlruns`.
- **Dire** :
  - « Les critères et poids étaient fixés avant calcul (AUC val `0.45`, robustesse `0.25`, ECE `0.15`, latence `p95` `0.10`, taille `0.05`). »
  - « `fusion_concat` (`seed_2`, `best_val_auc = 0.9750`) est retenu (`score = 0.8302`, registre `projet6-preselection` v1), mais il est plus lent (`p95 = 1.638 ms` vs `0.205 ms`) et plus lourd (`0.262 Mo` vs `0.022 Mo`) que `unimodal_struct`. Le choix dépend directement des poids. »

## 6:15 – 7:00 | Limites, tests et conclusion (45 s)
- **Montrer** : `MODEL_CARD.md` et lancer (optionnel) :
  ```powershell
  pytest -q
  ```
- **Conclure** : « Le pipeline est entièrement testé (51 tests verts, `ruff` propre, DVC à jour), mais les résultats reposent sur une cible synthétique et **225 CV de test** : aucune validation n'existe sur de vrais recrutements. Prochaine étape : évaluer sur des données réelles avec un encodeur texte pré-entraîné et un audit d'équité complet. »
