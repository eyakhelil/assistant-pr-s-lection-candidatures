# Rapport technique — Tâche 5 : Évaluation rigoureuse, optimisation, ablation, robustesse, explicabilité et sélection de modèle

**Projet 6 : Assistant multimodal de présélection de candidatures**  
*Sources exclusives des chiffres : `reports/task5/`, `MODEL_CARD.md` et `configs/best/`.*

---

## Résumé exécutif

Ce rapport présente la démarche complète de validation scientifique et technique menée autour des modèles multimodaux et unimodaux du projet 6 (`unimodal_text`, `unimodal_struct`, `fusion_concat`, `fusion_late`, `fusion_gmu` et la baseline linéaire `logreg_struct`). L'ensemble des expérimentations repose sur 10 graines aléatoires (`0..9`), un protocole statistique strict sans fuite du jeu de test et une traçabilité DVC/MLflow.

Principaux enseignements :

- **Correction d'un bug critique de masquage** : l'ancien masque `mask_struct` dépendait de `has_test` et effaçait l'ensemble de la modalité structurée lorsque le score de test manquait. Après correction (masque fondé uniquement sur la finitude des variables, `has_test` conservé en entrée), l'AUC test de `unimodal_struct` est passée de **0.955** à **0.985**.
- **Performance sur données propres** : la fusion **n'améliore pas** l'AUC par rapport aux données structurées seules. `unimodal_struct` obtient la meilleure AUC sur le split test (**0.9849 ± 0.0008**, IC 95 % `[0.971, 0.995]`), devant `logreg_struct` (**0.984 ± 0.000**) et les trois fusions (**0.9808–0.9825**). Cette dominance s'explique par la génération synthétique de la cible à partir des variables structurées et de `skill_match`.
- **Sélection multicritère** : en appliquant des critères et des poids fixés avant calcul (incluant la robustesse sur validation, l'ECE, la latence CPU `p95` et la taille), `fusion_concat` est retenu (score **0.8302**, graine `2` sélectionnée sur validation avec `best_val_auc = 0.9750`, enregistrée dans MLflow sous `projet6-preselection` v1). Ce modèle est toutefois **plus lent** (`p95 = 1.638 ms` contre `0.205 ms`) et **plus lourd** (`0.262 Mo` / `67 075` paramètres contre `0.022 Mo` / `4 673`) que `unimodal_struct` ; **le choix dépend directement des poids retenus**.
- **Robustesse** : lorsque la modalité structurée est absente à 100 %, toutes les fusions (**0.747** à **0.854**) restent **en dessous du texte seul (`0.881`)**.
- **Ablation et correction de Holm** : à partir de `fusion_late`, seuls `sans structuré` (`Δ = -0.1031`, `p_holm = 0.01562`) et `sans skill_match` (`Δ = -0.0527`, `p_holm = 0.01562`) demeurent significatifs après Holm.
- **Explicabilité et limites** : l'EMAP nul sur `fusion_late` (`Δ = 0.0000`) est attendu par construction (architecture strictement additive en logits). Sur `fusion_concat`, le sanity check révèle une corrélation de Spearman modérée (`IG = 0.4645`), discutée comme limite. L'ensemble des résultats porte sur une cible synthétique et **225 CV de test** : ils ne démontrent aucune performance sur de vrais recrutements.

---

## 1. Données, contexte et correction du bug de masquage

### 1.1 Jeu de données et modalités

D'après `MODEL_CARD.md`, le corpus principal comporte **1 500 CV synthétiques anonymisés** (après dédoublonnage), répartis sans fuite par `candidate_id` :

| Split | Candidats | Taux de positifs |
|---|---:|---:|
| `train` | 1 050 | 50,1 % |
| `val` | 225 | 44,0 % |
| `test` | 225 | 57,3 % |

Deux modalités alignées sont exploitées :

- **Texte** : CV en anglais, en minuscules, transformés par `TF-IDF (max_features=5000, n-grams 1-2) + TruncatedSVD (64 dim)` ajustés uniquement sur `train` et sauvegardés dans `data/processed/text_pipeline.joblib`.
- **Structuré** : 5 variables — `years_experience`, `degree_level` (`none`, `bachelor`, `master`, `phd`), `test_score` (imputé à `65` si manquant), `has_test` (`0`/`1`), `skill_match`.

Aucune donnée personnelle réelle (PII) n'est présente dans ce jeu synthétique.

### 1.2 Bug de masquage identifié et corrigé

Dans la première version du chargement de données, le masque de modalité `mask_struct` était indexé sur la présence du score de test (`has_test`). Lorsqu'un candidat ne disposait pas de `test_score` (`has_test = 0`), l'intégralité du vecteur structuré (incluant `years_experience`, `degree_level` et `skill_match`) était mise à zéro et remplacée par le jeton `absent_struct`.

La correction restreint `mask_struct` à la **finitude** des variables structurées (`test_score` manquant restant imputé et signalé par la variable d'entrée `has_test = 0`). L'impact immédiat sur le test a été majeur : l'AUC de `unimodal_struct` est passée de **0.955** à **0.985**.

<div class="page-break"></div>

## 2. Protocole d'évaluation rigoureuse (`reports/task5/A/`)

### 2.1 Résultats globaux et intervalles de confiance bootstrap

Chaque modèle neuronal a été évalué sur **10 graines (`0..9`)**, complété par une baseline linéaire `logreg_struct` (`C = 0.2123`, `6` paramètres). Les intervalles de confiance à 95 % reposent sur un bootstrap stratifié de **2 000 rééchantillonnages** (`seuil = 0.5`).

| Modèle | Graines | Paramètres | AUC | AUC IC 95 % | F1 macro | F1 IC 95 % | Accuracy | Acc IC 95 % | ECE | Brier |
|---|---:|---:|---|---|---|---|---|---|---:|---:|
| `fusion_concat` | 10 | 67 075 | 0.981 ± 0.002 | [0.965, 0.993] | 0.922 ± 0.007 | [0.893, 0.951] | 0.924 ± 0.007 | [0.896, 0.952] | 0.0363 | 0.0496 |
| `fusion_gmu` | 10 | 100 099 | 0.981 ± 0.003 | [0.966, 0.993] | 0.921 ± 0.012 | [0.892, 0.950] | 0.923 ± 0.011 | [0.895, 0.951] | 0.0269 | 0.0478 |
| `fusion_late` | 10 | 34 308 | 0.983 ± 0.001 | [0.968, 0.994] | 0.926 ± 0.008 | [0.896, 0.956] | 0.928 ± 0.008 | [0.898, 0.957] | 0.0379 | 0.0478 |
| **`unimodal_struct`** | 10 | 4 673 | **0.985 ± 0.001** | [0.971, 0.995] | **0.937 ± 0.005** | [0.908, 0.966] | **0.939 ± 0.005** | [0.910, 0.967] | **0.0248** | **0.0439** |
| `unimodal_text` | 10 | 8 449 | 0.881 ± 0.003 | [0.835, 0.922] | 0.801 ± 0.011 | [0.751, 0.850] | 0.805 ± 0.010 | [0.757, 0.853] | 0.0619 | 0.1356 |
| `logreg_struct` | 1 | 6 | 0.984 ± 0.000 | [0.970, 0.995] | 0.936 ± 0.000 | [0.904, 0.968] | 0.938 ± 0.000 | [0.907, 0.969] | 0.0612 | 0.0510 |

**Constat central** : sur données propres, **aucune stratégie de fusion n'améliore l'AUC** par rapport aux données structurées seules. `unimodal_struct` est le meilleur modèle sur le jeu de test (`0.985 ± 0.001`), suivi immédiatement de la régression logistique à 6 paramètres (`0.984`). La cause est structurelle : la cible synthétique `label` est calculée directement à partir des variables structurées et de `skill_match` (lui-même extrait du texte) plus un bruit gaussien.

### 2.2 Résultats par classe (probabilités moyennées, test)

| Modèle | Classe | Précision | Rappel | F1 | Support |
|---|---:|---:|---:|---:|---:|
| `fusion_concat` | 0 | 0.9255 | 0.9062 | 0.9158 | 96 |
| `fusion_concat` | 1 | 0.9313 | 0.9457 | 0.9385 | 129 |
| `fusion_gmu` | 0 | 0.9158 | 0.9062 | 0.9110 | 96 |
| `fusion_gmu` | 1 | 0.9308 | 0.9380 | 0.9344 | 129 |
| `fusion_late` | 0 | 0.9158 | 0.9062 | 0.9110 | 96 |
| `fusion_late` | 1 | 0.9308 | 0.9380 | 0.9344 | 129 |
| `unimodal_struct` | 0 | 0.9271 | 0.9271 | 0.9271 | 96 |
| `unimodal_struct` | 1 | 0.9457 | 0.9457 | 0.9457 | 129 |
| `unimodal_text` | 0 | 0.8132 | 0.7708 | 0.7914 | 96 |
| `unimodal_text` | 1 | 0.8358 | 0.8682 | 0.8517 | 129 |
| `logreg_struct` | 0 | 0.9271 | 0.9271 | 0.9271 | 96 |
| `logreg_struct` | 1 | 0.9457 | 0.9457 | 0.9457 | 129 |

![Matrices de confusion sur le split test](reports/task5/A/plots/confusion_matrices.png)
*Figure 1 — Matrices de confusion des 5 modèles neuronaux et de la baseline `logreg_struct` sur le split test (`n = 225`, probabilités moyennées sur les graines).*

<div class="page-break"></div>

![Courbes ROC sur le split test](reports/task5/A/plots/roc_curves.png)
*Figure 2 — Courbes ROC comparant les 5 modèles neuronaux et `logreg_struct` sur le split test.*

![Courbes Précision-Rappel sur le split test](reports/task5/A/plots/pr_curves.png)
*Figure 3 — Courbes Précision-Rappel sur le split test (`n = 225`).*

![Diagramme de fiabilité](reports/task5/A/plots/reliability_diagram.png)
*Figure 4 — Diagramme de fiabilité (calibration sur 10 intervalles) sur le split test. `unimodal_struct` (`ECE = 0.0248`) et `fusion_gmu` (`ECE = 0.0269`) présentent la meilleure calibration.*

### 2.3 Tests statistiques (McNemar et Wilcoxon, correction de Holm)

Les modèles de référence sont sélectionnés **strictement sur l'AUC de validation** : meilleure fusion = `fusion_late` (`0.9716`), meilleur unimodal = `unimodal_struct` (`0.9707`).

| Comparaison | Modèle A | Modèle B | Test | `n` | `n10` | `n01` | Statistique | `p-value` | `p-holm` | Signif. (0,05) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Meilleure fusion vs meilleur unimodal | `fusion_late` | `unimodal_struct` | McNemar | 225 | 1 | 6 | 2.2857 | 0.12500 | 0.25000 | Non |
| Meilleure fusion vs meilleur unimodal | `fusion_late` | `unimodal_struct` | Wilcoxon AUC | 10 | - | - | 1.0 | 0.00391 | **0.00781** | **Oui** |
| Meilleure fusion vs fusion concat | `fusion_late` | `fusion_concat` | McNemar | 225 | 2 | 3 | 0.0 | 1.00000 | 1.00000 | Non |
| Meilleure fusion vs fusion concat | `fusion_late` | `fusion_concat` | Wilcoxon AUC | 10 | - | - | 10.0 | 0.08398 | 0.08398 | Non |

Le test apparié de Wilcoxon sur les 10 graines confirme un écart statistiquement significatif en faveur de `unimodal_struct` par rapport à `fusion_late` (`p_holm = 0.00781`). Entre `fusion_late` et `fusion_concat`, aucune différence significative n'est observée.

### 2.4 Analyse par sous-groupes et analyse d'erreurs

Pour `fusion_concat` sur le test (`reports/task5/A/subgroups.csv`) :

| Attribut | Sous-groupe | Effectif | Positifs | AUC | Taux sélection | TPR | FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `gender` | F | 104 | 63 | 0.9814 | 0.6058 | 0.9365 | 0.0976 |
| `gender` | M | 121 | 66 | 0.9810 | 0.5289 | 0.9091 | 0.0727 |
| `category` | `accounting` | 41 | 25 | 0.9525 | 0.6585 | 0.9200 | 0.2500 |
| `category` | `data_science` | 60 | 31 | 0.9800 | 0.4833 | 0.9032 | 0.0345 |
| `category` | `hr` | 71 | 39 | 0.9960 | 0.5352 | 0.9487 | 0.0312 |
| `category` | `web_dev` | 53 | 34 | 0.9752 | 0.6226 | 0.9118 | 0.1053 |
| `degree_level` | `none` | 35 | 15 | 0.9933 | 0.4000 | 0.8667 | 0.0500 |
| `degree_level` | `bachelor` | 92 | 46 | 0.9920 | 0.4674 | 0.9348 | 0.0000 |
| `degree_level` | `master` | 70 | 47 | 0.9713 | 0.7000 | 0.9362 | 0.2174 |
| `degree_level` | `phd` | 28 | 21 | 0.9252 | 0.7500 | 0.9048 | 0.2857 |
| `has_test` | `0` (absent) | 37 | 27 | 1.0000 | 0.7027 | 0.9630 | 0.0000 |
| `has_test` | `1` (présent) | 188 | 102 | 0.9772 | 0.5372 | 0.9118 | 0.0930 |

L'analyse d'erreurs de référence (`fusion_late`, `reports/task5/A/summary.json`) recense **19 erreurs sur 225** (`11` faux positifs et `8` faux négatifs). Le taux de désaccord entre `unimodal_text` et `unimodal_struct` passe de **18,22 %** sur l'ensemble du test à **42,11 %** sur les erreurs.

<div class="page-break"></div>

## 3. Optimisation des hyperparamètres (`reports/task5/B/` et `configs/best/`)

### 3.1 Protocole et nombre réel d'essais Optuna

L'optimisation repose sur Optuna (`TPESampler` et `MedianPruner`) avec pour objectif l'AUC moyenne de **validation** sur les graines `0` et `1` (le split test n'est jamais consulté). Deux processus ont tourné en parallèle sur la base `optuna.db`, portant le **nombre réel d'essais** au-delà du budget initial de 30 pour les 5 modèles neuronaux :

| Modèle | Essais totaux | Complétés | Élagués | Meilleur essai | Meilleure AUC val (graines 0–1) | Fichier |
|---|---:|---:|---:|---:|---:|---|
| `unimodal_text` | **52** | 24 | 28 | 5 | 0.894621 | `configs/best/unimodal_text.yaml` |
| `unimodal_struct` | **53** | 31 | 21 | 43 | 0.971781 | `configs/best/unimodal_struct.yaml` |
| `fusion_concat` | **57** | 37 | 20 | 31 | 0.973024 | `configs/best/fusion_concat.yaml` |
| `fusion_late` | **58** | 25 | 33 | 38 | 0.972663 | `configs/best/fusion_late.yaml` |
| `fusion_gmu` | **56** | 41 | 15 | 36 | 0.972743 | `configs/best/fusion_gmu.yaml` |
| `logreg_struct` | **30** | 30 | 0 | 10 | 0.971340 | `configs/best/logreg_struct.yaml` |

### 3.2 Meilleurs hyperparamètres retenus (`configs/best/*.yaml`)

| Modèle | `d` | `batch_size` | `lr` | `lr_fusion` | `enc_drop` | `head_drop` | `mod_drop` | `aux_w` | `weight_decay` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unimodal_text` | 64 | 64 | 0.00266 | 0.00266 | 0.4744 | 0.4828 | 0.0 | 0.0 | 5.76e-5 |
| `unimodal_struct` | 64 | 64 | 0.00206 | 0.00206 | 0.1492 | 0.1173 | 0.0 | 0.0 | 1.79e-5 |
| `fusion_concat` | 128 | 32 | 0.00279 | 0.000361 | 0.4435 | 0.0463 | 0.2595 | 0.00523 | 0.00312 |
| `fusion_late` | 128 | 64 | 0.00831 | 0.000470 | 0.1921 | 0.1392 | 0.0433 | 0.0161 | 0.000819 |
| `fusion_gmu` | 128 | 16 | 0.00434 | 0.00678 | 0.4038 | 0.1539 | 0.2236 | 0.2830 | 0.00368 |

Pour `logreg_struct`, l'hyperparamètre optimal de régularisation est `C = 0.21233` (`max_iter = 1000`, `best_val_auc = 0.97134`).

![Historique d'optimisation fusion_concat](reports/task5/B/fusion_concat_history.png)
*Figure 5 — Historique d'optimisation Optuna de `fusion_concat` (57 essais).*

![Importance des hyperparamètres fusion_concat](reports/task5/B/fusion_concat_importance.png)
*Figure 6 — Importance des hyperparamètres estimée pour `fusion_concat`.*

![Historique d'optimisation fusion_late](reports/task5/B/fusion_late_history.png)
*Figure 7 — Historique d'optimisation Optuna de `fusion_late` (58 essais).*

![Importance des hyperparamètres fusion_gmu](reports/task5/B/fusion_gmu_importance.png)
*Figure 8 — Importance des hyperparamètres estimée pour `fusion_gmu`.*

<div class="page-break"></div>

## 4. Étude d'ablation (`reports/task5/C/`)

La base de l'ablation est la meilleure fusion sur la **validation** : `fusion_late` (`0.9716`, contre `0.9715` pour `fusion_concat` et `0.9700` pour `fusion_gmu`). Chaque variante ne modifie qu'un seul composant à la fois sur les 10 graines (`0..9`), avec test apparié de Wilcoxon et **correction de Holm** sur les 8 comparaisons.

| Configuration | AUC moy ± é.-t. | Écart vs complet | `p-value` Wilcoxon | `p-value` Holm | Signif. Holm (0,05) |
|---|---|---:|---:|---:|---|
| `complet (fusion_late)` | 0.983 ± 0.001 | 0.0000 | - | - | - |
| `sans texte` | 0.985 ± 0.001 | +0.0020 | 0.00977 | 0.05859 | Non |
| `sans structuré` | 0.879 ± 0.003 | **-0.1031** | 0.00195 | **0.01562** | **Oui** |
| `fusion -> concat` | 0.983 ± 0.001 | +0.0007 | 0.55664 | 1.00000 | Non |
| `fusion -> GMU` | 0.982 ± 0.002 | -0.0006 | 0.43164 | 1.00000 | Non |
| `modality_dropout=0` | 0.984 ± 0.001 | +0.0013 | 0.01953 | 0.09766 | Non |
| `aux_loss_weight=0` | 0.983 ± 0.001 | +0.0001 | 0.68359 | 1.00000 | Non |
| `sans augmentation` | 0.982 ± 0.001 | -0.0002 | 0.49219 | 1.00000 | Non |
| `sans skill_match` | 0.930 ± 0.003 | **-0.0527** | 0.00195 | **0.01562** | **Oui** |

> *Note — encodeurs figés vs affinés : non applicable (TF-IDF+SVD).*

**Interprétation statistique rigoureuse** : après correction de Holm, **seules deux ablations restent statistiquement significatives** : la suppression de la modalité structurée (`-0.1031`, `p_holm = 0.01562`) et la suppression de `skill_match` (`-0.0527`, `p_holm = 0.01562`). Les légères hausses observées pour `sans texte` (`+0.0020`, `p_holm = 0.05859`) et `modality_dropout=0` (`+0.0013`, `p_holm = 0.09766`) **ne sont plus significatives après correction de Holm**.

<div class="page-break"></div>

## 5. Robustesse (`reports/task5/D/`)

Les tests de robustesse évaluent les 5 modèles optimisés (moyenne sur les 10 graines, graine fixe `42` pour les perturbations).

### 5.1 Modalité absente (0, 25, 50 et 100 %)

| Modalité absente | Taux | `fusion_concat` | `fusion_gmu` | `fusion_late` | `unimodal_struct` | `unimodal_text` |
|---|---:|---:|---:|---:|---:|---:|
| `text` | 0 % | 0.9808 | 0.9809 | 0.9825 | 0.9849 | 0.8806 |
| `text` | 25 % | 0.9810 | 0.9815 | 0.9817 | 0.9849 | 0.8291 |
| `text` | 50 % | 0.9817 | 0.9818 | 0.9846 | 0.9849 | 0.7609 |
| `text` | 100 % | 0.9837 | 0.9833 | 0.9849 | 0.9849 | 0.5000 |
| `struct` | 0 % | 0.9808 | 0.9809 | 0.9825 | 0.9849 | 0.8806 |
| `struct` | 25 % | 0.9469 | 0.9575 | 0.9481 | 0.9266 | 0.8806 |
| `struct` | 50 % | 0.9109 | 0.9347 | 0.9064 | 0.8348 | 0.8806 |
| `struct` | **100 %** | **0.7820** | **0.8542** | **0.7471** | 0.5000 | **0.8806** |

**Point clé** : si le texte disparaît à 100 %, les 3 fusions restent stables (`0.983–0.985`). En revanche, lorsque la modalité structurée disparaît à **100 %**, **toutes les fusions (`0.747` à `0.854`) restent nettement en dessous du texte seul (`0.881`)**. `fusion_gmu` est la fusion qui résiste le mieux (`0.854 ± 0.021`).

![Absence de texte](reports/task5/D/missing_text.png)
*Figure 9 — Évolution de l'AUC selon la fraction de texte masquée (0 à 100 %).*

![Absence de structuré](reports/task5/D/missing_struct.png)
*Figure 10 — Évolution de l'AUC selon la fraction de données structurées masquée (0 à 100 %).*

### 5.2 Perturbations texte et structuré

- **Fautes de frappe (30 % des mots)** : `unimodal_text` recule de `0.881` à `0.793`, tandis que les fusions demeurent quasi inchangées (`fusion_concat = 0.9794`, `fusion_gmu = 0.9804`, `fusion_late = 0.9821`).
- **Troncature (90 % en fin de CV)** : `unimodal_text` chute à `0.5485`, alors que les fusions restent à `0.9805–0.9824`.
- **Bruit gaussien sur le structuré (`σ = 3.0`)** : `unimodal_struct` chute à `0.6836` ; `fusion_gmu` résiste le mieux parmi les fusions (`0.7424`, contre `0.6910` pour `fusion_concat` et `0.6943` pour `fusion_late`).
- **Valeurs aberrantes (`30 %` à `±5σ`)** : `unimodal_struct` tombe à `0.7608`, `fusion_concat` à `0.7609`, `fusion_late` à `0.7627`, et `fusion_gmu` conserve `0.8052`.

![Perturbations fautes de frappe](reports/task5/D/text_typos.png)
*Figure 11 — Robustesse aux fautes de frappe (0 à 30 % des mots, ré-encodage via `text_pipeline.joblib`).*

![Perturbations bruit structuré](reports/task5/D/struct_noise.png)
*Figure 12 — Robustesse au bruit gaussien croissant sur les variables structurées.*

<div class="page-break"></div>

![Perturbations troncature](reports/task5/D/text_truncation.png)
*Figure 13 — Robustesse à la troncature en fin de CV.*

![Perturbations valeurs aberrantes](reports/task5/D/struct_outliers.png)
*Figure 14 — Robustesse aux valeurs aberrantes (`±5σ`) sur le structuré.*

### 5.3 Incohérence inter-modalités

En associant le texte d'un candidat aux variables structurées d'un autre (dérangement déterministe, `109` désaccords entre `unimodal_text` et `unimodal_struct`) :

| Modèle | AUC propre | AUC vs `y_text` | AUC vs `y_struct` | Confiance propre | Confiance incoh. | `Δ` conf. | Suit texte | Suit structuré |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fusion_concat` | 0.9812 | 0.5633 | 0.9837 | 0.9191 | 0.9142 | -0.0049 | 4,59 % | **95,41 %** |
| `fusion_late` | 0.9834 | 0.5571 | 0.9835 | 0.9313 | 0.9237 | -0.0076 | 4,59 % | **95,41 %** |
| `fusion_gmu` | 0.9823 | 0.5813 | 0.9841 | 0.9203 | 0.9143 | -0.0060 | 6,42 % | **93,58 %** |

Les trois fusions suivent très majoritairement la modalité structurée (`93,6 %` à `95,4 %`), avec une baisse minime de confiance moyenne.

### 5.4 Décalage de distribution : leave-one-category-out (3 graines)

Pour chaque catégorie tenue à l'écart, `TF-IDF+SVD` est réajusté strictement sur les 3 autres catégories et chaque modèle est réentraîné sur **3 graines (`0, 1, 2`)**.

| Catégorie exclue | `n_test` | `fusion_concat` | `fusion_gmu` | `fusion_late` | `unimodal_struct` | `unimodal_text` |
|---|---:|---:|---:|---:|---:|---:|
| `accounting` | 41 | 0.9417 ± 0.0052 | 0.9567 ± 0.0063 | 0.9558 ± 0.0038 | 0.9667 ± 0.0104 | 0.4967 ± 0.0118 |
| `data_science` | 60 | 0.9855 ± 0.0033 | 0.9822 ± 0.0051 | 0.9848 ± 0.0006 | 0.9811 ± 0.0029 | 0.7627 ± 0.0078 |
| `hr` | 71 | 0.9941 ± 0.0017 | 0.9949 ± 0.0023 | 0.9963 ± 0.0005 | 0.9957 ± 0.0012 | 0.6744 ± 0.0128 |
| `web_dev` | 53 | 0.9752 ± 0.0082 | 0.9690 ± 0.0123 | 0.9768 ± 0.0031 | 0.9752 ± 0.0056 | 0.5346 ± 0.0063 |

![AUC leave-one-category-out](reports/task5/D/loco_auc.png)
*Figure 15 — Généralisation hors distribution en leave-one-category-out (3 graines, TF-IDF+SVD réajusté sur 3 catégories).*

<div class="page-break"></div>

## 6. Explicabilité multimodale (`reports/task5/E/`)

L'analyse d'explicabilité a été menée à la fois sur `fusion_late` (meilleure fusion sur validation, dans `reports/task5/E/`) et sur **`fusion_concat`** (modèle final retenu par sélection multicritère, dans `reports/task5/E/fusion_concat/`).

### 6.1 Valeurs de Shapley exactes des deux modalités

| Modèle | Niveau | Groupe | `n` | `φ_text` moy. | `φ_struct` moy. | `|φ_text|` moy. | `|φ_struct|` moy. |
|---|---|---|---:|---:|---:|---:|---:|
| `fusion_late` | global | tous | 225 | +0.0275 | +0.0524 | 0.1134 | **0.3841** |
| `fusion_late` | classe | 0 | 96 | -0.0194 | -0.3595 | 0.1153 | 0.3899 |
| `fusion_late` | classe | 1 | 129 | +0.0624 | +0.3588 | 0.1120 | 0.3798 |
| `fusion_concat` | global | tous | 225 | +0.0082 | +0.0624 | 0.0697 | **0.3766** |
| `fusion_concat` | classe | 0 | 96 | -0.0353 | -0.3429 | 0.0739 | 0.3644 |
| `fusion_concat` | classe | 1 | 129 | +0.0406 | +0.3641 | 0.0667 | 0.3857 |

Dans les deux architectures, la contribution absolue moyenne du structuré est environ **3,4 à 5,4 fois** supérieure à celle du texte.

![Shapley fusion_concat](reports/task5/E/fusion_concat/shapley_summary.png)
*Figure 16 — Contributions de Shapley exactes (`|φ|`) de `fusion_concat` globalement, par classe et par catégorie.*

### 6.2 Projection additive EMAP (Hessel et Lee 2020)

Calculée sur les **50 625 paires (`225 × 225`)** texte/structuré du split test :

| Modèle | AUC originale | AUC EMAP | `Δ` AUC | Ratio variance interaction | Diff. abs. logit moy. |
|---|---:|---:|---:|---:|---:|
| `fusion_late` | 0.9834 | 0.9834 | 0.0000 | 0.0000 | 0.0000 |
| `fusion_concat` | 0.9819 | 0.9825 | +0.0006 | 0.0005 | 0.0862 |

**Mise en garde méthodologique** : l'écart EMAP nul sur `fusion_late` est une conséquence mathématique directe de son architecture strictement additive en logits ; **ce n'est pas une découverte empirique**. Sur `fusion_concat`, la variance d'interaction reste quasi nulle (`0.0005`).

![EMAP fusion_concat](reports/task5/E/fusion_concat/emap_comparison.png)
*Figure 17 — Comparaison des scores originaux et projetés EMAP pour `fusion_concat` (50 625 paires).*

### 6.3 Importance des variables structurées et fidélité

| Variable | `|IG|` (`fusion_late`) | Perm. AUC (`fusion_late`) | `|IG|` (`fusion_concat`) | Perm. AUC (`fusion_concat`) |
|---|---:|---:|---:|---:|
| `skill_match` | 3.8748 | 0.2884 ± 0.0182 | **3.2273** | **0.2858 ± 0.0189** |
| `years_experience` | 2.0267 | 0.0739 ± 0.0093 | 1.6941 | 0.0721 ± 0.0097 |
| `degree_idx` | 1.7963 | 0.0443 ± 0.0058 | 1.5049 | 0.0420 ± 0.0057 |
| `test_filled` | 1.6051 | 0.0563 ± 0.0119 | 1.3880 | 0.0572 ± 0.0123 |
| `has_test` | 0.1421 | 0.0007 ± 0.0006 | 0.1323 | -0.0003 ± 0.0003 |

![Importance structurée fusion_concat](reports/task5/E/fusion_concat/struct_importance.png)
*Figure 18 — Importance des 5 variables structurées pour `fusion_concat` (Integrated Gradients et permutation).*

<div class="page-break"></div>

![Fidélité structuré fusion_concat](reports/task5/E/fusion_concat/faithfulness_struct.png)
*Figure 19 — Courbes de suppression et d'insertion sur le structuré (`fusion_concat`). À 20 % supprimés, la probabilité cible chute de `0.9191` à `0.6352` (contre `0.8279` en aléatoire).*

![Fidélité texte fusion_concat](reports/task5/E/fusion_concat/faithfulness_text.png)
*Figure 20 — Courbes de suppression et d'insertion sur les mots du CV par occlusion (`fusion_concat`). À 20 % supprimés, la probabilité cible passe de `0.8991` à `0.8078` (contre `0.8994` en aléatoire).*

### 6.4 Sanity check (randomisation des poids) — limite importante

| Modèle | Spearman `IG` global | Spearman `|IG|` | Spearman Shapley texte | Spearman Shapley structuré |
|---|---:|---:|---:|---:|
| `fusion_late` | -0.0892 | 0.5599 | 0.0440 | 0.0643 |
| `fusion_concat` | **0.4645** | 0.3362 | 0.0396 | 0.2729 |

**Discussion critique** : pour `fusion_late`, les corrélations de Spearman sur les attributions signées sont proches de zéro (bon passage du sanity check). En revanche, pour `fusion_concat`, la corrélation de Spearman sur `IG` global atteint **0.4645** (et `0.2729` sur Shapley structuré). Cela constitue une **limite d'interprétabilité** : la combinaison d'une référence fixe à zéro et d'un réseau `ReLU` simple à 5 entrées standardisées conserve une empreinte structurelle liée à la géométrie des entrées (multiplication entrée × gradient) même après randomisation des poids. Les explications locales doivent donc être lues comme des **indications exploratoires** et non comme une preuve causale.

![Galerie d'explications fusion_concat](reports/task5/E/fusion_concat/gallery.png)
*Figure 21 — Galerie d'explications locales pour `fusion_concat` (3 exemples bien classés et 3 mal classés, top mots occlus et IG structuré côte à côte ; version interactive : `reports/task5/E/fusion_concat/gallery.html`).*

<div class="page-break"></div>

## 7. Choix du modèle final et limites (`reports/task5/F/`)

### 7.1 Sélection multicritère fixée avant calcul

Les critères et leurs poids ont été figés **avant** tout calcul, en excluant le split test du score :

| Critère | Poids | Sens |
|---|---:|---|
| `val_auc_mean` | 0.45 | maximiser |
| `val_robustness` | 0.25 | maximiser |
| `val_ece` | 0.15 | minimiser |
| `latency_p95_ms` | 0.10 | minimiser |
| `size_mb` | 0.05 | minimiser |

| Modèle | AUC val | AUC test | Robustesse val | ECE val | p50 (ms) | p95 (ms) | Taille (Mo) | Paramètres | Score (val) |
|---|---|---|---|---|---|---|---|---:|---:|
| **`fusion_concat`** | 0.9715 ± 0.0018 | 0.9808 ± 0.0016 | 0.8688 | 0.0281 | 1.109 | 1.638 | 0.262 | 67 075 | **0.8302** |
| `fusion_late` | 0.9716 ± 0.0013 | 0.9825 ± 0.0012 | 0.8640 | 0.0397 | 1.152 | 1.480 | 0.138 | 34 308 | 0.7835 |
| `unimodal_struct` | 0.9707 ± 0.0012 | **0.9849 ± 0.0008** | 0.7553 | 0.0344 | 0.157 | 0.205 | 0.022 | 4 673 | 0.7086 |
| `fusion_gmu` | 0.9700 ± 0.0024 | 0.9809 ± 0.0028 | 0.8882 | 0.0520 | 1.190 | 1.592 | 0.389 | 100 099 | 0.7080 |
| `unimodal_text` | 0.8944 ± 0.0021 | 0.8806 ± 0.0028 | 0.7629 | 0.0545 | 0.772 | 1.004 | 0.036 | 8 449 | 0.1067 |

`fusion_concat` est retenu avec le meilleur score agrégé (**0.8302**) ; la graine `2` (`models/fusion_concat/seed_2.pt`, `best_val_auc = 0.9750`, maximum sur la validation) est enregistrée dans le registre MLflow (`projet6-preselection`, version `1`, run `49dc284079e448579bb1d745a3fefd64`).

**Compromis explicite** : `fusion_concat` est environ **8× plus lent** en `p95` (`1.638 ms` contre `0.205 ms`) et **12× plus lourd** (`0.262 Mo` contre `0.022 Mo`) que `unimodal_struct`, et obtient une AUC inférieure sur données propres. Ce choix dépend directement de la pondération accordée à la robustesse (`0.25`) et à l'ECE (`0.15`) : une application privilégiant la simplicité, la vitesse ou l'AUC sur données propres privilégierait `unimodal_struct` ou `logreg_struct`.

### 7.2 Limites globales

1. **Cible synthétique (circularité)** : le label étant généré à partir des variables structurées et de `skill_match`, les performances mesurées ne démontrent aucune efficacité sur de vrais recrutements.
2. **Faible taille du jeu de test** : **225 CV de test** ; les sous-groupes (`phd`: 28, `none`: 35, `has_test=0`: 37) présentent une incertitude élevée.
3. **Absence de données réelles** : aucun résultat n'est validé sur des candidatures humaines réelles ni sur un pipeline de recrutement en production.
4. **Encodeur texte figé** : TF-IDF+SVD perd fortement en performance hors distribution (`0.497–0.763` en leave-one-category-out).

<div class="page-break"></div>

## Annexe — Model Card (`MODEL_CARD.md`)

- **Modèle retenu** : `fusion_concat` (`models/fusion_concat/seed_2.pt`, `best_val_auc = 0.9750`, registre MLflow `projet6-preselection` v1, run `49dc284079e448579bb1d745a3fefd64`).
- **Usage prévu** : aide à la décision pédagogique / prototype de recherche avec relecture humaine et explications locales.
- **Usages interdits** : aucune décision de recrutement automatique (système à haut risque au titre de l'AI Act) ; interdit en production RH réelle sans données réelles labellisées, audit d'équité complet, consentement éclairé et validation juridique.
- **Données** : 1 500 CV synthétiques (`train=1050`, `val=225`, `test=225`), aucune PII réelle.
- **Performances test `fusion_concat`** : AUC `0.981 ± 0.002` (IC 95 % `[0.965, 0.993]`), F1 macro `0.922 ± 0.007`, Accuracy `0.924 ± 0.007`, ECE `0.0363`, Brier `0.0496`.
- **Risques et biais** :
  - `gender` n'entre pas dans la génération de la cible synthétique ; l'écart de taux de sélection observé (`0.6058` F vs `0.5289` M) reflète la distribution du split test.
  - FPR plus élevé pour `phd` (`0.2857`), `master` (`0.2174`) et `accounting` (`0.2500`) au seuil fixe `0.5`.
  - Risque d'automatisation excessive : usage strictement consultatif avec traçabilité DVC/MLflow.
