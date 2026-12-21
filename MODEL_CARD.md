# Model Card — Projet 6 : Assistant multimodal de présélection de candidatures

## 1. Identité du modèle retenu
- **Modèle sélectionné** : `fusion_concat` (score multicritère sur validation : `0.8302`).
- **Registre MLflow** : `projet6-preselection` (version `1`, run `49dc284079e448579bb1d745a3fefd64`).
- **Configuration optimale** : `configs/best/fusion_concat.yaml` (`d=128`, `batch_size=32`, `lr=0.00279`, `lr_fusion=0.000361`, `encoder_dropout=0.4435`, `head_dropout=0.0463`, `modality_dropout=0.2595`, `aux_loss_weight=0.00523`, `weight_decay=0.00312`).
- **Point de contrôle enregistré** : `models/fusion_concat/seed_2.pt` (67 075 paramètres, `0.262 Mo`).
- **Latence CPU (batch=1, 500 répétitions, TF-IDF+SVD inclus)** : `p50 = 1.109 ms`, `p95 = 1.638 ms`.

## 2. Usage prévu
- **Aide à la décision** pour le tri et la priorisation de candidatures en contexte **pédagogique / prototype de recherche**.
- Fournit un score probabiliste entre `0` et `1` accompagné d'explications locales (occlusion de mots sur le texte, Integrated Gradients sur les variables structurées) afin d'être relu par un humain.

## 3. Usages interdits
- **Aucune décision de recrutement automatique** sans supervision humaine significative (système classé à haut risque au titre du règlement européen sur l'IA / AI Act).
- **Interdit en production RH réelle** sur de vrais candidats sans collecte de données réelles labellisées, audit d'équité complet, consentement éclairé et validation juridique.
- **Interdit pour filtrer, rejeter ou classer définitivement** des personnes sur des critères protégés ou proxy.

## 4. Données
- **Source principale** : 1 500 CV **synthétiques** anonymisés (après dédoublonnage), répartis par `candidate_id` en :
  - `train` : 1 050 candidats (50,1 % positifs)
  - `val` : 225 candidats (44,0 % positifs)
  - `test` : 225 candidats (57,3 % positifs)
- **Modalité texte** : CV en anglais, minuscules, vectorisés par `TF-IDF (max_features=5000, n-grams 1-2) + TruncatedSVD (64 dim)` ajustés uniquement sur `train` (`data/processed/text_pipeline.joblib`).
- **Modalité structurée** : `years_experience`, `degree_level` (`none`/`bachelor`/`master`/`phd`), `test_score` (imputé à `65` si manquant), `has_test`, `skill_match`.
- **Aucune donnée personnelle réelle (PII)** dans le jeu synthétique. Voir `DATA_CARD.md` pour plus de détails.

## 5. Critères de sélection (fixés avant le calcul)
La sélection est effectuée **strictement sur la validation** et les contraintes système (le split test est affiché à titre informatif uniquement) :

| Critère | Poids | Sens |
|---|---:|---|
| `val_auc_mean` | 0.45 | maximiser |
| `val_robustness` | 0.25 | maximiser |
| `val_ece` | 0.15 | minimiser |
| `latency_p95_ms` | 0.10 | minimiser |
| `size_mb` | 0.05 | minimiser |

## 6. Performances globales (10 graines `0..9`)

| Modèle | AUC val | AUC test | Robustesse val | ECE val | p50 (ms) | p95 (ms) | Taille (Mo) | Paramètres | Score (val) |
|---|---|---|---|---|---|---|---|---:|---:|
| **`fusion_concat`** | 0.9715 ± 0.0018 | 0.9808 ± 0.0016 | 0.8688 | 0.0281 | 1.109 | 1.638 | 0.262 | 67 075 | **0.8302** |
| `fusion_late` | 0.9716 ± 0.0013 | 0.9825 ± 0.0012 | 0.8640 | 0.0397 | 1.152 | 1.480 | 0.138 | 34 308 | 0.7835 |
| `unimodal_struct` | 0.9707 ± 0.0012 | 0.9849 ± 0.0008 | 0.7553 | 0.0344 | 0.157 | 0.205 | 0.022 | 4 673 | 0.7086 |
| `fusion_gmu` | 0.9700 ± 0.0024 | 0.9809 ± 0.0028 | 0.8882 | 0.0520 | 1.190 | 1.592 | 0.389 | 100 099 | 0.7080 |
| `unimodal_text` | 0.8944 ± 0.0021 | 0.8806 ± 0.0028 | 0.7629 | 0.0545 | 0.772 | 1.004 | 0.036 | 8 449 | 0.1067 |

Sur le split test (`bootstrap` 2 000 rééchantillonnages), `fusion_concat` obtient :
- **AUC** : `0.981 ± 0.002` (IC 95 % `[0.965, 0.993]`)
- **F1 macro** : `0.922 ± 0.007` (IC 95 % `[0.893, 0.951]`)
- **Accuracy** : `0.924 ± 0.007` (IC 95 % `[0.896, 0.952]`)
- **ECE test** : `0.0363` ; **Brier** : `0.0496`.

Baseline linéaire `logreg_struct` (`C=0.2123`, 6 paramètres) : AUC test `0.984`, F1 macro `0.936`.

## 7. Performances par sous-groupe (`fusion_concat`, test)

| Attribut | Sous-groupe | Effectif | Positifs | AUC | Taux de sélection | TPR | FPR |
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
| `has_test` | `0` (test absent) | 37 | 27 | 1.0000 | 0.7027 | 0.9630 | 0.0000 |
| `has_test` | `1` (test présent) | 188 | 102 | 0.9772 | 0.5372 | 0.9118 | 0.0930 |

## 8. Robustesse (`reports/task5/D/`)
- **Modalité absente à 100 %** : si le texte manque, `fusion_concat` conserve une AUC de `0.984` ; si le structuré manque, elle chute à `0.782` (contre `0.854` pour `fusion_gmu` et `0.747` pour `fusion_late`).
- **Fautes de frappe (30 %) et troncature (90 %)** : `fusion_concat` reste stable (`0.979` et `0.982`), car elle s'appuie principalement sur le structuré.
- **Bruit gaussien (`σ=3.0`) et valeurs aberrantes (30 % à `±5σ`) sur le structuré** : dégradation à `0.691` et `0.761`.
- **Incohérence texte ↔ structuré** (109 désaccords) : `fusion_concat` suit le structuré dans `95,4 %` des cas (baisse légère de confiance `-0.0049`).
- **Leave-one-category-out** (TF-IDF+SVD réajusté sur 3 catégories) : AUC `0.942` (`accounting`), `0.975` (`web_dev`), `0.986` (`data_science`), `0.994` (`hr`), contre `0.497–0.763` pour `unimodal_text`.

## 9. Limites principales
- **Cible synthétique (circularité)** : `label` est généré par une sigmoïde linéaire sur les variables structurées + `skill_match` + bruit gaussien. Les scores élevés reflètent l'apprentissage de cette règle synthétique et **ne prouvent aucune performance sur de vrais recrutements**.
- **Dominance du structuré** : l'ablation et les valeurs de Shapley confirment que le modèle dépend surtout de `skill_match`, `years_experience`, `degree_idx` et `test_score`.
- **Encodeur texte figé** : TF-IDF+SVD ne capture pas la sémantique fine et se dégrade hors distribution (d'où la note `encodeurs figés vs affinés : non applicable (TF-IDF+SVD)`).
- **Taille du jeu de test** : `n=225` candidats ; les sous-groupes (`phd`: 28, `none`: 35, `has_test=0`: 37) ont des effectifs faibles.

## 10. Risques et biais
- **Équité de genre** : `gender` n'entre pas dans la génération de la cible synthétique ; l'écart de taux de sélection observé (`0.606` F vs `0.529` M) reflète la distribution aléatoire du split test (60,6 % vs 54,5 % de positifs réels), mais doit être surveillé en continu sur des données réelles.
- **Écart de FPR par diplôme et catégorie** : FPR plus élevé pour `phd` (`0.286`), `master` (`0.217`) et `accounting` (`0.250`), lié à la prévalence élevée de positifs et au seuil fixe `0.5`.
- **Risque d'automatisation excessive** : l'utilisateur humain pourrait suivre aveuglément une recommandation biaisée ou erronée ; l'usage doit rester consultatif avec traçabilité MLflow/DVC.
