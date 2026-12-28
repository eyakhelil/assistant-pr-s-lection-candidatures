# Rapport Final — Projet 6 (Tâche 6 : Déploiement, Monitoring et MLOps)

> **Statut** : Brouillon complet (format cible 25–35 pages hors annexes à l'export PDF).  
> **Note** : Tous les chiffres présentés proviennent exclusivement des fichiers de résultats du dépôt (`reports/`).  
> **[À COMPLÉTER]** : Répartition détaillée du travail au sein du binôme (Section 1.3).

---

## 1. Introduction et contexte du projet
### 1.1 Problématique métier et périmètre multimodal
Le projet vise à concevoir un prototype de système de présélection de candidatures combinant deux modalités hétérogènes :
- **Texte libre** : contenu du CV (compétences techniques, parcours, expériences rédigées).
- **Variables structurées** : années d'expérience (`years_experience`), niveau de diplôme (`degree_level`), score de test technique (`test_score`, optionnel avec indicateur `has_test`) et correspondance de compétences (`skill_match`).

### 1.2 Objectifs de la Tâche 6 par rapport aux Tâches 3–5
Si les tâches 3 à 5 ont établi le pipeline de données (DVC, Pandera), l'entraînement multimodal (PyTorch, GMU) et l'évaluation statistique/XAI, la Tâche 6 transforme ce prototype en un service industrialisable :
1. Correction des biais techniques identifiés en Tâche 5 (correspondance exacte des compétences, versioning d'études Optuna, évaluation des modèles optimisés sur 6 graines, tests statistiques appariés, alignement de dimensionnalité à 64 composantes).
2. Packaging du prétraitement (`TF-IDF`, `TruncatedSVD`, `scaler`) avec le modèle `champion` dans MLflow.
3. Exposition via une API FastAPI tolérant l'absence de l'une ou l'autre modalité, conteneurisée avec Docker.
4. Mise en place d'une chaîne CI/CD (GitHub Actions), d'une observabilité complète (Prometheus + Grafana), d'une détection de dérive multimodale et d'une boucle de réentraînement contrôlée.

### 1.3 Répartition du travail du binôme
> **[À COMPLÉTER PAR LE BINÔME]**  
> - Membre 1 : …  
> - Membre 2 : …

---

## 2. Données, qualité et corrections méthodologiques (Phase 1)
### 2.1 Jeu de données et séparation (`reports/stats_validate_final.json`)
- **Volume total** : `1 515` CV synthétiques générés, ramenés à `1 500` après dédoublonnage par empreinte (`0,99 %` de rejet).
- **Découpage stratifié par candidat** :
  - `train` : `1 050` cas (`70 %`), taux positif = `0,480`, genre `F: 0,517 / M: 0,483`.
  - `val` : `225` cas (`15 %`), taux positif = `0,427`, genre `M: 0,511 / F: 0,489`.
  - `test` : `225` cas (`15 %`), taux positif = `0,547`, genre `M: 0,538 / F: 0,462`.
- **Taux de `test_score` manquant** : `14,4 %` (`has_test = 0`).

### 2.2 Correction de `skill_match` (`src/preprocessing/build_structured.py`)
L'ancienne implémentation utilisait `s in t`, provoquant des faux positifs sur sous-chaînes (ex. `"excel"` détecté dans `"excellent"`). Elle a été remplacée par une expression régulière à frontières de mot (`\b{re.escape(s)}\b`), couverte par le test unitaire `tests/test_build_structured.py`.

### 2.3 Orchestration DVC complète (`dvc.yaml`)
Les étapes `train` (`src/train.py`) et `evaluate` (`src/evaluate.py`) ont été intégrées dans `dvc.yaml`, et `eval_stats` a été raccordée aux checkpoints optimisés (`models/task5_d/`).

---

## 3. Optimisation, évaluation statistique et sélection du modèle
### 3.1 Optimisation Optuna (`reports/task5_b/summary.md`)
Chaque étude Optuna intègre désormais une empreinte SHA-256 des données (`data_version_hash`), garantissant qu'aucun essai obsolète n'est réutilisé. Budget uniforme : `15` essais par modèle sur `2` graines fixes (`[0, 1]`), avec élagage `MedianPruner`, sur la validation uniquement :
- `concat` : `0,9775` (6 complets, 9 élagués)
- **`gmu`** : **`0,9767`** (12 complets, 3 élagués — `d=64`, `hidden=64`, `dropout=0,162`, `modality_dropout=0,079`, `aux_loss_weight=0,248`)
- `gmu_noaux` : `0,9763` (11 complets, 4 élagués)
- `late` : `0,9762` (11 complets, 4 élagués)
- `struct_only` : `0,9760` (11 complets, 4 élagués)
- `text_only` : `0,9227` (11 complets, 4 élagués)

### 3.2 Évaluation sur le test figé sur 6 graines (`reports/task5_a/summary.md`)
| Modèle | AUC moyenne ± é.-t. | IC 95 % bootstrap | AP | F1 macro | ECE |
|---|---:|---:|---:|---:|---:|
| `text_only` | `0,9042 ± 0,0014` | `[0,8639, 0,9386]` | `0,9122` | `0,8220` | `0,0607` |
| `struct_only` | `0,9865 ± 0,0007` | `[0,9731, 0,9965]` | `0,9881` | `0,9461` | `0,0503` |
| `concat` | `0,9837 ± 0,0015` | `[0,9689, 0,9948]` | `0,9862` | `0,9347` | `0,0328` |
| `late` | `0,9806 ± 0,0009` | `[0,9636, 0,9931]` | `0,9830` | `0,9361` | `0,0762` |
| **`gmu`** | **`0,9823 ± 0,0017`** | `[0,9660, 0,9945]` | `0,9845` | `0,9369` | **`0,0319`** |
| `gmu_noaux` | `0,9823 ± 0,0013` | `[0,9661, 0,9944]` | `0,9847` | `0,9324` | `0,0357` |

- **Wilcoxon apparié sur les 6 AUC par graine** :
  - `gmu` vs `struct_only` : `Δ = -0,0042`, `p = 0,0312` (**favorise `struct_only`**).
  - `gmu` vs `concat` : `Δ = -0,0015`, `p = 0,1250` (non significatif).
- **McNemar exact bilatéral par graine** : `p >= 0,25` (pas de différence significative sur les décisions binaires).
- **Complément Wilcoxon par exemple (`|p - y|`)** : favorise `gmu` sur `5/6` graines face à `struct_only` grâce à une meilleure calibration probabiliste (`ECE = 0,0319` vs `0,0503`).

### 3.3 Ablations (`reports/task5_c/summary.md`, 6 graines en validation)
`full_gmu` obtient `0,9746 ± 0,0013`. Le retrait du gate (`no_gmu_gate`) descend légèrement à `0,9742 ± 0,0019` (`-0,0004`), tandis que `text_only` chute à `0,9180 ± 0,0034` (`-0,0566`).

### 3.4 Robustesse et explicabilité (`reports/task5_d`, `reports/task5_e`)
- **Robustesse** : `gmu` résiste à l'absence de texte (`0,9852`), aux fautes (`0,9848`), à la troncature (`0,9827`) et à l'absence totale de modalité structurée (`0,8881` sur test, `0,9064` en validation vs `0,8775` pour `concat`). En revanche, elle s'effondre face aux valeurs aberrantes (`0,6406`) et aux paires incohérentes (`0,5679`, gate moyen `0,2938`).
- **Explicabilité (graine 0, 64 composantes)** : Shapley modalité `|logit|` structuré = `3,536` vs texte = `0,685`. SHAP tabulaire place `skill_match` en tête (`2,953`). La suppression ordonnée SHAP structurée chute de `0,9836` à `0,8256` (25 %) et `0,7668` (50 %) contre `0,9073` et `0,8899` en suppression aléatoire ; à l'inverse, l'IG textuel ne dépasse pas la référence aléatoire (`0,9868` vs `0,9847` à 25 %).

### 3.5 Règle de finalisation (`src/finalize.py`)
`gmu` respecte le double critère sur validation (`0,9767` à `0,0008 <= 0,005` de `concat`, et meilleure résistance sans structuré `0,9064 > 0,8775`). Elle est enregistrée dans MLflow sous `projet6-task5-final-gmu` avec l'alias `champion`.

---

## 4. Architecture de service, API et conteneurisation (Phase 2)
### 4.1 Partage du prétraitement et registre MLflow
`src/preprocessing/inference_prep.py` centralise le nettoyage et l'encodage texte/structuré. `finalize.py` (et `scripts/bootstrap_champion.py` pour un clone vierge) enregistre `preprocess/preprocess.joblib` dans le même run MLflow que le modèle PyTorch. L'API ne lit aucun fichier `data/processed/*.csv` au démarrage.

### 4.2 Contrat d'API (`src/api/main.py`)
- `POST /predict` accepte `text` et `structured` de manière facultative (au moins un requis), applique les masques `1.0` / `0.0` et retourne `modalities_used` et `missing_modalities`.
- Les erreurs de validation HTTP `422` sont comptabilisées dans `inference_errors_total` sur `/metrics`.
- `tests/test_api.py` valide la parité stricte entraînement/inférence (`atol=1e-5`) et la non-régression du modèle MLflow face au checkpoint PyTorch (`< 1e-6`).

### 4.3 Conteneurisation Docker et performances HTTP
- `.dockerignore` et `Dockerfile` (multi-stage `python:3.12-slim` + `torch==2.5.1+cpu` + `scikit-learn==1.5.2`) excluent `data/` et `mlruns/` de l'image.
- **Benchmark (`scripts/benchmark_api.py`, 200 requêtes, concurrence 4)** : débit **`181,29 req/s`**, latence **`p50 = 21,039 ms`**, **`p95 = 27,002 ms`**.

---

## 5. CI/CD, Observabilité et Maintenance Continue (Phase 3)
### 5.1 GitHub Actions (`.github/workflows/ci-cd.yml`)
Pipeline automatisé sur `corrections-t5-t6` et `main` :
1. `test-and-bootstrap` : `ruff check`, `python scripts/bootstrap_champion.py`, `pytest -q`.
2. `docker-build-and-smoke` : build de l'image et tests réels sur `/health` et `/predict` (complet, sans texte, sans structuré).
3. `publish-ghcr` et `deploy` : réservés exclusivement à `main`.

### 5.2 Prometheus et Grafana (`docker-compose.yml`, `monitoring/`)
- `/metrics` expose `inference_requests_total`, `inference_errors_total`, l'histogramme `inference_latency_seconds_bucket`, `process_cpu_seconds_total` et `process_resident_memory_bytes`.
- Tableau de bord Grafana provisionné automatiquement (`monitoring/grafana/dashboards/projet6_api.json`).

### 5.3 Détection de dérive multimodale (`scripts/simulate_drift.py`)
- **Sans dérive (25 requêtes train)** : `status = "ok"`, `alerts = []`, `text_mmd = 0,0`.
- **Dérive progressive (60 requêtes)** : déclenchement séquentiel de `text_embedding_drift` (step 6, fenêtre 31), `predicted_positive_rate` (step 8, fenêtre 33), `mean_shift:years_experience` (step 19), `mean_shift:skill_match` (step 23) et `mean_shift:test_score` (step 44).

### 5.4 Boucle de réentraînement (`scripts/retrain.py`)
Le challenger n'est promu `champion` que si son gain d'AUC dépasse `2 × écart-type` inter-graines (`0,003496` issu de `reports/task5_a/metrics.json`). Lors de l'essai de validation, un gain de `+0,00056` (`0,9841` vs `0,9836`) a correctement été bloqué (`promoted: false`).

---

## 6. Risques, limites et conformité juridique
*(Voir détail complet dans `docs/architecture_and_risks.md` : circularité de la cible, supériorité de `struct_only` sur données propres, fragilité aux outliers/incohérences, loi tunisienne n° 2004-63 / INPDP, RGPD art. 5/6/22/35 et AI Act UE 2024/1689 Annexe III.)*

---

## 7. Conclusion et perspectives
Le système démontre une chaîne MLOps complète, reproductible depuis un clone vierge et observable en temps réel. Les prochaines étapes indispensables avant tout usage réel portent sur l'acquisition de données réelles labellisées de façon indépendante, l'utilisation d'embeddings sémantiques pré-entraînés (`minilm`) et un audit complet d'équité et de conformité INPDP/RGPD.
