# Plan des Diapositives & Script de Démonstration Vidéo — Tâche 6

---

## Partie A — Plan des diapositives (12 slides)

1. **Titre & contexte** : Assistant de présélection multimodal (CV + structuré) — passage du prototype T5 au système MLOps T6.
2. **Architecture globale** : Schéma Mermaid complet (DVC → Optuna/PyTorch → MLflow → FastAPI/Docker → Prometheus/Grafana → Retrain & CI/CD).
3. **Corrections méthodologiques (Phase 1)** : `skill_match` mot entier `\b...\b`, empreinte des données dans Optuna, 6 graines, Wilcoxon apparié.
4. **Résultats d'évaluation & sélection** : Tableau `task5_a` (6 graines) — `struct_only` `0,9865` vs `gmu` `0,9823` (`p=0,0312` Wilcoxon), rétention de `gmu` sur critère de validation + résilience (`0,9064` sans structuré).
5. **Robustesse & explicabilité** : Courbes `missing_structured` (`0,8881`), chute sur outliers (`0,6406`) et paires incohérentes (`0,5679`), SHAP vs suppression aléatoire, 64 composantes IG.
6. **Packaging MLflow & parité prétraitement** : `preprocess.joblib` (`TF-IDF`, `SVD`, `scaler`) stocké dans MLflow, suppression de la dépendance à `data/processed` dans l'API.
7. **API FastAPI & Docker** : Modalités facultatives (`text` / `structured`), masques, erreurs `422` comptées, benchmark (`181,29 req/s`, `p50=21,0 ms`, `p95=27,0 ms`).
8. **CI/CD GitHub Actions** : `ruff` → `bootstrap_champion.py` → `pytest -q` (22 tests) → `docker build` & smoke tests → GHCR/deploy sur `main`.
9. **Observabilité Prometheus & Grafana** : Métriques `/metrics` (latence histogramme, erreurs, CPU/RAM) et dashboard provisionné.
10. **Détection de dérive progressive** : MMD² texte, shift structuré, taux de prédictions ; preuve sans dérive (`0` alerte) puis déclenchement progressif.
11. **Réentraînement contrôlé (`retrain.py`)** : Comparaison champion/challenger avec marge statistique (`2 × std` = `0,0035`) bloquant le bruit inter-graines.
12. **Limites, risques & conformité** : Cible synthétique circulaire, loi tunisienne 2004-63 (INPDP), RGPD (art. 22, DPIA), AI Act (haut risque) et perspectives.

---

## Partie B — Script minuté de la vidéo de démonstration (5–6 minutes)

### 0:00–0:45 — Introduction et reproductibilité
- **À l'écran** : `README.md` (schéma Mermaid) et terminal.
- **Narration** : « Voici notre pipeline MLOps de présélection de candidatures. Depuis un clone Git vierge, `scripts/bootstrap_champion.py` génère les données, entraîne le modèle GMU et enregistre le modèle + son prétraitement (`TF-IDF`, `SVD` 64d, `scaler`) sous l'alias `champion` dans MLflow. »

### 0:45–1:45 — Lancement de la stack Docker Compose
- **À l'écran** : `docker compose up -d` puis `http://localhost:8000/docs` et `http://localhost:8501`.
- **Narration** : « Avec `docker compose up`, cinq services démarrent : MLflow, l'API FastAPI, la démo Streamlit, Prometheus et Grafana. »
- **Action** : Envoyer sur `/predict` une requête complète, une requête sans texte, puis une requête sans données structurées ; montrer `modalities_used` et `missing_modalities`.

### 1:45–2:45 — Tests, benchmark et CI/CD GitHub Actions
- **À l'écran** : exécution `pytest -q`, `python scripts/benchmark_api.py`, puis page GitHub Actions verte (`corrections-t5-t6`).
- **Narration** : « Les 22 tests vérifient notamment la parité stricte entre entraînement et inférence et la non-régression du modèle MLflow. Le benchmark mesure 181 req/s pour une latence p95 de 27 ms. Sur GitHub Actions, chaque push lance le lint, le bootstrap, les tests et le smoke test Docker. »

### 2:45–4:15 — Monitoring Prometheus/Grafana et dérive progressive
- **À l'écran** : `http://localhost:9090/targets`, `http://localhost:3000` (dashboard Grafana), puis `python scripts/simulate_drift.py`.
- **Narration** : « Prometheus scrape `/metrics` toutes les 10 secondes et alimente notre tableau de bord Grafana. Nous envoyons d'abord 25 profils sans dérive : aucune alerte. Puis une dérive progressive déclenche successivement `text_embedding_drift` (MMD²), `predicted_positive_rate` et les décalages structurés. »

### 4:15–5:15 — Boucle de réentraînement et conclusion
- **À l'écran** : `python scripts/retrain.py` et `docs/architecture_and_risks.md`.
- **Narration** : « Le script de réentraînement compare champion et challenger et n'autorise la promotion que si le gain dépasse 2 écarts-types inter-graines (`~0,0035`). Enfin, nous rappelons les limites : cible synthétique, `struct_only` supérieur sur données propres, et nécessité d'une mise en conformité INPDP / RGPD / AI Act avant tout usage réel. »
