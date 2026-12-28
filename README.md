# Projet 6 — Assistant de présélection de candidatures (Tâche 3)

Pipeline DataOps : texte (CV) + données structurées. DVC + Pandera + pytest + GitHub Actions + MLflow.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
# entraînement multimodal, Optuna et phase B de la Tâche 5
pip install -r requirements-fusion.txt
```
## Récupérer les données
```bash
git clone <url-du-depot> && cd projet6
dvc pull            # après configuration du remote (voir ci-dessous)
```
Remote DVC (une fois par le propriétaire) :
`dvc remote add -d storage <gdrive://ID | chemin partagé | s3://bucket>` puis `dvc push`.
Kaggle (optionnel) : placer `Resume.csv` dans `data/raw/kaggle/`, `dvc add data/raw/kaggle`, `use_kaggle: true`.

## Exécuter
```bash
dvc repro           # ou : make pipeline   (seules les étapes impactées sont rejouées)
make ci             # version rapide (params_ci.yaml), sans DVC
pytest -q ; ruff check .
mlflow ui           # suivi des expériences
```
## Échec contrôlé (démo)
Mettre `split.inject_leak: true` dans `configs/params.yaml`, puis `dvc repro` : `validate_final` s'arrête (fuite train/test).

## Structure
`configs/` paramètres · `src/` ingestion, validation, preprocessing, alignment, fusion, evaluation · `tests/` · `dvc.yaml` · `DATA_CARD.md` · `reports/` stats par étape.

## Tâche 5 — Phase A
L'évaluation statistique des checkpoints T4 (sans réentraînement) se lance avec :
```bash
python -m src.eval_stats
# ou, après configuration des dépendances DVC :
dvc repro eval_stats
```
Les métriques, comparaisons de McNemar, erreurs et diagrammes sont écrits dans `reports/task5_a/`.

## Tâche 5 — Phase B
L'optimisation Optuna (TPE + MedianPruner) applique le même budget à chaque modèle et utilise uniquement la validation :
```bash
python -m src.optimize
# ou : dvc repro optimize
```
Le budget et l'espace de recherche sont définis dans `configs/params.yaml` sous `search`. Chaque essai et ses entraînements par graine sont tracés dans MLflow; les résultats sont dans `reports/task5_b/`.

## Tâche 5 — Phase C
Les ablations partent de la meilleure GMU choisie sur validation et ne changent qu'un composant à la fois :
```bash
python -m src.ablation
# ou : dvc repro ablation
```
Les résultats validation par graine, écarts et graphique sont écrits dans `reports/task5_c/`.

## Tâche 5 — Phase D
La robustesse réentraîne sur train/validation les candidats retenus par Optuna, puis mesure les corruptions sur le test sans les utiliser pour sélectionner un modèle :
```bash
python -m src.robustness
# ou : dvc repro robustness
```
Les courbes et métriques sont dans `reports/task5_d/`; les checkpoints dédiés sont conservés dans `models/task5_d/`.

## Tâche 5 — Phase E
Les explications sont calculées sur le checkpoint GMU graine 0, retenu par validation :
```bash
python -m src.explain
# ou : dvc repro explain
```
Les sorties vont dans `reports/task5_e/` : Shapley par modalité, projection EMAP sur des paires croisées échantillonnées, Integrated Gradients sur les composantes textuelles, SHAP exact sur cinq variables tabulaires, courbes de suppression, contrôle par réinitialisation de la tête et galerie d'exemples. Le TF-IDF/SVD ne conserve pas les tokens; les attributions IG sont donc au niveau des composantes de l'embedding, pas des mots.

## Tâche 5 — Phase F
`python -m src.finalize` choisit le candidat selon l'AUC validation Optuna, mesure p50/p95 et la taille du checkpoint, puis inscrit le modèle dans le registre MLflow. La model card et les mesures sont écrites dans `reports/task5_f/`. Le modèle retenu est un prototype sur cible synthétique et n'est pas destiné à des décisions réelles.

## Livrables de remise Tâche 5
Le rapport PDF de 10–15 pages est construit à partir des sorties A–F par `python scripts/build_task5_report.py` ou `dvc repro task5_report` (dépendance `requirements-docs.txt`). Le PDF de remise est `reports/task5_report.pdf`; la sortie suivie par DVC est `reports/generated/task5_report.pdf`. Le script minuté de démonstration de 7 minutes est dans `docs/demo_task5.md`. Le tag Git `task5` identifie l'état complet de remise.

## Tâche 6 — API et conteneurisation
L'API FastAPI charge le modèle `gmu` (`projet6-task5-final-gmu`) via l'alias MLflow `champion`, ainsi que les artefacts de prétraitement (`TF-IDF`, `TruncatedSVD`, `scaler`) enregistrés sur le même run MLflow. Aucun fichier `data/processed/*.csv` n'est requis au moment du service.

Les modalités `text` et `structured` sont toutes deux facultatives (au moins une est requise). L'API applique les masques de modalité correspondants et signale les modalités utilisées/absentes dans la réponse.

### Obtenir le modèle depuis un clone propre
Un clone Git frais ne contient pas `mlruns/` ni `data/processed/` (ignorés par Git). Pour obtenir les données, le modèle `projet6-task5-final-gmu@champion` et son bundle de prétraitement sans aucun fichier externe :
1. **Reproduction rapide (données + GMU graine 0 + registre MLflow)** :
   ```powershell
   pip install -r requirements.txt -r requirements-fusion.txt
   python scripts/bootstrap_champion.py
   ```
2. **Pipeline complet (Optuna, 6 graines, ablations, robustesse, XAI)** : `dvc repro` (ou `dvc pull` si un remote DVC est configuré).

```powershell
pip install -r requirements-task6.txt
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Routes disponibles : `/health`, `/model-info`, `/predict`, `/metrics` (format Prometheus) et `/monitoring` (résumé de dérive). Documentation interactive : `http://127.0.0.1:8000/docs`.

Exemple de requête :
```json
{
  "text": "Profil professionnel ...",
  "structured": {
    "years_experience": 5,
    "degree_level": "master",
    "test_score": 82,
    "skill_match": 4
  }
}
```

Pour un démarrage conteneurisé, avec Docker Desktop démarré et l’alias MLflow `champion` disponible :
```powershell
docker compose up --build
```
L’API est sur `http://localhost:8000`, la démo sur `http://localhost:8501` et MLflow sur `http://localhost:5000`.

Scénario de dérive local : démarrer l’API puis exécuter `python scripts/simulate_drift.py`. Le script envoie 30 profils synthétiques décalés; après 20 requêtes, `/monitoring` signale les champs dont la moyenne s’éloigne d’au moins 0,5 écart-type train. Un écart de taux de score absent ou de classe prédite d’au moins 0,15 déclenche aussi une alerte. La fenêtre est gardée en mémoire, ne stocke pas le texte et se vide au redémarrage.
