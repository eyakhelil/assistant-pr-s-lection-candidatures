# Projet 6 — Assistant de présélection de candidatures (Tâche 3)

Pipeline DataOps : texte (CV) + données structurées. DVC + Pandera + pytest + GitHub Actions + MLflow.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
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
