# Projet 6 — Assistant de présélection de candidatures

Pipeline MLOps multimodal (texte de CV + données structurées) : **DVC**, **MLflow**, **Optuna**, **PyTorch (GMU)**, **FastAPI**, **Streamlit**, **Docker**, **Prometheus/Grafana** et **GitHub Actions**.

> **Avertissement** : Prototype pédagogique sur données et cible synthétiques. Ne pas utiliser pour des décisions réelles de recrutement sans validation juridique, éthique et métier.

---

## Architecture globale

```mermaid
flowchart LR
  subgraph Data["1. Pipeline Données & Modèles (DVC)"]
    G["generate / ingest"] --> V1["validate_raw (Pandera)"]
    V1 --> C["clean_text & build_structured"]
    C --> A["align & split (70/15/15)"]
    A --> V2["validate_final (fuite, PII, qualité)"]
    V2 --> E["embed (TF-IDF + SVD 64d)"]
    E --> T["train / optimize (Optuna 15x2) / ablation (6 graines)"]
    T --> R["robustness & eval_stats (McNemar, Wilcoxon)"]
    R --> X["explain (SHAP, IG, EMAP) & finalize"]
  end

  subgraph Registry["2. Registre & Artefacts"]
    X --> ML["MLflow Tracking & Registry\nprojet6-task5-final-gmu@champion\n(modèle + preprocess.joblib)"]
  end

  subgraph Serving["3. Serving & Monitoring (Docker Compose)"]
    ML --> API["FastAPI (:8000)\n/health /predict /metrics /monitoring"]
    API --> UI["Streamlit Demo (:8501)"]
    API --> PROM["Prometheus (:9090)"]
    PROM --> GRAF["Grafana (:3000)\nDashboard provisionné"]
  end

  subgraph Retrain["4. Réentraînement & CI/CD"]
    API -. "Dérive détectée\n(MMD texte, shift, prédictions)" .-> RET["scripts/retrain.py\n(marge > 2*std inter-graines)"]
    RET --> ML
    GH["GitHub Actions\nruff -> bootstrap -> pytest -> Docker smoke -> GHCR"] --> API
  end
```

---

## 1. Installation depuis un clone vide

```powershell
git clone https://github.com/eyakhelil/assistant-pr-s-lection-candidatures.git
cd assistant-pr-s-lection-candidatures
python -m venv .venv
.\.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt -r requirements-fusion.txt -r requirements-task6.txt
```

### Obtenir les données et le modèle `champion`
Un clone Git frais ne contient ni `data/` ni `mlruns/`. Deux options reproductibles :
1. **Bootstrap rapide (données + modèle GMU graine 0 + registre MLflow + `preprocess.joblib`)** :
   ```powershell
   python scripts/bootstrap_champion.py
   ```
2. **Pipeline complet DVC** (génération, entraînement 6 modèles × 6 graines, Optuna 15 essais, ablations, robustesse, XAI, finalisation et rapport PDF) :
   ```powershell
   dvc repro
   ```
   *(Ou `dvc pull` si un remote DVC est configuré.)*

---

## 2. Tests et qualité
```powershell
ruff check src tests scripts
pytest -q
```

---

## 3. Lancement (local ou Docker Compose)

### En local
```powershell
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
# Dans un autre terminal :
streamlit run src/api/demo.py
```

### Stack complète conteneurisée (MLflow + API + Démo + Prometheus + Grafana)
```powershell
docker compose up -d --build
```
- **API FastAPI** : `http://localhost:8000/docs` (`/health`, `/model-info`, `/predict`, `/metrics`, `/monitoring`)
- **Démo Streamlit** : `http://localhost:8501`
- **MLflow UI** : `http://localhost:5000`
- **Prometheus** : `http://localhost:9090`
- **Grafana** : `http://localhost:3000` (identifiants par défaut : `admin` / `admin`, tableau de bord *Projet 6 — API Inférence & Ressources*)

Les modalités `text` et `structured` sont toutes deux facultatives sur `/predict` (au moins une requise).

---

## 4. Benchmark, dérive, réentraînement et redéploiement

- **Benchmark HTTP** :
  ```powershell
  python scripts/benchmark_api.py --url http://127.0.0.1:8000 --requests 200 --concurrency 4
  ```
- **Simulation de dérive progressive** (baseline sans dérive puis dérive texte MMD + structuré + modalités manquantes) :
  ```powershell
  python scripts/simulate_drift.py --url http://127.0.0.1:8000 --baseline 25 --drift-steps 60
  ```
- **Boucle de réentraînement champion/challenger** (promotion uniquement si le gain d'AUC dépasse `2 × écart-type` inter-graines ≈ `0,0035`) :
  ```powershell
  python scripts/retrain.py --new-data data/raw/nouvelles_donnees.csv --run-dvc-repro --promote
  ```
- **Redéploiement** : le workflow `.github/workflows/ci-cd.yml` exécute `ruff`, `bootstrap_champion.py`, `pytest -q` et les tests Docker sur chaque push (`main`, `corrections-t5-t6`). La publication sur `ghcr.io` et le webhook de déploiement (`DEPLOY_WEBHOOK_URL`) s'exécutent uniquement sur `main`.

---

## 5. Documentation complémentaire
- [MODEL_CARD.md](MODEL_CARD.md) et [reports/task5_f/MODEL_CARD.md](reports/task5_f/MODEL_CARD.md)
- [DATA_CARD.md](DATA_CARD.md)
- [docs/architecture_and_risks.md](docs/architecture_and_risks.md) (analyse des risques, loi tunisienne n° 2004-63 et RGPD)
- [docs/rapport_t6_brouillon.md](docs/rapport_t6_brouillon.md) (brouillon du rapport final Tâche 6)
- [docs/slides_et_video.md](docs/slides_et_video.md) (plan des diapositives et script vidéo)
