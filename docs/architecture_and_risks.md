# Architecture, Analyse des Risques et Données Personnelles — Projet 6

## 1. Architecture technique

```mermaid
flowchart TB
  subgraph Ingestion["Ingestion & Validation"]
    S1["generate_synthetic.py / ingest_resumes.py"] --> S2["validate_raw.py (Pandera)"]
    S2 --> S3["clean_text.py & build_structured.py (regex mot entier)"]
    S3 --> S4["align.py & split.py (70/15/15)"]
    S4 --> S5["validate_final.py (fuite, PII, qualité)"]
    S5 --> S6["embed.py (TF-IDF + SVD 64d, train-only)"]
  end

  subgraph Modeling["Entraînement, Optimisation & Évaluation"]
    S6 --> M1["train.py / optimize.py (Optuna 15 essais x 2 graines)"]
    M1 --> M2["robustness.py & ablation.py (6 graines)"]
    M2 --> M3["eval_stats.py (Bootstrap IC95, McNemar, Wilcoxon)"]
    M3 --> M4["explain.py (Shapley, EMAP, IG, SHAP, random_deletion)"]
    M4 --> M5["finalize.py -> MLflow (projet6-task5-final-gmu@champion)"]
  end

  subgraph Production["Service & Observabilité"]
    M5 --> P1["FastAPI (/health, /predict, /metrics, /monitoring)"]
    P1 --> P2["Streamlit Demo (:8501)"]
    P1 --> P3["Prometheus (:9090) -> Grafana (:3000)"]
    P1 -. "Dérive (MMD texte, shift structuré, prédictions)" .-> P4["scripts/retrain.py"]
    P4 -. "Promotion si gain > 2*std" .-> M5
  end
```

---

## 2. Limites techniques et scientifiques constatées

1. **GMU significativement inférieure à `struct_only` sur données propres** :
   - Sur le test figé (`225` cas, `6` graines), `struct_only` obtient `0,9865 ± 0,0007` contre `0,9823 ± 0,0017` pour `gmu`.
   - Le test de Wilcoxon apparié sur les 6 AUC par graine donne `Δ = -0,0042`, `p = 0,0312` en faveur de `struct_only`.
   - `gmu` n'est retenue que pour sa meilleure calibration (`ECE = 0,0319` vs `0,0503`) et sa résilience lorsque la modalité structurée manque (`0,9064` en validation vs `0,8775` pour `concat`, et `0,8881` sur test à 100 % d'absence vs `0,5000` pour `struct_only`).
2. **Circularité de la cible synthétique** :
   - La cible `label` est générée par une formule logistique explicite sur `years_experience`, `degree_level`, `test_score` et `skill_match` (`configs/params.yaml`). Les scores élevés reflètent l'apprentissage de cette règle et ne prouvent aucune validité pour un recrutement réel.
3. **Faible informativité du texte (TF-IDF/SVD 64 composantes)** :
   - `text_only` plafonne à `0,9042 ± 0,0014` en test (`0,9227` en validation Optuna).
   - Dans `explain.py`, la suppression ordonnée par Integrated Gradients sur les 64 composantes texte ne fait pas baisser l'AUC (`0,9836 → 0,9868` à 25 % vs `0,9847` en suppression aléatoire), et l'attribution moyenne `|logit|` reste dominée par la modalité structurée (`3,536` vs `0,685`).
4. **Fragilité aux valeurs aberrantes et aux paires incohérentes** :
   - À `100 %` de valeurs tabulaires aberrantes (`±6` écarts-types), l'AUC de `gmu` chute à `0,6406`.
   - À `100 %` de paires texte/structuré permutées (incohérentes), l'AUC chute à `0,5679` et le gate moyen reste à `0,2938` (ne signale pas l'incohérence).

---

## 3. Matrice des risques

| Risque | Gravité | Probabilité | Mesure en place | Action complémentaire requise |
|---|---|---|---|---|
| **Biais discriminatoire** (genre, âge implicite, parcours) | Critique | Élevée sur données réelles | `gender` exclu des entrées et suivi dans `stats_validate_final.json` | Audit d'équité par sous-groupes (TPR/FPR) sur données réelles avant toute mise en production |
| **Décision automatisée sans recours** | Critique | Moyenne | Score présenté comme aide à la décision (`warning` sur `/model-info`) | Validation humaine obligatoire (AI Act Annexe III) et explication individuelle |
| **Fuite de PII dans les logs / monitoring** | Élevée | Faible | Texte brut non stocké en mémoire (`privacy` sur `/monitoring`), `test_pii.py` | Purge/chiffrement des journaux HTTP, politique de rétention définie |
| **Valeurs aberrantes / paires incohérentes** | Élevée | Moyenne | Bornes Pydantic strictes (`ge=0, le=50`), détection de dérive `/monitoring` | Rejet ou revue manuelle en cas d'incohérence CV/déclaratif |
| **Dérive silencieuse en production** | Moyenne | Élevée | Détection MMD² texte, shift structuré, taux de prédictions/manquants | Alerting Grafana + réentraînement contrôlé (`retrain.py` avec marge `2*std`) |

---

## 4. Cadre légal et protection des données personnelles

### Sources officielles de référence
1. **Loi organique tunisienne n° 2004-63 du 27 juillet 2004**, portant sur la protection des données à caractère personnel (Journal Officiel de la République Tunisienne — JORT n° 61 du 30 juillet 2004 ; autorité de contrôle : **INPDP**, Instance Nationale de Protection des Données Personnelles — `https://www.inpdp.nat.tn`).
   - Principes applicables : licéité et loyauté (art. 9–10), finalité explicite et proportionnalité (art. 10–11), consentement exprès et écrit (art. 27, sauf exceptions légales), droit d'accès, de rectification et d'opposition (art. 32–42), sécurité et confidentialité (art. 18–21), déclaration préalable ou autorisation de l'INPDP (art. 7, 15).
2. **Règlement (UE) 2016/679 (RGPD)** du Parlement européen et du Conseil du 27 avril 2016 (`https://eur-lex.europa.eu/eli/reg/2016/679/oj`).
   - Articles clés pour le recrutement : **art. 5** (minimisation, exactitude, limitation de conservation), **art. 6** (base légale), **art. 13–14** (information transparente des candidats), **art. 22** (droit de ne pas faire l'objet d'une décision fondée exclusivement sur un traitement automatisé produisant des effets juridiques), **art. 35** (Analyse d'Impact relative à la Protection des Données — AIPD/DPIA).
3. **Règlement (UE) 2024/1689 (AI Act)** du 13 juin 2024 (`https://eur-lex.europa.eu/eli/reg/2024/1689/oj`), **Annexe III, point 4** : classe explicitement les systèmes d'IA utilisés pour le recrutement et la sélection de personnes physiques (filtrage de candidatures, évaluation de candidats) comme **systèmes d'IA à haut risque**.

### Ce que nous devons vérifier avant tout usage réel (liste de contrôle DPO / conformité)
- [ ] **Déclaration / autorisation INPDP** (loi 2004-63, art. 7 et suivants) si le traitement est opéré en Tunisie ou concerne des résidents tunisiens.
- [ ] **Base légale et recueil du consentement** (art. 27 loi 2004-63 ; art. 6 et 22 RGPD) : informer le candidat de l'usage d'un outil de présélection et garantir une intervention humaine systématique.
- [ ] **Transferts transfrontaliers** (art. 50–52 loi 2004-63 ; chapitre V RGPD) : vérifier la localisation du serveur MLflow, des conteneurs Docker et de l'hébergement cloud.
- [ ] **AIPD / DPIA (art. 35 RGPD)** et **gestion des risques AI Act (art. 9–15)** : documenter la gouvernance des données, les métriques d'équité par groupe et la journalisation des décisions.
- [ ] **Durée de conservation et purge** : fixer une durée maximale de conservation des CV et prédictions, et vérifier qu'aucun proxy (reverse proxy / load balancer) ne journalise le corps JSON des requêtes `/predict` contenant du texte de CV.
