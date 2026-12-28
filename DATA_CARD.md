# Data Card — Projet 6 : Présélection de candidatures

## 1. Sources et licences
| Source | Usage | Licence / remarque |
|---|---|---|
| CV synthétiques (`src/ingestion/generate_synthetic.py`) | Source principale (`1 515` générés, `1 500` après dédoublonnage) | Généré localement, aucune donnée personnelle réelle |
| Kaggle Resume Dataset (`data/raw/kaggle/Resume.csv`, optionnel) | CV textuels (désactivé : `use_kaggle: false`) | Vérifier la licence Kaggle et filtrer toute PII avant usage |

## 2. Volumes et séparation (`reports/stats_validate_final.json`)
- **Total nettoyé** : `1 500` candidats uniques (taux de rejet au nettoyage : `0,99 %` pour `15` doublons).
- **Train** : `1 050` lignes (`70 %`), taux positif = `0,480`, genre `F: 0,517` / `M: 0,483`, catégories équilibrées (`web_dev: 0,266`, `accounting: 0,247`, `hr: 0,247`, `data_science: 0,241`).
- **Validation** : `225` lignes (`15 %`), taux positif = `0,427`, genre `M: 0,511` / `F: 0,489`.
- **Test figé** : `225` lignes (`15 %`), taux positif = `0,547`, genre `M: 0,538` / `F: 0,462`.
- **Valeurs manquantes** : `test_score` absent sur `14,4 %` des lignes (`has_test = 0`), conservé comme modalité partielle.

## 3. Modalités et prétraitement
- **Texte** : CV en anglais, mis en minuscules, longueur `200` à `20 000` caractères, encodé en **TF-IDF** (`max_features=5000`, `ngram_range=(1, 2)`, `min_df=2`) + **TruncatedSVD (64 composantes)** ajustés **uniquement sur `train`**.
- **Structuré** : `years_experience` (0–50), `degree_level` (`none`, `bachelor`, `master`, `phd`), `test_score` (0–100, imputé à `0` après standardisation si absent), `has_test` (0/1), `skill_match` (comptage par mot entier `\b...\b`, 0–8).

## 4. Cible et limite de circularité
`score = sigmoid(0.12*years + 0.5*degree + 0.03*(test-65) + 0.6*(skill_match-2.5) - 1.4 + bruit(0.3))`, `label = (score >= 0.5)`.
- **Circularité** : la cible est directement construite à partir des variables structurées et de `skill_match`. Les performances élevées sur ces variables ne prouvent aucune validité sur un recrutement réel.

## 5. Données personnelles, risques et cadre légal
- **Jeu synthétique** : ne contient pas de données personnelles réelles (`tests/test_pii.py` vérifie l'absence d'e-mails et de téléphones).
- **En cas de déploiement avec de vrais CV** :
  - **Loi organique tunisienne n° 2004-63 du 27 juillet 2004** (protection des données à caractère personnel) et **RGPD (Règlement UE 2016/679)** : consentement / base légale, minimisation, information des candidats, droit d'accès/rectification/opposition, sécurité et limitation de conservation.
  - **Règlement européen sur l'IA (AI Act, UE 2024/1689, Annexe III)** : les systèmes d'aide au recrutement sont classés **à haut risque** (supervision humaine obligatoire, traçabilité, évaluation des biais).
  - **À vérifier avant toute mise en production** : formalités auprès de l'**INPDP** (Tunisie), analyse d'impact (**AIPD/DPIA**), audit d'équité sur `gender` et encadrement des transferts internationaux de données.
