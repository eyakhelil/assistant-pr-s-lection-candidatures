# Model Card — Projet 6 : GMU Multimodale (`projet6-task5-final-gmu`)

## 1. Identification
- **Nom du modèle** : `gmu` (Gated Multimodal Unit, checkpoint `models/task5_d/robust_gmu_seed0.pt`)
- **Registre MLflow** : `projet6-task5-final-gmu` (alias `champion`)
- **Taille du checkpoint** : `124,3 Kio` (`127 325` octets)
- **Bundle associé** : `preprocess/preprocess.joblib` (`TfidfVectorizer`, `TruncatedSVD` 64d, `scaler` train, échantillon de référence `train_emb_sample` pour le calcul de dérive MMD)

## 2. Règle de sélection (validation uniquement)
Retenu si l'AUC validation de `gmu` est à moins de `0,005` du meilleur modèle **et** si elle résiste mieux en validation aux données structurées manquantes :
- Classement validation Optuna (`reports/task5_b`, 15 essais × 2 graines `[0, 1]`) : `concat = 0,9775`, **`gmu = 0,9767`** (écart = `0,0008 <= 0,005`), `gmu_noaux = 0,9763`, `late = 0,9762`, `struct_only = 0,9760`, `text_only = 0,9227`.
- AUC validation avec modalité structurée manquante : **`gmu = 0,9064`** > `concat = 0,8775`.

## 3. Performances sur le test figé (`225` cas, `6` graines `[0..5]`)
| Modèle | AUC test (moy. ± é.-t.) | IC 95 % bootstrap | F1 macro | ECE (10 intervalles) |
|---|---:|---:|---:|---:|
| `struct_only` | `0,9865 ± 0,0007` | `[0,9731, 0,9965]` | `0,9461` | `0,0503` |
| `concat` | `0,9837 ± 0,0015` | `[0,9689, 0,9948]` | `0,9347` | `0,0328` |
| **`gmu`** | **`0,9823 ± 0,0017`** | `[0,9660, 0,9945]` | `0,9369` | **`0,0319`** |
| `gmu_noaux` | `0,9823 ± 0,0013` | `[0,9661, 0,9944]` | `0,9324` | `0,0357` |
| `late` | `0,9806 ± 0,0009` | `[0,9636, 0,9931]` | `0,9361` | `0,0762` |
| `text_only` | `0,9042 ± 0,0014` | `[0,8639, 0,9386]` | `0,8220` | `0,0607` |

- **Tests appariés (6 graines)** :
  - Wilcoxon sur les 6 AUC de test : `gmu` vs `struct_only` → `Δ = -0,0042`, `p = 0,0312` (**favorise `struct_only`**) ; `gmu` vs `concat` → `Δ = -0,0015`, `p = 0,1250` (non significatif).
  - McNemar par graine sur les décisions binaires : `p >= 0,25` (aucune différence significative).

## 4. Robustesse et explicabilité (`reports/task5_d`, `reports/task5_e`)
- **Modalité structurée absente (100 %)** : AUC `gmu = 0,8881` (vs `0,5000` pour `struct_only`).
- **Texte absent / fautes / troncature** : AUC `gmu` stable (`0,9852` / `0,9848` / `0,9827`).
- **Valeurs tabulaires aberrantes (±6 écarts-types, 100 %)** : chute de l'AUC `gmu` à **`0,6406`**.
- **Paires texte/structuré incohérentes (100 %)** : chute à **`0,5679`** (gate moyen `0,2938`, ne détectant pas l'incohérence).
- **Explicabilité (`seed 0`)** : Shapley modalité `|logit|` structuré = `3,536` vs texte = `0,685` ; variable dominante = `skill_match` (`|SHAP| = 2,953`). La suppression ordonnée IG sur les 64 composantes texte ne dégrade pas l'AUC (`0,9836 -> 0,9868` à 25 % vs `0,9847` aléatoire).

## 5. Latence et débit
- **PyTorch CPU local (batch 1)** : `p50 = 0,337 ms`, `p95 = 0,485 ms` (`batch 32` : `0,015 ms` / exemple).
- **API HTTP FastAPI (200 req, concurrence 4)** : débit **`181,29 req/s`**, `p50 = 21,039 ms`, `p95 = 27,002 ms`.

## 6. Limites et usage prévu
Prototype pédagogique sur cible synthétique circulaire : **ne pas utiliser pour des décisions réelles de recrutement**.
