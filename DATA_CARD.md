# Data card — Projet 6 : présélection de candidatures

## Sources et licences
| Source | Usage | Licence / remarque |
|---|---|---|
| CV synthétiques (`generate_synthetic.py`) | source principale | généré par nous, aucune donnée personnelle |
| Kaggle Resume Dataset (optionnel) | CV réels textuels, 24 catégories | vérifier la licence sur la page Kaggle ; PII à contrôler |
| O*NET | enrichissement compétences (à brancher) | domaine public US DoL (à vérifier) |

## Volumes
Voir `reports/stats_*.json` (générés à chaque exécution).

## Modalités
- Texte : CV (anglais), minuscules, 200 à 20 000 caractères.
- Structuré : `years_experience`, `degree_level`, `test_score` (peut manquer, `has_test` le marque), `skill_match`.

## Cible
`score` ∈ [0,1] et `label` : **cible synthétique** = sigmoïde d'une combinaison des variables structurées + `skill_match` (issu du texte) + bruit.
**Limite (circularité)** : le modèle peut apprendre la règle de génération ; les performances ne prouvent rien sur de vrais recrutements.

## Biais connus
- `gender` est simulé, **non utilisé** dans la cible ; conservé uniquement pour mesurer l'équité.
- Données synthétiques : distributions simplifiées, pas de biais historiques réels. Les CV Kaggle peuvent en contenir.
- Le score doit rester une aide à la décision avec supervision humaine (système à haut risque, règlement européen sur l'IA).

## Prétraitements
Nettoyage, filtrage par longueur, dédoublonnage par hash, extraction regex (années, diplôme), alignement par `candidate_id`, découpage par candidat (70/15/15).
