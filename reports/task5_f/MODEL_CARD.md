# Model card — Projet 6 / Tâche 5

## Modèle retenu
`gmu` (checkpoint graine 0 de phase D), retenu selon le protocole de validation (AUC validation 0.9767, écart au meilleur 0.0008 <= 0,005, AUC validation sans données structurées 0.9064 vs 0.8775 pour `concat`).

## Usage prévu et statut
Prototype pédagogique sur données synthétiques de présélection. Ce modèle n'est pas validé pour une décision réelle d'embauche.

## Données et cible
1500 CV synthétiques; la cible synthétique dépend explicitement des années d'expérience, du diplôme, du score de test et de la correspondance de compétences. Cette circularité rend le score structuré très prédictif et interdit d'interpréter la performance comme une preuve de validité pour un recrutement réel.

## Performances
- AUC validation (gmu) : 0.9767 (budget Optuna : 15 essais par modèle, 2 graines par essai).
- AUC test phase D (checkpoint Optuna réentraîné, 6 graines) : 0.9823 en moyenne.
- Le test n'a pas servi à choisir le modèle.

## Robustesse
Sur les tests de perturbation phase D, AUC moyenne à 100 % : modalités structurées absentes 0.8881; variables tabulaires aberrantes 0.6406; paires incohérentes 0.5679.

## Coût d'inférence
Mesuré localement sur CPU, PyTorch en mode évaluation, après 30 échauffements; p50 batch 1 = 0.344 ms, p95 batch 1 = 0.516 ms, taille checkpoint = 124.3 Kio.

## Limites et précautions
Petit test (225 cas), données synthétiques, cible construite à partir des variables d'entrée, absence de validation sur données réelles et risques de biais non évalués. Ne pas utiliser pour filtrer ou classer des personnes en contexte réel.

## Traçabilité
Checkpoint : `models/task5_d/robust_gmu_seed0.pt`. Registre MLflow : `projet6-task5-final-gmu` (version `2`, alias `champion`). Modèle enregistré comme prototype; toute utilisation réelle nécessite une cible indépendante, des données représentatives, une étude d'équité et une validation de robustesse.
