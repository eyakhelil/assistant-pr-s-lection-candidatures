# Model card — Projet 6 / Tâche 5

## Modèle retenu
`struct_only` (checkpoint graine 0 de phase D), sélectionné par la meilleure AUC moyenne de validation parmi les candidats Optuna. La validation est à 0,9703; le budget Optuna était limité à trois essais par modèle.

## Usage prévu et statut
Prototype pédagogique sur données synthétiques de présélection. Ce modèle n'est pas validé pour une décision réelle d'embauche.

## Données et cible
1500 CV synthétiques; la cible synthétique dépend explicitement des années d'expérience, du diplôme, du score de test et de la correspondance de compétences. Cette circularité rend le score structuré très prédictif et interdit d'interpréter la performance comme une preuve de validité pour un recrutement réel.

## Performances
- AUC test phase A (3 graines, checkpoint T4): struct_only 0,9847 ± 0,0015.
- AUC test phase D (checkpoint Optuna réentraîné, 3 graines): 0.9845 en moyenne.
- AUC test seed 0 pour le checkpoint enregistré: voir `final_metrics.json` et les détails de phase D.
- Le test n'a pas servi à choisir le modèle.

## Robustesse
Sur les tests de perturbation phase D, AUC moyenne à 100 % : modalités structurées absentes 0.5000; variables tabulaires aberrantes 0.4967; paires incohérentes 0.4784. Le modèle est donc vulnérable aux défauts critiques de sa modalité d'entrée.

## Coût d'inférence
Mesuré localement sur CPU, PyTorch en mode évaluation, après 30 échauffements; p50/p95 et taille figurent dans `final_metrics.json`. Ces mesures varient selon le matériel.

## Limites et précautions
Petit test (225 cas), données synthétiques, cible construite à partir des variables d'entrée, budget de recherche restreint, absence de validation sur données réelles et risques de biais non évalués. Ne pas utiliser pour filtrer ou classer des personnes en contexte réel.

## Traçabilité
Checkpoint : `models/task5_d/robust_struct_only_seed0.pt`. Registre MLflow : `projet6-task5-final-struct-only`. Modèle enregistré comme prototype; toute utilisation réelle nécessite une cible indépendante, des données représentatives, une étude d'équité et une validation de robustesse.
