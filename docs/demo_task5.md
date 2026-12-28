# Script de démonstration — Tâche 5

Durée visée : 7 minutes. La démonstration utilise les résultats déjà calculés et n'entraîne aucun modèle en direct.

## 0:00–0:45 — Objectif et protocole

**À dire :** « Je présente l'évaluation, les ablations et la robustesse d'un classifieur texte + variables structurées. Les données et la cible sont synthétiques. La cible dépend elle-même de variables structurées, donc les scores ne valident pas un usage réel de recrutement. »

**À montrer :** `reports/task5_report.pdf`, pages 2 et 11. Insister sur les trois graines et le test réservé à l'évaluation.

## 0:45–2:30 — Recherche Optuna dans MLflow

**Commandes, dans PowerShell à la racine du dépôt :**

```powershell
mlflow ui --backend-store-uri .\mlruns --port 5000
Start-Process http://127.0.0.1:5000
```

Dans l'expérience `preselection-candidatures`, afficher les essais avec `phase=optuna`, ouvrir la GMU, montrer l'AUC moyenne de validation et les hyperparamètres retenus. Mentionner que le budget est de trois essais par modèle et que plusieurs essais ont été élagués; il s'agit d'un pilote réduit. Afficher le graphique `reports/task5_b/plots/gmu.png` pour voir l'historique et l'importance estimée.

**À dire :** « Le test n'entre pas dans l'objectif Optuna. Les modèles comparés ont le même nombre maximal d'essais, mais le budget est trop faible pour conclure à une supériorité statistique. »

## 2:30–4:30 — Une explication multimodale

**À montrer :** ouvrir `reports/task5_e/plots/attributions.png`, puis `reports/task5_e/gallery.json`.

Lire un exemple mal classé et afficher sa probabilité, ses attributions de modalité, sa variable structurée dominante et son texte. Montrer que l'attribution moyenne structurée dépasse celle du texte; SHAP donne la plus forte importance moyenne absolue à `skill_match`.

**À dire :** « L'embedding texte est une représentation TF-IDF/SVD de 128 composantes. Les Integrated Gradients expliquent ces composantes, pas des mots. La corrélation des explications après randomisation de la tête est proche de zéro. Le test suppression/insertion montre un signal structuré, tandis que les composantes texte classées par IG ne passent pas bien le test de suppression. »

## 4:30–6:00 — Test de robustesse

**À montrer :** `reports/task5_d/plots/robustness_1.png` puis `robustness_3.png` ou `robustness_4.png`.

Indiquer que GMU résiste aux fautes et troncatures de texte, mais chute à une AUC d'environ 0,50 avec des aberrations tabulaires totales ou des paires complètement incohérentes. Le gate moyen ne signale pas correctement l'incohérence.

**À dire :** « La fusion n'est pas automatiquement plus robuste : sa modalité structurée porte l'essentiel du signal synthétique et constitue aussi son point de défaillance. »

## 6:00–7:00 — Choix final et limites

**À montrer :** `reports/task5_f/final_metrics.json`, la model card, puis le modèle `projet6-task5-final-struct-only` dans le registre MLflow.

**À dire :** « Le choix final suit le meilleur score de validation : struct_only, AUC validation 0,9703. Il est compact, environ 39 Kio, avec une latence CPU p50/p95 autour de 0,43/0,80 ms par exemple. Son AUC test phase D est 0,9845 sur trois graines, mais cette performance est circulaire et s'effondre si la structure manque ou est corrompue. Il est enregistré comme prototype pédagogique, pas comme modèle de recrutement. »

## Préparation technique

- Vérifier que `mlruns/` est présent avant la démonstration.
- Les résultats et graphiques sont déjà calculés; ne pas lancer `dvc repro` pendant les sept minutes.
- Si le navigateur MLflow est indisponible, afficher `reports/task5_b/gmu.json` et `reports/task5_f/final_metrics.json` comme sources de secours.
- Garder visibles le rapport, la fiche modèle et les courbes de robustesse pour les questions.
