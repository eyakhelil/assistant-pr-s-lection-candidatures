# Sélection finale du modèle (critères fixés avant calcul)

| Critère | Poids | Sens |
|---|---:|---|
| `val_auc_mean` | 0.45 | maximize |
| `val_robustness` | 0.25 | maximize |
| `val_ece` | 0.15 | minimize |
| `latency_p95_ms` | 0.10 | minimize |
| `size_mb` | 0.05 | minimize |

| Modèle | AUC val | AUC test | Robustesse val | ECE val | p50 (ms) | p95 (ms) | Taille (Mo) | Paramètres | Score |
|---|---|---|---|---|---|---|---|---:|---:|
| fusion_concat | 0.9715 ± 0.0018 | 0.9808 ± 0.0016 | 0.8688 | 0.0281 | 1.109 | 1.638 | 0.262 | 67075 | 0.8302 |
| fusion_late | 0.9716 ± 0.0013 | 0.9825 ± 0.0012 | 0.8640 | 0.0397 | 1.152 | 1.480 | 0.138 | 34308 | 0.7835 |
| unimodal_struct | 0.9707 ± 0.0012 | 0.9849 ± 0.0008 | 0.7553 | 0.0344 | 0.157 | 0.205 | 0.022 | 4673 | 0.7086 |
| fusion_gmu | 0.9700 ± 0.0024 | 0.9809 ± 0.0028 | 0.8882 | 0.0520 | 1.190 | 1.592 | 0.389 | 100099 | 0.7080 |
| unimodal_text | 0.8944 ± 0.0021 | 0.8806 ± 0.0028 | 0.7629 | 0.0545 | 0.772 | 1.004 | 0.036 | 8449 | 0.1067 |

**Modèle retenu (sur validation)** : `fusion_concat`
