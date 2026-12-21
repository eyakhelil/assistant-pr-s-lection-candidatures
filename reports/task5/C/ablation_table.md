# Étude d'ablation — Base : `fusion_late` (sélectionnée sur validation)

| configuration | AUC moy ± é.-t. | écart vs complet | p-value Wilcoxon |
|---|---|---|---|
| complet (fusion_late) | 0.983 ± 0.001 | 0.0000 | - |
| sans texte | 0.985 ± 0.001 | +0.0020 | 0.00977 |
| sans structuré | 0.879 ± 0.003 | -0.1031 | 0.00195 |
| fusion -> concat | 0.983 ± 0.001 | +0.0007 | 0.55664 |
| fusion -> GMU | 0.982 ± 0.002 | -0.0006 | 0.43164 |
| modality_dropout=0 | 0.984 ± 0.001 | +0.0013 | 0.01953 |
| aux_loss_weight=0 | 0.983 ± 0.001 | +0.0001 | 0.68359 |
| sans augmentation | 0.982 ± 0.001 | -0.0002 | 0.49219 |
| sans skill_match | 0.930 ± 0.003 | -0.0527 | 0.00195 |

> Note — encodeurs figés vs affinés : non applicable (TF-IDF+SVD).
